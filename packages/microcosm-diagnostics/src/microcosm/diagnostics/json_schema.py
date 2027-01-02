"""Draft 2020-12 JSON Schemas generated from the diagnostics models.

Calibration diagnostics schemas 8 and 9, the check results file
(``check_results.json``, schema 1) and the verification report
(``verification_report.json``, schema 1). Each schema is generated from its
model (:class:`CalibrationDiagnosticsV8`, :class:`CalibrationDiagnosticsV9`,
:class:`CheckResultsV1`, :class:`VerificationReportV1`), so it cannot drift from
the models in field names, types, bounds, enumerations, required fields or
undeclared-field refusal. The models remain the authority: some of their rules
cannot be written in a schema generated this way, and each schema's
description lists them (:data:`CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_GAPS`,
:data:`CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_GAPS`,
:data:`CHECK_RESULTS_V1_JSON_SCHEMA_GAPS`,
:data:`VERIFICATION_REPORT_V1_JSON_SCHEMA_GAPS`). Current builds publish
calibration diagnostics schema 9; the schema-8 file stays for documents
published before it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Final

from pydantic import BaseModel, JsonValue

from microcosm.diagnostics.check_constants import CHECK_FAIL_CLOSED_DETAIL_KEYS
from microcosm.diagnostics.check_results import CheckResultsV1
from microcosm.diagnostics.schema import (
    CalibrationDiagnosticsV8,
    CalibrationDiagnosticsV9,
)
from microcosm.diagnostics.verification_report import VerificationReportV1

JSON_SCHEMA_DRAFT_2020_12: Final = "https://json-schema.org/draft/2020-12/schema"
CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_ID: Final = (
    "calibration_diagnostics.v8.schema.json"
)
#: The committed schema, relative to the ``microcosm.diagnostics`` package.
CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_RESOURCE: Final = (
    f"schemas/{CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_ID}"
)
_REGENERATE_COMMAND: Final = (
    "uv run --no-sync python tools/generate_calibration_diagnostics_json_schema.py"
)


@dataclass(frozen=True)
class JsonSchemaGap:
    """A rule a model enforces that the schema generated from it leaves out.

    ``validators`` names the model validator functions that enforce the rule,
    by qualified name; it is empty when the rule comes from model
    configuration or from how validators evaluate patterns.
    """

    key: str
    rule: str
    validators: tuple[str, ...] = ()


CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_GAPS: Final[tuple[JsonSchemaGap, ...]] = (
    JsonSchemaGap(
        key="finite-numbers",
        rule=(
            "Every number is finite, at any depth, including inside options, "
            "targets[].metadata and build. JSON has no NaN or Infinity, but "
            "lenient parsers such as Python's json module accept those tokens, "
            "and a JSON Schema number cannot exclude the values they produce, "
            "so parse submissions with a parser that refuses them."
        ),
        validators=(
            "DiagnosticsModel.reject_non_finite_numbers",
            "CalibrationDiagnosticsV8.finite_optional_scalar",
        ),
    ),
    JsonSchemaGap(
        key="strict-integers",
        rule=(
            "Integer fields hold integers written without a fraction or "
            "exponent. JSON Schema counts 2.0 and 1e3 as integers; the strict "
            "models refuse them, because Python's json module decodes them as "
            "floats."
        ),
    ),
    JsonSchemaGap(
        key="non-blank-text",
        rule=(
            "Strings the models type as non-blank contain at least one "
            "character that is not whitespace. These are most names, "
            "identifiers, labels, sources, entities, reasons, codes and "
            "messages, and the keys of uk_diagnostics.target_observation_basis, "
            "the zero-weight strata and the consumption-drift maps."
        ),
        validators=("_require_non_blank",),
    ),
    JsonSchemaGap(
        key="digest-pattern-anchoring",
        rule=(
            "Digests match ^[0-9a-f]{64}$ with nothing after them. In the "
            "ECMA-262 regular expressions JSON Schema specifies, $ matches "
            "only at the end of the string, but validators that evaluate "
            "pattern with Python's re module also let $ match before a final "
            "newline, so they accept a digest followed by a newline."
        ),
    ),
    JsonSchemaGap(
        key="hierarchy-identity",
        rule=(
            "In each targets[].hierarchy, category.provider_id equals "
            "provider.id and the dimensions have unique ids."
        ),
        validators=("CalibrationHierarchy.category_matches_provider",),
    ),
    JsonSchemaGap(
        key="target-hierarchy",
        rule="Each targets[].hierarchy.target.id equals that row's target_name.",
        validators=("TargetDiagnosticV8.hierarchy_target_matches_row",),
    ),
    JsonSchemaGap(
        key="target-surface-shape",
        rule=(
            "target_surface.constraint_matrix has n_targets rows and "
            "n_records columns, and its nnz is at most rows times columns."
        ),
        validators=("TargetSurface.reconcile_matrix_shape",),
    ),
    JsonSchemaGap(
        key="diagnostics-counts",
        rule=(
            "target_surface.n_targets equals the number of targets, "
            "target_registry.n_specs is at least the number of targets, "
            "target_surface.n_records equals n_records, and n_nonzero is at "
            "most n_records."
        ),
        validators=("CalibrationDiagnosticsV8.reconcile_counts",),
    ),
    JsonSchemaGap(
        key="uk-extension-presence",
        rule=(
            'A UK registry (target_registry.country "uk") requires '
            "uk_diagnostics; any other registry requires it to be null or "
            "absent. In a UK document, uk_diagnostics.weights.n_records, "
            "effective_sample_size and top_1pct_weight_share equal the "
            "top-level n_records, effective_sample_size and "
            "top_1pct_weight_share. The n_targets, n_scored and n_skipped "
            "values in uk_diagnostics.target_pass_rates_by_geography_level sum "
            "to target_registry.n_specs, the number of targets and the number "
            "of skipped targets."
        ),
        validators=("CalibrationDiagnosticsV8.reconcile_counts",),
    ),
    JsonSchemaGap(
        key="uk-weight-summary",
        rule=(
            "In uk_diagnostics.weights, positive_weight_records plus "
            "zero_weight_records equals n_records, effective_sample_size is at "
            "most n_records, and ess_fraction equals effective_sample_size "
            "divided by n_records. median_positive_weight and "
            "max_to_median_positive_weight are null exactly when "
            "positive_weight_records is 0; otherwise "
            "max_to_median_positive_weight equals max_weight divided by "
            "median_positive_weight."
        ),
        validators=("UKWeightSummary.reconcile_weight_summary",),
    ),
    JsonSchemaGap(
        key="uk-zero-weight-strata",
        rule=(
            "In each uk_diagnostics.zero_weight_rows_by_stratum row, "
            "positive_weight_rows plus zero_weight_rows equals rows. Across the "
            "strata, rows, positive_weight_rows and zero_weight_rows sum to "
            "weights.n_records, weights.positive_weight_records and "
            "weights.zero_weight_records."
        ),
        validators=(
            "UKZeroWeightStratum.reconcile_row_counts",
            "UKDiagnosticsV1.reconcile_uk_diagnostics",
        ),
    ),
    JsonSchemaGap(
        key="uk-geography-pass-rates",
        rule=(
            "uk_diagnostics.target_pass_rates_by_geography_level has exactly "
            "one row for each of national, region, country, local_authority "
            "and constituency. In each row, n_scored plus n_skipped equals "
            "n_targets, n_within_10pct is at most n_scored, and pass_rate "
            "equals n_within_10pct divided by n_targets, or is null when "
            "n_targets is 0."
        ),
        validators=(
            "UKGeographyPassRate.reconcile_pass_rate",
            "UKDiagnosticsV1.reconcile_uk_diagnostics",
        ),
    ),
    JsonSchemaGap(
        key="uk-local-fit",
        rule=(
            "uk_diagnostics.weakest_families and weakest_areas_by_fit are both "
            "present or both absent. In weakest_families, "
            "weakest_areas_by_fit.bottom_by_fit and "
            "weakest_areas_by_fit.countries, n_within_10pct is at most "
            "n_targets and pass_rate equals n_within_10pct divided by "
            "n_targets. bottom_by_fit has at most limit rows and at most "
            "n_areas_scored rows."
        ),
        validators=(
            "UKWeakestFamily.reconcile_pass_rate",
            "UKAreaFit.reconcile_pass_rate",
            "UKCountryFit.reconcile_pass_rate",
            "UKWeakestAreasByFit.reconcile_area_counts",
            "UKDiagnosticsV1.reconcile_uk_diagnostics",
        ),
    ),
    JsonSchemaGap(
        key="uk-rotated-holdout",
        rule=(
            "A measured uk_diagnostics.rotated_holdout has unique grains and "
            "n_folds entries in both fold_losses and folds. Its fold ids cover "
            "0 to n_folds - 1, each fold's holdout_loss equals its fold_losses "
            "entry, mean_holdout_loss is the mean of fold_losses and "
            "worst_holdout_loss is their maximum. Each fold has "
            "n_holdout_targets unique holdout_target_indices."
        ),
        validators=(
            "UKRotatedHoldoutFold.reconcile_holdout_indices",
            "UKMeasuredRotatedHoldout.reconcile_folds",
        ),
    ),
    JsonSchemaGap(
        key="uk-consumption-drift",
        rule=(
            "Each uk_diagnostics.consumption_drift value has change equal to "
            "final minus design, and its relative_change is null exactly when "
            "design is 0."
        ),
        validators=("UKDriftValue.reconcile_change",),
    ),
)

CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_LITERAL_NOTE: Final = (
    "Literal fields hold exactly their declared JSON value. The models compare "
    "literals with Python equality, so their parser also accepts 1 for true "
    "and true for 1, for example in rotated_holdout.skipped or "
    "uk_diagnostics.schema_version. The canonical writer always emits the "
    "declared value, which this schema requires."
)

_TITLE: Final = "Microcosm calibration diagnostics, schema 8"
_COMMENT: Final = (
    "Generated from microcosm.diagnostics.CalibrationDiagnosticsV8. Do not "
    f"edit it; regenerate it with `{_REGENERATE_COMMAND}`."
)


def _description() -> str:
    gap_lines = "\n".join(
        f"- {gap.rule}" for gap in CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_GAPS
    )
    return (
        "The calibration_diagnostics.json document, schema 8, that Microcosm "
        "builds write beside a calibrated dataset. The pydantic models it is "
        "generated from remain the authority. A document that satisfies this "
        "schema can still break one of the rules below, which the models "
        "enforce and this schema does not express, so validate with "
        "microcosm.diagnostics.parse_calibration_diagnostics for the complete "
        "contract. Equalities between floating-point values hold within the "
        "models' tolerances.\n\n"
        "Rules the models enforce that this schema does not express:\n"
        f"{gap_lines}\n\n"
        "Where this schema is stricter than the models' parser:\n"
        f"- {CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_LITERAL_NOTE}"
    )


def calibration_diagnostics_v8_json_schema() -> dict[str, JsonValue]:
    """Return the schema-8 JSON Schema generated from the typed models."""

    generated = CalibrationDiagnosticsV8.model_json_schema(mode="validation")
    generated.pop("title", None)
    generated.pop("description", None)
    return {
        "$schema": JSON_SCHEMA_DRAFT_2020_12,
        "$id": CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_ID,
        "$comment": _COMMENT,
        "title": _TITLE,
        "description": _description(),
        **generated,
    }


def render_calibration_diagnostics_v8_json_schema() -> str:
    """Return the schema as the exact text committed to the repository."""

    return (
        json.dumps(
            calibration_diagnostics_v8_json_schema(),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


def committed_calibration_diagnostics_v8_json_schema_path() -> Path:
    """Return the committed schema file, shipped inside the package."""

    return Path(
        str(
            files("microcosm.diagnostics").joinpath(
                CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_RESOURCE
            )
        )
    )


def load_calibration_diagnostics_v8_json_schema(
    path: str | Path | None = None,
) -> dict[str, JsonValue]:
    """Read the committed schema, or the schema file at ``path``."""

    source = (
        committed_calibration_diagnostics_v8_json_schema_path()
        if path is None
        else Path(path)
    )
    return json.loads(source.read_bytes())


def write_calibration_diagnostics_v8_json_schema(
    path: str | Path | None = None,
) -> Path:
    """Write freshly generated schema text to the committed file or ``path``."""

    output = (
        committed_calibration_diagnostics_v8_json_schema_path()
        if path is None
        else Path(path)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(render_calibration_diagnostics_v8_json_schema().encode("utf-8"))
    return output


def assert_calibration_diagnostics_v8_json_schema_current(
    path: str | Path | None = None,
) -> None:
    """Raise unless the file is byte-identical to freshly generated output."""

    source = (
        committed_calibration_diagnostics_v8_json_schema_path()
        if path is None
        else Path(path)
    )
    expected = render_calibration_diagnostics_v8_json_schema().encode("utf-8")
    if source.read_bytes() != expected:
        raise ValueError(
            f"{source} differs from the schema the models generate; "
            f"regenerate it with `{_REGENERATE_COMMAND}`."
        )


# ---------------------------------------------------------------------------
# Schema 9: the schema current builds publish
# ---------------------------------------------------------------------------

CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_ID: Final = (
    "calibration_diagnostics.v9.schema.json"
)
CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_RESOURCE: Final = (
    f"schemas/{CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_ID}"
)

_V9_CATALOG_GAPS: Final[tuple[JsonSchemaGap, ...]] = (
    JsonSchemaGap(
        key="hierarchy-catalog-identity",
        rule=(
            "Each hierarchy_catalogs array lists an ID once, each "
            "hierarchy_catalogs.dimensions entry lists a value ID once, and "
            "every category's provider_id is listed in "
            "hierarchy_catalogs.providers."
        ),
        validators=(
            "HierarchyCatalogs.identifiers_are_unique_and_providers_listed",
            "HierarchyDimensionEntry.value_ids_are_unique",
        ),
    ),
    JsonSchemaGap(
        key="hierarchy-references",
        rule=(
            "Each targets[].hierarchy refers to a category_id, a geography_id "
            "and dimension ids that hierarchy_catalogs lists, each value_id is "
            "listed under its own dimension, and a row lists each dimension "
            "once."
        ),
        validators=(
            "CalibrationDiagnosticsV9.rows_refer_to_catalog_entries",
            "CatalogHierarchyReference.dimension_ids_are_unique",
        ),
    ),
)


def _v9_gap(gap: JsonSchemaGap) -> JsonSchemaGap:
    return JsonSchemaGap(
        key=gap.key,
        rule=gap.rule,
        validators=tuple(
            validator.replace(
                "CalibrationDiagnosticsV8.", "CalibrationDiagnosticsV9."
            ).replace("TargetDiagnosticV8.", "TargetDiagnosticV9.")
            for validator in gap.validators
        ),
    )


def _v9_gaps() -> tuple[JsonSchemaGap, ...]:
    gaps: list[JsonSchemaGap] = []
    for gap in CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_GAPS:
        if gap.key == "hierarchy-identity":
            # Schema 9 rows hold IDs; the catalogs hold the labels.
            gaps.extend(_V9_CATALOG_GAPS)
        else:
            gaps.append(_v9_gap(gap))
    return tuple(gaps)


#: The rules the schema-9 models enforce that its generated schema leaves out:
#: schema 8's, with the row-hierarchy rule replaced by the catalog rules.
CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_GAPS: Final[tuple[JsonSchemaGap, ...]] = (
    _v9_gaps()
)

_V9_TITLE: Final = "Microcosm calibration diagnostics, schema 9"
_V9_COMMENT: Final = (
    "Generated from microcosm.diagnostics.CalibrationDiagnosticsV9. Do not "
    f"edit it; regenerate it with `{_REGENERATE_COMMAND}`."
)


def _v9_description() -> str:
    gap_lines = "\n".join(
        f"- {gap.rule}" for gap in CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_GAPS
    )
    return (
        "The calibration_diagnostics.json document, schema 9, that Microcosm "
        "builds write beside a calibrated dataset. It is schema 8 with each "
        "provider, category, geography and dimension label declared once, in "
        "hierarchy_catalogs, and referred to by ID from targets[].hierarchy, so "
        "one identifier cannot carry two labels. The pydantic models it is "
        "generated from remain the authority. A document that satisfies this "
        "schema can still break one of the rules below, which the models "
        "enforce and this schema does not express, so validate with "
        "microcosm.diagnostics.parse_calibration_diagnostics for the complete "
        "contract. Equalities between floating-point values hold within the "
        "models' tolerances.\n\n"
        "Rules the models enforce that this schema does not express:\n"
        f"{gap_lines}\n\n"
        "Where this schema is stricter than the models' parser:\n"
        f"- {CALIBRATION_DIAGNOSTICS_V8_JSON_SCHEMA_LITERAL_NOTE}"
    )


def calibration_diagnostics_v9_json_schema() -> dict[str, JsonValue]:
    """Return the schema-9 JSON Schema generated from the typed models."""

    generated = CalibrationDiagnosticsV9.model_json_schema(mode="validation")
    generated.pop("title", None)
    generated.pop("description", None)
    return {
        "$schema": JSON_SCHEMA_DRAFT_2020_12,
        "$id": CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_ID,
        "$comment": _V9_COMMENT,
        "title": _V9_TITLE,
        "description": _v9_description(),
        **generated,
    }


def render_calibration_diagnostics_v9_json_schema() -> str:
    """Return the schema-9 schema as the exact text committed to the repository."""

    return (
        json.dumps(
            calibration_diagnostics_v9_json_schema(),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


def committed_calibration_diagnostics_v9_json_schema_path() -> Path:
    """Return the committed schema-9 file, shipped inside the package."""

    return Path(
        str(
            files("microcosm.diagnostics").joinpath(
                CALIBRATION_DIAGNOSTICS_V9_JSON_SCHEMA_RESOURCE
            )
        )
    )


def load_calibration_diagnostics_v9_json_schema(
    path: str | Path | None = None,
) -> dict[str, JsonValue]:
    """Read the committed schema-9 schema, or the schema file at ``path``."""

    source = (
        committed_calibration_diagnostics_v9_json_schema_path()
        if path is None
        else Path(path)
    )
    return json.loads(source.read_bytes())


def write_calibration_diagnostics_v9_json_schema(
    path: str | Path | None = None,
) -> Path:
    """Write freshly generated schema-9 text to the committed file or ``path``."""

    output = (
        committed_calibration_diagnostics_v9_json_schema_path()
        if path is None
        else Path(path)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(render_calibration_diagnostics_v9_json_schema().encode("utf-8"))
    return output


def assert_calibration_diagnostics_v9_json_schema_current(
    path: str | Path | None = None,
) -> None:
    """Raise unless the file is byte-identical to freshly generated schema-9 text."""

    source = (
        committed_calibration_diagnostics_v9_json_schema_path()
        if path is None
        else Path(path)
    )
    expected = render_calibration_diagnostics_v9_json_schema().encode("utf-8")
    if source.read_bytes() != expected:
        raise ValueError(
            f"{source} differs from the schema the models generate; "
            f"regenerate it with `{_REGENERATE_COMMAND}`."
        )


# ---------------------------------------------------------------------------
# Check results and verification report, schema 1
# ---------------------------------------------------------------------------

CHECK_RESULTS_V1_JSON_SCHEMA_ID: Final = "check_results.v1.schema.json"
#: The committed schema, relative to the ``microcosm.diagnostics`` package.
CHECK_RESULTS_V1_JSON_SCHEMA_RESOURCE: Final = (
    f"schemas/{CHECK_RESULTS_V1_JSON_SCHEMA_ID}"
)
VERIFICATION_REPORT_V1_JSON_SCHEMA_ID: Final = "verification_report.v1.schema.json"
#: The committed schema, relative to the ``microcosm.diagnostics`` package.
VERIFICATION_REPORT_V1_JSON_SCHEMA_RESOURCE: Final = (
    f"schemas/{VERIFICATION_REPORT_V1_JSON_SCHEMA_ID}"
)
_CHECK_SCHEMAS_REGENERATE_COMMAND: Final = (
    "uv run --no-sync python tools/generate_check_results_json_schemas.py"
)
_FAIL_CLOSED_KEY_LIST: Final = ", ".join(CHECK_FAIL_CLOSED_DETAIL_KEYS)


def _finite_numbers_gap(where: str) -> JsonSchemaGap:
    return JsonSchemaGap(
        key="finite-numbers",
        rule=(
            f"Every number is finite, at any depth, including {where}. JSON has "
            "no NaN or Infinity, but lenient parsers such as Python's json "
            "module accept those tokens, and a JSON Schema number cannot "
            "exclude the values they produce, so parse documents with a parser "
            "that refuses them."
        ),
        validators=("DiagnosticsModel.reject_non_finite_numbers",),
    )


def _strict_integers_gap(fields: str) -> JsonSchemaGap:
    return JsonSchemaGap(
        key="strict-integers",
        rule=(
            f"Integer fields ({fields}) hold integers written without a fraction "
            "or exponent. JSON Schema counts 2.0 and 1e3 as integers; the strict "
            "models refuse them, because Python's json module decodes them as "
            "floats."
        ),
    )


def _non_blank_text_gap(fields: str) -> JsonSchemaGap:
    return JsonSchemaGap(
        key="non-blank-text",
        rule=(
            "Strings the models type as non-blank contain at least one "
            f"character that is not whitespace: {fields}."
        ),
        validators=("_require_non_blank",),
    )


def _pattern_anchoring_gap(fields: str) -> JsonSchemaGap:
    return JsonSchemaGap(
        key="pattern-anchoring",
        rule=(
            f"{fields} match their pattern with nothing after it. In the ECMA-262 "
            "regular expressions JSON Schema specifies, $ matches only at the "
            "end of the string, but validators that evaluate pattern with "
            "Python's re module also let $ match before a final newline, so "
            "they accept such a value followed by a newline."
        ),
    )


_REDUCED_BUILD_GAP: Final = JsonSchemaGap(
    key="reduced-build",
    rule=(
        "A reduced build that is not null states a sample_fraction, a "
        "household_cap or both: at least one of the two is not null."
    ),
    validators=("ReducedBuildV1.states_a_reduction",),
)

CHECK_RESULTS_V1_JSON_SCHEMA_GAPS: Final[tuple[JsonSchemaGap, ...]] = (
    _finite_numbers_gap("inside an outcome's details"),
    _strict_integers_gap("checks_file.version and run.reduced_build.household_cap"),
    _non_blank_text_gap(
        "the country, part, stage, entry and check names, decided_at, "
        "stopped_at, reasons, checks_file.path, the keys of run.conditions "
        "and run.waivers, and the options each waiver lists"
    ),
    _pattern_anchoring_gap("SHA-256 digests"),
    JsonSchemaGap(
        key="unique-names",
        rule=(
            "Part names are unique in the file. In a part, stage names are "
            "unique, and each entry appears in one stage only. The writer lists "
            "parts and stages in the order of the country's checks.json, which "
            "neither the models nor this schema read."
        ),
        validators=(
            "CheckResultsV1.parts_are_unique",
            "PartResultV1.stages_and_entries_are_unique",
        ),
    ),
    JsonSchemaGap(
        key="outcome-result",
        rule=(
            "An outcome with status not_applicable or evidence_absent has a "
            "reason. One with status not_applicable, evidence_absent or "
            "unreached has no failures and empty details, because its check "
            "did not evaluate. A passed outcome has no failures, and a failed "
            "outcome names at least one."
        ),
        validators=("EntryOutcomeV1.result_matches_status",),
    ),
    JsonSchemaGap(
        key="blocking-outcome",
        rule=(
            "blocking is true only on a release_blocking outcome whose status "
            "is failed or evidence_absent."
        ),
        validators=("EntryOutcomeV1.blocks_only_a_release_blocking_failure",),
    ),
    JsonSchemaGap(
        key="waived-outcome",
        rule=(
            "waived is true only when a waiver excused a failure the check "
            "measured: status failed, blocking false, details holding none of "
            f"the keys the runner writes when a check could not measure "
            f"({_FAIL_CLOSED_KEY_LIST}), and the entry named in its part's "
            "run.waivers."
        ),
        validators=(
            "EntryOutcomeV1.excuses_only_a_measured_failure",
            "PartResultV1.waived_outcomes_name_run_waivers",
        ),
    ),
    JsonSchemaGap(
        key="reduced-build-record",
        rule=(
            "A reduced_build_record that is not null means a reduced build let "
            "a failure the check measured through: status failed, blocking "
            f"false, details holding none of {_FAIL_CLOSED_KEY_LIST}, and its "
            "part's run.reduced_build not null. waived may be true on the same "
            "outcome."
        ),
        validators=(
            "EntryOutcomeV1.excuses_only_a_measured_failure",
            "PartResultV1.reduced_build_records_need_a_reduced_run",
        ),
    ),
    _REDUCED_BUILD_GAP,
    JsonSchemaGap(
        key="stage-status",
        rule=(
            "A pending stage names in decided_at the stage whose call will "
            "decide it. A failed stage has at least one blocking outcome, and a "
            "passed stage none. An unreached stage has decided_at null and holds "
            "only unreached, evidence_absent and not_applicable outcomes."
        ),
        validators=("StageResultV1.status_matches_outcomes",),
    ),
    JsonSchemaGap(
        key="finished-part",
        rule=(
            "A finished part has at least one stage, unless its run.mode is "
            "skip, and none of its stages is pending. An unfinished part may "
            "have no stage, when the process that saved it ran none."
        ),
        validators=("PartResultV1.finished_part_is_decided",),
    ),
    JsonSchemaGap(
        key="skipped-part",
        rule=(
            "A part whose run.mode is skip is finished, has no stages and has a "
            "null stopped_at."
        ),
        validators=("PartResultV1.skipped_part_ran_nothing",),
    ),
    JsonSchemaGap(
        key="unreached-after-stop",
        rule=(
            "A stage or an outcome is unreached only in a part whose run stopped: "
            "stopped_at is not null."
        ),
        validators=("PartResultV1.unreached_entries_follow_a_stop",),
    ),
    JsonSchemaGap(
        key="stopped-at",
        rule=(
            "stopped_at, when not null, names a failed stage of its part or the "
            "decided_at of one, its part's run.mode is enforce, and finished is "
            "true."
        ),
        validators=("PartResultV1.stop_names_a_failed_decision",),
    ),
    JsonSchemaGap(
        key="release-candidate-outcomes",
        rule=(
            "On a release candidate, every release_blocking outcome that failed "
            "or whose evidence is absent has blocking true, unless it is waived "
            "or its stage is unreached."
        ),
        validators=("PartResultV1.release_candidate_outcomes_block",),
    ),
    JsonSchemaGap(
        key="release-candidate-run",
        rule=(
            "A release candidate's run is neither a synthetic smoke build nor a "
            "reduced build: release_candidate true needs synthetic_smoke false "
            "and reduced_build null. A synthetic smoke build may be reduced."
        ),
        validators=("PartRunV1.release_candidate_is_full_size_and_real",),
    ),
)

VERIFICATION_REPORT_V1_JSON_SCHEMA_GAPS: Final[tuple[JsonSchemaGap, ...]] = (
    _finite_numbers_gap("each reduced part's sample_fraction"),
    _strict_integers_gap("each group's entries and each reduced part's household_cap"),
    _non_blank_text_gap(
        "the country, release and build, the keys of reduced_parts, the "
        "blocking and waived entry ids and every path"
    ),
    _pattern_anchoring_gap("SHA-256 digests, commits and verified_at"),
    JsonSchemaGap(
        key="utc-timestamp",
        rule=(
            "verified_at is a real UTC time: its pattern also matches a month "
            "13 or a minute 61, which the models refuse."
        ),
        validators=("_require_utc_second",),
    ),
    _REDUCED_BUILD_GAP,
    JsonSchemaGap(
        key="group-verdict",
        rule=(
            "In each group, the blocking entry ids are unique and no more than "
            "entries, and verdict is failed exactly when blocking is not empty "
            "or mode is skip."
        ),
        validators=("ReportGroupV1.verdict_matches_blocking",),
    ),
    JsonSchemaGap(
        key="group-waived",
        rule=(
            "In each group, the waived entry ids are unique, none is also a "
            "blocking entry id, and the blocking and waived ids together are "
            "no more than entries."
        ),
        validators=("ReportGroupV1.waived_entries_are_unique_and_not_blocking",),
    ),
    JsonSchemaGap(
        key="report-verdict",
        rule="verdict is passed exactly when both groups passed.",
        validators=("VerificationReportV1.verdict_matches_groups",),
    ),
    JsonSchemaGap(
        key="release-candidate-not-reduced",
        rule="A release candidate has an empty reduced_parts.",
        validators=("VerificationReportV1.release_candidate_has_no_reduced_part",),
    ),
    JsonSchemaGap(
        key="unique-data-files",
        rule="data_files paths are unique.",
        validators=("VerificationReportV1.data_file_paths_are_unique",),
    ),
)

CHECK_SCHEMAS_V1_JSON_SCHEMA_LITERAL_NOTE: Final = (
    "schema_version and kind hold exactly their declared JSON value. The models "
    "compare literals with Python equality, so their parser also accepts true "
    "for schema_version 1. The writers always emit the declared value, which "
    "this schema requires."
)


@dataclass(frozen=True)
class _CheckSchema:
    """One schema-1 document's model, committed file and description."""

    model: type[BaseModel]
    schema_id: str
    resource: str
    title: str
    document: str

    def generate(self, gaps: tuple[JsonSchemaGap, ...]) -> dict[str, JsonValue]:
        generated = self.model.model_json_schema(mode="validation")
        generated.pop("title", None)
        generated.pop("description", None)
        gap_lines = "\n".join(f"- {gap.rule}" for gap in gaps)
        description = (
            f"{self.document} The pydantic models it is generated from remain "
            "the authority. A document that satisfies this schema can still "
            "break one of the rules below, which the models enforce and this "
            "schema does not express, so validate with "
            f"microcosm.diagnostics.{self.model.__name__} for the complete "
            "contract.\n\n"
            "Rules the models enforce that this schema does not express:\n"
            f"{gap_lines}\n\n"
            "Where this schema is stricter than the models' parser:\n"
            f"- {CHECK_SCHEMAS_V1_JSON_SCHEMA_LITERAL_NOTE}"
        )
        return {
            "$schema": JSON_SCHEMA_DRAFT_2020_12,
            "$id": self.schema_id,
            "$comment": (
                f"Generated from microcosm.diagnostics.{self.model.__name__}. Do "
                "not edit it; regenerate it with "
                f"`{_CHECK_SCHEMAS_REGENERATE_COMMAND}`."
            ),
            "title": self.title,
            "description": description,
            **generated,
        }

    def committed_path(self) -> Path:
        return Path(str(files("microcosm.diagnostics").joinpath(self.resource)))

    def source(self, path: str | Path | None) -> Path:
        return self.committed_path() if path is None else Path(path)


_CHECK_RESULTS_V1: Final = _CheckSchema(
    model=CheckResultsV1,
    schema_id=CHECK_RESULTS_V1_JSON_SCHEMA_ID,
    resource=CHECK_RESULTS_V1_JSON_SCHEMA_RESOURCE,
    title="Microcosm check results, schema 1",
    document=(
        "The check_results.json document, schema 1, that Microcosm's check "
        "runner writes for a build: for each part of the country's checks.json "
        "the build ran, the check file and run settings it ran with, and each "
        "stage's status and entry outcomes."
    ),
)
_VERIFICATION_REPORT_V1: Final = _CheckSchema(
    model=VerificationReportV1,
    schema_id=VERIFICATION_REPORT_V1_JSON_SCHEMA_ID,
    resource=VERIFICATION_REPORT_V1_JSON_SCHEMA_RESOURCE,
    title="Microcosm verification report, schema 1",
    document=(
        "The verification_report.json document, schema 1, that verifying a "
        "Microcosm build for a release writes: the build's verdict, the entries "
        "that block in each group, and the SHA-256 of its check_results.json "
        "and of each data file the verdict covers. The build group's mode is the "
        "least strict of the modes its parts ran in, as check_results.json "
        "records them. Neither the models nor this schema check that, because "
        "they read only the report."
    ),
)


def _render(schema: dict[str, JsonValue]) -> str:
    return json.dumps(schema, indent=2, ensure_ascii=False) + "\n"


def _assert_current(source: Path, expected: str) -> None:
    if source.read_bytes() != expected.encode("utf-8"):
        raise ValueError(
            f"{source} differs from the schema the models generate; "
            f"regenerate it with `{_CHECK_SCHEMAS_REGENERATE_COMMAND}`."
        )


def _write(output: Path, text: str) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(text.encode("utf-8"))
    return output


def check_results_v1_json_schema() -> dict[str, JsonValue]:
    """Return the check results JSON Schema generated from :class:`CheckResultsV1`."""

    return _CHECK_RESULTS_V1.generate(CHECK_RESULTS_V1_JSON_SCHEMA_GAPS)


def render_check_results_v1_json_schema() -> str:
    """Return the check results schema as the exact text committed to the
    repository."""

    return _render(check_results_v1_json_schema())


def committed_check_results_v1_json_schema_path() -> Path:
    """Return the committed check results schema file, shipped inside the
    package."""

    return _CHECK_RESULTS_V1.committed_path()


def load_check_results_v1_json_schema(
    path: str | Path | None = None,
) -> dict[str, JsonValue]:
    """Read the committed check results schema, or the schema file at ``path``."""

    return json.loads(_CHECK_RESULTS_V1.source(path).read_bytes())


def write_check_results_v1_json_schema(path: str | Path | None = None) -> Path:
    """Write freshly generated check results schema text to the committed file
    or ``path``."""

    return _write(_CHECK_RESULTS_V1.source(path), render_check_results_v1_json_schema())


def assert_check_results_v1_json_schema_current(
    path: str | Path | None = None,
) -> None:
    """Raise unless the check results schema file is byte-identical to freshly
    generated text."""

    _assert_current(
        _CHECK_RESULTS_V1.source(path), render_check_results_v1_json_schema()
    )


def verification_report_v1_json_schema() -> dict[str, JsonValue]:
    """Return the verification report JSON Schema generated from
    :class:`VerificationReportV1`."""

    return _VERIFICATION_REPORT_V1.generate(VERIFICATION_REPORT_V1_JSON_SCHEMA_GAPS)


def render_verification_report_v1_json_schema() -> str:
    """Return the verification report schema as the exact text committed to the
    repository."""

    return _render(verification_report_v1_json_schema())


def committed_verification_report_v1_json_schema_path() -> Path:
    """Return the committed verification report schema file, shipped inside the
    package."""

    return _VERIFICATION_REPORT_V1.committed_path()


def load_verification_report_v1_json_schema(
    path: str | Path | None = None,
) -> dict[str, JsonValue]:
    """Read the committed verification report schema, or the schema file at
    ``path``."""

    return json.loads(_VERIFICATION_REPORT_V1.source(path).read_bytes())


def write_verification_report_v1_json_schema(path: str | Path | None = None) -> Path:
    """Write freshly generated verification report schema text to the committed
    file or ``path``."""

    return _write(
        _VERIFICATION_REPORT_V1.source(path),
        render_verification_report_v1_json_schema(),
    )


def assert_verification_report_v1_json_schema_current(
    path: str | Path | None = None,
) -> None:
    """Raise unless the verification report schema file is byte-identical to
    freshly generated text."""

    _assert_current(
        _VERIFICATION_REPORT_V1.source(path),
        render_verification_report_v1_json_schema(),
    )
