"""PolicyEngine-compatible US H5 I/O for nullable build artifacts.

The writer stores entity tables, household weights, the period, and a small
artifact metadata record.  Fixed-format pandas tables preserve nullable
object columns without filling or coercing measured values.  The companion
build manifest, rather than this consumer H5, owns stage receipts such as
``Frame.metadata`` and ``Frame.mass_log``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.fixed_frame_tables import (
    FixedFrameLayoutError,
    FixedFrameTableReader,
    checked_row_positions,
    pandas_reads_object_block_as_strings,
    with_unloaded_columns,
    write_fixed_frame_table,
)
from microcosm.build.serialization_dtypes import (
    CANONICAL_STRING_DTYPE,
    canonical_string_series,
    canonicalize_frame_string_dtypes,
    canonicalize_table_string_dtypes,
)
from microcosm.build.us_runtime import worker_identity as worker_identity_runtime
from microcosm.build.us_runtime.block_location import (
    POPULACE_BLOCK_LADDER_SHA256_ATTR,
    POPULACE_BLOCK_LADDER_VINTAGES_ATTR,
    POPULACE_LOCATION_CLONES_ATTR,
    POPULACE_LOCATION_RULE_ATTR,
    POPULACE_LOCATION_SEED_ATTR,
)
from microcosm.build.us_runtime.congressional_district_geography import (
    CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR,
    CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR,
    CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
)
from microcosm.build.us_runtime.county_vintage import COUNTY_FIPS_2023_COLUMN
from microcosm.build.us_runtime.scf_education_debt import SCF_EDUCATION_DEBT_RULE_ATTR
from microcosm.build.us_runtime.sipp_vehicles import SIPP_VEHICLE_RULE_ATTR
from microcosm.build.us_runtime.support_provenance import (
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.data.denied_pools import (
    DENIED_POOL_PUBLICATIONS,
    DeniedPoolPublication,
)
from microcosm.data.us_stored_names import (
    REPORTED_SOCIAL_SECURITY_NAMES,
    build_columns,
    build_tables,
)
from microcosm.diagnostics.check_constants import CHECK_GROUP_MODES, CheckGroupMode
from microcosm.frame import (
    Frame,
    WeightKind,
    Weights,
    fragmentation_warnings_silenced,
    materialize_nullable_booleans_for_pytables,
    put_frame_table,
    read_frame_table,
)
from microcosm.frame.bundle import validate_entity_column_names
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "AuthenticatedPoolH5",
    "AuthenticatedPoolH5MismatchError",
    "DENIED_POOL_PUBLICATIONS",
    "DeniedPoolPublication",
    "H5RefusalError",
    "POOL_CONTENT_IDENTITY_VERSION",
    "content_identity_of_household_weights",
    "frame_content_identity",
    "refuse_denied_content_identity",
    "refuse_denied_frame",
    "assert_h5_unchanged",
    "pool_h5_content_identity",
    "refuse_denied_pool_h5",
    "refuse_denied_pool_h5_digest",
    "refuse_unexpected_h5_digest",
    "LEGACY_NULLABLE_STAGING_ARTIFACT_KIND",
    "POPULACE_BLOCK_LADDER_SHA256_ATTR",
    "POPULACE_BLOCK_LADDER_VINTAGES_ATTR",
    "POPULACE_LOCATION_CLONES_ATTR",
    "POPULACE_LOCATION_RULE_ATTR",
    "POPULACE_LOCATION_SEED_ATTR",
    "US_MULTISPINE_AGREEMENT_DIAGNOSTICS_ARTIFACT_KIND",
    "US_LEGACY_MULTISPINE_POOL_CHECKPOINT_MATERIALIZER_VERSION",
    "US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION",
    "US_MULTISPINE_POOL_H5_ARTIFACT_KIND",
    "US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND",
    "US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION",
    "US_STACKED_POOL_OPERATOR_ORDER",
    "US_STACKED_BLOCK_LOCATION_ALGORITHM_ID",
    "US_STACKED_BLOCK_LOCATION_DIGEST_COLUMNS",
    "US_STACKED_BLOCK_LOCATION_ROOT_ATTRIBUTES",
    "US_STACKED_POOL_BLOCK_LOCATION_OPERATOR_ORDER",
    "expected_us_stacked_block_location_contract",
    "identify_us_multispine_pool_manifest",
    "ordered_household_block_location_receipt",
    "us_stacked_pool_operator_order",
    "load_authenticated_us_multispine_pool_for_release",
    "load_authenticated_us_multispine_pool_for_scoring",
    "LegacyCalibratedUSH5Households",
    "load_legacy_calibrated_us_h5",
    "load_legacy_calibrated_us_h5_columns",
    "load_simulation_ready_us_multispine_pool",
    "load_simulation_ready_us_multispine_pool_manifest",
    "read_nullable_us_h5_metadata",
    "reference_person_rule_attributes",
    "require_authenticated_us_multispine_pool_h5",
    "restore_reference_person_rules",
    "StreamedEntityTable",
    "us_multispine_pool_release_receipt",
    "write_nullable_us_h5",
    "write_streamed_nullable_us_h5",
]

LEGACY_NULLABLE_STAGING_ARTIFACT_KIND = "nullable_precalibration_staging_h5"
US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND = "populace_us_multispine_pool_manifest"
US_MULTISPINE_POOL_H5_ARTIFACT_KIND = "populace_us_multispine_input_pool"
US_MULTISPINE_AGREEMENT_DIAGNOSTICS_ARTIFACT_KIND = (
    "populace_us_multispine_agreement_diagnostics"
)
# 10 binds the humanitarian-immigration composition gate into the stacked
# operator order and authenticated terminal-gate surface, and the portable
# authenticated primary-QRF worker identity.
# 9 binds the post-assembly household-geography assignment receipt and its
# authenticated release-vintage authorities.
# 8 binds the nullable-boolean-capable physical H5 materializer in both the
# stacked manifest receipt and the H5's frozen metadata key.
# 7 binds the complete late-producer resource semantics and removes the PUF
# callback's duplicate outer-order entry; the callback is a node inside the DAG.
# 6 additionally bound the independently carried late-producer transition
# authority and restores its immutable Frame-metadata anchor on H5 load.
# Schema 5 can authenticate the DAG receipt's structure, but cannot prove that
# the published receipt is the one authorized by the generating transition.
US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION = 10
US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION = 3
"""Version 3 atomically binds release CD provenance attrs; v2 added BooleanDtype."""
_LEGACY_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION = 4
_LEGACY_PORTABLE_WORKER_MANIFEST_SCHEMA_VERSION = 9
_METADATA_KEY = "_populace_staging_metadata"
_TIME_PERIOD_KEY = "_time_period"
_LOWERCASE_SHA256 = re.compile(r"[0-9a-f]{64}")
_STACKED_PIPELINE = "us-stacked-pool"
_STACKED_SPINE_MANIFEST_VERSION = 4
_STACKED_SURVEY_CHANNELS = ("asec", "acs")
_STACKED_SAMPLE_RUNG_TOKENS: Mapping[float, str] = {
    0.01: "f001",
    0.04: "f004",
    0.10: "f010",
    0.25: "f025",
    1.00: "f100",
}
US_STACKED_POOL_OPERATOR_ORDER = (
    "assemble_stacked_spine",
    "assign_us_puma_ladder",
    "prepare_multispine_source_inputs_for_clone",
    "gap_fill_stacked_spine",
    "run_stacked_late_producer_dag",
    "prepare_stacked_tail_derivation",
    "derive_multispine_pool_inputs",
    "seed_multispine_pool_inputs",
    "materialize_multispine_agreement_outputs",
    "stacked_completeness_gate",
    "by_origin_battery",
    "us_immigration_composition_gate",
)
_STACKED_TERMINAL_GATE_NAMES = frozenset(
    {
        "us_stacked_completeness",
        "us_by_origin_battery",
        "immigration_composition",
    }
)


def _marked_gate_failed(manifest: Mapping[str, object]) -> bool:
    """Whether a pool manifest is marked ``gate_failed``: its own checks
    failed, and only a run that doesn't enforce its checks reads it. A pool
    built with ``--checks report`` (2.1 · 4) goes on past a failed location,
    hours-worked or weights-audit check, so such a manifest may record a
    failed location verdict and, beside its end checks in ``agreement_gate``,
    the failed verdicts of the stages before its end."""

    return manifest.get("status") == "gate_failed" and (
        manifest.get("simulation_ready") is False
    )


def _admits_extra_failed_verdicts(
    manifest: Mapping[str, object],
    gates: Mapping[str, object],
    required: frozenset[str],
) -> bool:
    """Whether ``gates``, a pool's ``agreement_gate`` verdicts, are the
    ``required`` ones, or, on a manifest marked ``gate_failed``, those and
    failed verdicts of the stages before the pool's end."""

    names = set(gates)
    if names == required:
        return True
    return (
        required < names
        and _marked_gate_failed(manifest)
        and all(
            isinstance(gates[name], Mapping) and gates[name].get("passed") is False
            for name in names - required
        )
    )


def _admits_location_verdicts(
    manifest: Mapping[str, object],
    passed: object,
    gates_passed: Sequence[object],
) -> bool:
    """Whether a pool's location receipt verdicts may stand: every one
    passed, or, on a manifest marked ``gate_failed``, failed verdicts the
    receipt records consistently, its own ``passed`` being whether every one
    of its gates passed."""

    verdicts = (passed, *gates_passed)
    if not all(isinstance(verdict, bool) for verdict in verdicts):
        return False
    if all(verdicts):
        return True
    return passed == all(gates_passed) and _marked_gate_failed(manifest)


#: The stacked operator order attested schema-9 pools sealed, before the
#: humanitarian-immigration composition gate joined it. A literal, not a
#: function of the current order: history must not move when the present does.
_SCHEMA9_STACKED_POOL_OPERATOR_ORDER = (
    "assemble_stacked_spine",
    "assign_us_puma_ladder",
    "prepare_multispine_source_inputs_for_clone",
    "gap_fill_stacked_spine",
    "run_stacked_late_producer_dag",
    "prepare_stacked_tail_derivation",
    "derive_multispine_pool_inputs",
    "seed_multispine_pool_inputs",
    "materialize_multispine_agreement_outputs",
    "stacked_completeness_gate",
    "by_origin_battery",
)
# ``--location-rule block_v1`` (microcosm#696) replaces only the geography
# slot: one 2020 census block per household drawn within its finest source
# geography, every other geography looked up from that block.  The id is the
# block-location rule id every US line records
# (``block_location.US_BLOCK_LOCATION_RULE_ID``; a test pins the equality).
US_STACKED_BLOCK_LOCATION_ALGORITHM_ID = "us_block_location.population_draw.v1"
US_STACKED_POOL_BLOCK_LOCATION_OPERATOR_ORDER = tuple(
    "assign_us_block_location" if operator == "assign_us_puma_ladder" else operator
    for operator in US_STACKED_POOL_OPERATOR_ORDER
)
# Ordered native-household digest columns of a block_v1 assignment.  Every
# other location column is a ladder lookup of ``block_geoid``.
US_STACKED_BLOCK_LOCATION_DIGEST_COLUMNS = (
    "household_id",
    "block_geoid",
    "puma",
    CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
    "county_fips",
)
_STACKED_BLOCK_LOCATION_COHERENT_COLUMNS = (
    "block_geoid",
    "tract_geoid",
    "county_fips",
    COUNTY_FIPS_2023_COLUMN,
    "place_fips",
    "sldu",
    "sldl",
    "cbsa_code",
    "puma",
    CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
)
US_STACKED_BLOCK_LOCATION_ROOT_ATTRIBUTES = (
    POPULACE_LOCATION_RULE_ATTR,
    POPULACE_LOCATION_SEED_ATTR,
    POPULACE_LOCATION_CLONES_ATTR,
    POPULACE_BLOCK_LADDER_SHA256_ATTR,
    POPULACE_BLOCK_LADDER_VINTAGES_ATTR,
)
_STACKED_BLOCK_LOCATION_RULE = "block_v1"
_STACKED_BLOCK_LADDER_ROLE = "block_ladder"
_STACKED_BLOCK_LADDER_SOURCE_REF = "source:us_block_ladder_2020_puma"
_STACKED_CPS_ASEC_ROLE_PREFIX = "cps_asec_household_geography_"
_STACKED_CD_CROSSWALK_ROLE = "congressional_district_vintage_crosswalk"
_LEGACY_POOL_OPERATOR_ORDER = (
    "assemble",
    "clone",
    "impute",
    "derive",
    "seed",
    "simulate",
    "agreement",
)
_LEGACY_POOL_CHECKPOINT_ARTIFACT_KIND = (
    "populace_us_multispine_pool_checkpoint_provenance"
)
_LEGACY_POOL_CHECKPOINT_SCHEMA_VERSION = 1
# 4: PUF finalization restores CPS-reported Social Security on tax-detail
# clones. Earlier transferred and simulated checkpoints must rebuild on resume.
# 5: ACS pre-subsidy rent QRF and PUF housing deductions condition strictly on
# housing tenure. Earlier transferred and simulated checkpoints must rebuild on
# resume.
# 6: The immigration stage draws the humanitarian statuses under pooled
# control scaling and reconciles them (microcosm#767). Earlier checkpoints
# must rebuild on resume, so none carries the earlier statuses forward.
# 7: A tax unit's drawn PUF totals go to its head and spouse, and a dependent
# keeps the survey's amounts (microcosm#2105). No ACS person under 15 has drawn
# income either, after the ACS transfer or on a copied record. The housing stage
# draws property tax for CPS owner households (microcosm#2242).
# Copies keep the tax record's IRA and self-employed pension deductions
# split by earnings. Earlier checkpoints must rebuild on resume, because
# no other field of this identity changes with these rules.
# 8: Earlier finalization clipped long-term capital losses on the copies.
# 9: Survey totals use one SCF contributor's proportions. The copy model
# learns its three predictions from those amounts.
# 10: Copies place education credits on students. Tuition carries the facts of
# one credit. Signed Schedule C income stays, with its qualification flags.
# 11: Service flags follow survey businesses. Retirement placement and
# prediction use both business columns.
# 12: An owner household whose copy drew no property tax keeps the survey's
# (microcosm#2242).
# 13: The disability stage also supplies tax_exempt_disability_benefits.
# Earlier checkpoints cannot resume because they lack this person column.
US_LEGACY_MULTISPINE_POOL_CHECKPOINT_MATERIALIZER_VERSION = 13
# Finished schema-4 publications retain the same reading contract. Keep this
# allowlist independent of the current resume version so future producer bumps
# require an explicit publication-compatibility review. Versions 6 (#767) and 7
# (#2105, #2242) change stage values, not the publication's reading contract.
# Versions 8 to 12 also change only the amounts and facts stored.
_LEGACY_READABLE_CHECKPOINT_MATERIALIZER_VERSIONS = frozenset(
    {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}
)
_LEGACY_REQUIRED_STAGE_RECEIPTS = frozenset({"impute", "derive", "seed", "simulate"})
_STACKED_ONLY_MANIFEST_FIELDS = frozenset(
    {
        "pipeline",
        "release_id",
        "sampling",
        "clone_attachment",
        "geography_assignment",
        "input_pins_digest",
        "late_producer_transition_authority_sha256",
        "stack_manifest",
        "terminal_gates",
        "worker_execution_authentication",
    }
)
_REQUIRED_SCHEMA_NINE_STACKED_MANIFEST_FIELDS = frozenset(
    {
        "pipeline",
        "operator_order",
        "sampling",
        "stack_manifest",
        "geography_assignment",
        "stage_receipts",
    }
)
_REQUIRED_CURRENT_STACKED_MANIFEST_FIELDS = (
    _REQUIRED_SCHEMA_NINE_STACKED_MANIFEST_FIELDS | {"worker_execution_authentication"}
)


def _stacked_manifest_markers(manifest: Mapping[str, object]) -> set[str]:
    """Return every top-level or nested field that proves stacked lineage."""

    markers = set(manifest) & set(_STACKED_ONLY_MANIFEST_FIELDS)
    operator_order = manifest.get("operator_order")
    if isinstance(operator_order, list) and any(
        operator
        in {
            "assemble_stacked_spine",
            "run_stacked_late_producer_dag",
            "by_origin_battery",
        }
        for operator in operator_order
    ):
        markers.add("operator_order[stacked]")
    stage_receipts = manifest.get("stage_receipts")
    impute = (
        stage_receipts.get("impute") if isinstance(stage_receipts, Mapping) else None
    )
    if isinstance(impute, Mapping) and set(impute) & {
        "stacked_late_producer_dag",
        "stacked_post_puf_transfer",
    }:
        markers.add("stage_receipts.impute[stacked]")
    pool_h5 = manifest.get("pool_h5")
    if isinstance(pool_h5, Mapping) and "materializer_version" in pool_h5:
        markers.add("pool_h5.materializer_version")
    return markers


def _validate_canonical_legacy_envelope(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
) -> None:
    """Authenticate known schema-4 publications, independently of resume."""

    failures: list[str] = []
    if manifest.get("operator_order") != list(_LEGACY_POOL_OPERATOR_ORDER):
        failures.append("operator_order")
    stage_receipts = manifest.get("stage_receipts")
    if not isinstance(stage_receipts, Mapping) or not (
        _LEGACY_REQUIRED_STAGE_RECEIPTS <= set(stage_receipts)
    ):
        failures.append("stage_receipts")
    checkpoints = manifest.get("stage_checkpoints")
    if not isinstance(checkpoints, Mapping):
        failures.append("stage_checkpoints")
    else:
        expected_checkpoint_identity = {
            "artifact_kind": _LEGACY_POOL_CHECKPOINT_ARTIFACT_KIND,
            "schema_version": _LEGACY_POOL_CHECKPOINT_SCHEMA_VERSION,
        }
        materializer_version = checkpoints.get("materializer_version")
        if (
            type(materializer_version) is not int
            or materializer_version
            not in _LEGACY_READABLE_CHECKPOINT_MATERIALIZER_VERSIONS
            or any(
                checkpoints.get(key) != value
                for key, value in expected_checkpoint_identity.items()
            )
        ):
            failures.append("stage_checkpoints.identity")
        stages = checkpoints.get("stages")
        if isinstance(stages, Mapping) and any(
            not isinstance(receipt, Mapping)
            or type(receipt.get("materializer_version")) is not int
            or receipt.get("materializer_version") != materializer_version
            for receipt in stages.values()
        ):
            failures.append("stage_checkpoints.stages")
    agreement = manifest.get("agreement_gate")
    gates = agreement.get("gates") if isinstance(agreement, Mapping) else None
    if not isinstance(gates, Mapping) or not _admits_extra_failed_verdicts(
        manifest, gates, frozenset({"us_spine_agreement"})
    ):
        failures.append("agreement_gate.us_spine_agreement")
    if failures:
        raise ValueError(
            f"US multispine pool manifest {manifest_path} is not a canonical "
            f"legacy envelope; invalid={sorted(failures)}."
        )


def _validated_pool_manifest_envelope(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
) -> str:
    """Classify only an unambiguous schema-bound legacy or stacked envelope."""

    schema_version = manifest.get("schema_version")
    markers = _stacked_manifest_markers(manifest)
    if schema_version in {
        _LEGACY_PORTABLE_WORKER_MANIFEST_SCHEMA_VERSION,
        US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION,
    }:
        required = (
            _REQUIRED_SCHEMA_NINE_STACKED_MANIFEST_FIELDS
            if schema_version == _LEGACY_PORTABLE_WORKER_MANIFEST_SCHEMA_VERSION
            else _REQUIRED_CURRENT_STACKED_MANIFEST_FIELDS
        )
        missing = required - set(manifest)
        if manifest.get("pipeline") != _STACKED_PIPELINE or missing:
            raise ValueError(
                f"US multispine pool manifest {manifest_path} has an "
                "ambiguous stacked envelope; "
                f"missing={sorted(missing)}."
            )
        return "stacked"
    if schema_version == _LEGACY_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION:
        if markers:
            raise ValueError(
                f"US multispine pool manifest {manifest_path} legacy envelope "
                f"carries stacked-only field(s) {sorted(markers)}."
            )
        _validate_canonical_legacy_envelope(manifest, manifest_path=manifest_path)
        return "legacy"
    raise ValueError(
        f"US multispine pool manifest {manifest_path} has an unsupported "
        "artifact binding."
    )


def _validated_stacked_sampling_manifest_binding(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
) -> Mapping[str, object] | None:
    """Authenticate the production-wide survey rung carried by a stack.

    The adjacent-year ASEC join runs after the two survey arms are sampled.
    Release gates may therefore consume the configured production rung only
    after the pool manifest proves that its top-level sampling receipt, frozen
    stack manifest, and both per-arm sample receipts all name the same value.
    Legacy two-spine manifests have no production-wide stack receipt and return
    ``None``.
    """

    if manifest.get("pipeline") != _STACKED_PIPELINE:
        return None

    label = f"US stacked pool manifest {manifest_path}"
    sampling = _mapping(manifest.get("sampling"), label=f"{label}.sampling")
    stack_manifest = _mapping(
        manifest.get("stack_manifest"),
        label=f"{label}.stack_manifest",
    )
    if stack_manifest.get("version") != _STACKED_SPINE_MANIFEST_VERSION:
        raise ValueError(
            f"{label} stack manifest must have production version "
            f"{_STACKED_SPINE_MANIFEST_VERSION}."
        )

    sampling_fraction = sampling.get("sample_fraction")
    stack_fraction = stack_manifest.get("sample_fraction")
    for location, value in (
        ("sampling.sample_fraction", sampling_fraction),
        ("stack_manifest.sample_fraction", stack_fraction),
    ):
        if type(value) is not float or not np.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError(f"{label} {location} must be a finite float in (0, 1].")
    if sampling_fraction != stack_fraction:
        raise ValueError(
            f"{label} sampling.sample_fraction differs from "
            "stack_manifest.sample_fraction."
        )
    expected_token = _STACKED_SAMPLE_RUNG_TOKENS.get(sampling_fraction)
    if expected_token is None or sampling.get("fraction_token") != expected_token:
        raise ValueError(
            f"{label} sampling fraction/token pair is not an approved stacked rung."
        )

    sampling_seed = sampling.get("sample_seed")
    stack_seed = stack_manifest.get("sample_seed")
    if (
        isinstance(sampling_seed, bool)
        or not isinstance(sampling_seed, int)
        or sampling_seed < 0
        or isinstance(stack_seed, bool)
        or not isinstance(stack_seed, int)
        or stack_seed != sampling_seed
    ):
        raise ValueError(
            f"{label} sampling.sample_seed and stack_manifest.sample_seed must "
            "be the same non-negative integer."
        )

    survey_samples = _mapping(
        stack_manifest.get("survey_samples"),
        label=f"{label}.stack_manifest.survey_samples",
    )
    if set(survey_samples) != set(_STACKED_SURVEY_CHANNELS):
        raise ValueError(
            f"{label} stack survey samples must exactly cover "
            f"{list(_STACKED_SURVEY_CHANNELS)}."
        )
    realized_households = _mapping(
        sampling.get("realized_households"),
        label=f"{label}.sampling.realized_households",
    )
    if set(realized_households) != set(_STACKED_SURVEY_CHANNELS):
        raise ValueError(
            f"{label} realized-household counts must exactly cover "
            f"{list(_STACKED_SURVEY_CHANNELS)}."
        )
    for channel in _STACKED_SURVEY_CHANNELS:
        sample = _mapping(
            survey_samples[channel],
            label=f"{label}.stack_manifest.survey_samples.{channel}",
        )
        sample_fraction = sample.get("fraction")
        if type(sample_fraction) is not float or sample_fraction != sampling_fraction:
            raise ValueError(
                f"{label} {channel} survey-sample fraction differs from the "
                "production sampling rung."
            )
        sample_seed = sample.get("seed")
        if (
            isinstance(sample_seed, bool)
            or not isinstance(sample_seed, int)
            or sample_seed != sampling_seed
        ):
            raise ValueError(
                f"{label} {channel} survey-sample seed differs from the "
                "production sample seed."
            )
        realized = sample.get("realized_household_count")
        top_realized = realized_households[channel]
        if (
            isinstance(realized, bool)
            or not isinstance(realized, int)
            or realized < 1
            or isinstance(top_realized, bool)
            or not isinstance(top_realized, int)
            or top_realized != realized
        ):
            raise ValueError(
                f"{label} {channel} realized-household count is malformed or "
                "inconsistent."
            )

    expected_stack_sha256 = sampling.get("stack_manifest_sha256")
    if (
        not isinstance(expected_stack_sha256, str)
        or _LOWERCASE_SHA256.fullmatch(expected_stack_sha256) is None
    ):
        raise ValueError(f"{label} sampling stack-manifest SHA-256 is malformed.")
    canonical_stack = json.dumps(
        stack_manifest,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if hashlib.sha256(canonical_stack).hexdigest() != expected_stack_sha256:
        raise ValueError(
            f"{label} sampling stack-manifest SHA-256 does not match its receipt."
        )
    return stack_manifest


class AuthenticatedPoolH5MismatchError(RuntimeError):
    """A pool H5 no longer matches the bytes authenticated by its manifest."""


class H5RefusalError(ValueError):
    """A deny-list or changed-file refusal that can be displayed to the caller."""


def _file_sha256_stream(path: str | Path) -> str:
    """Stream a file's SHA-256 (a pool H5 is gigabytes)."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(value: object) -> str:
    raw = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


#: Version of the packaging-independent content identity. Version 2 hashes the
#: sorted multiset of household weights with the household count: no ids, no
#: optional columns, no row order, so relabelling ids or dropping provenance
#: columns leaves it unchanged while any change to the weights changes it.
POOL_CONTENT_IDENTITY_VERSION = 2


def content_identity_of_household_weights(weights: np.ndarray) -> str:
    """Version-2 content identity of a household weight vector."""

    values = np.sort(np.asarray(weights, dtype=np.float64))
    canonical = (
        f"v{POOL_CONTENT_IDENTITY_VERSION}\n{len(values)}\n"
        + "\n".join(f"{value:.17g}" for value in values)
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def pool_h5_content_identity(path: str | Path) -> str | None:
    """Content identity of an H5's household weights, or ``None`` if it has none.

    A whole-file digest changes when the artifact-metadata table is dropped
    or the file is re-serialized; the household weights do not. A
    fixed-format household table gives up its ``household_weight`` column
    alone; any other table is read whole. An unreadable file, table or column
    gives ``None``; weights that are not numbers raise, as they always did.
    Reading one column means a household table that is damaged only in other
    columns now gives an identity where the whole read gave ``None``.
    """

    try:
        with pd.HDFStore(path, mode="r") as store:
            if "/household" not in store.keys():
                return None
            weights = _stored_household_weight_column(store)
    except Exception:  # noqa: BLE001 - unreadable or not an HDF file
        return None
    if weights is None:
        return None
    return content_identity_of_household_weights(weights.to_numpy(dtype=np.float64))


def _stored_household_weight_column(store: pd.HDFStore) -> pd.Series | None:
    """The stored ``household_weight`` column as pandas reads it, or ``None``.

    Read alone from a fixed-format household table, and from the whole table
    otherwise (pandas' own read, without the nullable-Boolean restoration, as
    before).
    """

    try:
        reader = FixedFrameTableReader(store, "household")
    except Exception:  # noqa: BLE001 - not readable in parts: read it whole
        reader = None
    if reader is not None and (
        _HOUSEHOLD_WEIGHT_COLUMN not in reader.nullable_boolean_columns
    ):
        if _HOUSEHOLD_WEIGHT_COLUMN not in reader.columns:
            return None
        return reader.read_columns([_HOUSEHOLD_WEIGHT_COLUMN])[_HOUSEHOLD_WEIGHT_COLUMN]
    table = store.get("household")
    if not isinstance(table, pd.DataFrame) or (
        _HOUSEHOLD_WEIGHT_COLUMN not in table.columns
    ):
        return None
    return table[_HOUSEHOLD_WEIGHT_COLUMN]


def frame_content_identity(frame: Frame) -> str:
    """Content identity of a loaded frame's household weights (in memory)."""

    return content_identity_of_household_weights(frame.weights_for("household").values)


def _refuse_denied_content_identity(identity: str, *, consumer: str, how: str) -> None:
    for denied_run_id, denied_publication in DENIED_POOL_PUBLICATIONS.items():
        if identity == denied_publication.content_identity_sha256:
            raise H5RefusalError(
                f"{consumer}: content identity {identity} ({how}) is the pool of "
                f"denied publication {denied_run_id!r} (release_id="
                f"{denied_publication.release_id!r}) and is refused even after "
                "repackaging, metadata stripping, or relabelling. Reason: "
                f"{denied_publication.reason}. Reference: "
                f"{denied_publication.reference}."
            )


def refuse_denied_content_identity(identity: str, *, consumer: str, how: str) -> None:
    """Refuse a content identity on the sealed deny-list (public wrapper)."""

    _refuse_denied_content_identity(identity, consumer=consumer, how=how)


def refuse_denied_frame(frame: Frame, *, consumer: str) -> str:
    """Refuse a loaded frame whose household weights are a denied pool's.

    Computed from memory, after the read, so a file swapped between the
    on-disk checks and the read is still caught by what was actually loaded.
    Returns the identity for receipts.
    """

    identity = frame_content_identity(frame)
    _refuse_denied_content_identity(identity, consumer=consumer, how="loaded frame")
    return identity


def refuse_denied_pool_h5_digest(sha256: str, *, consumer: str) -> None:
    """Refuse an H5 whose bytes are a denied publication's pool, however presented."""

    for denied_run_id, denied_publication in DENIED_POOL_PUBLICATIONS.items():
        if sha256 == denied_publication.pool_h5_sha256:
            raise H5RefusalError(
                f"{consumer}: H5 bytes (SHA-256 {sha256}) are the pool of denied "
                f"publication {denied_run_id!r} (release_id="
                f"{denied_publication.release_id!r}) and are refused even without "
                f"pool identity metadata. Reason: {denied_publication.reason}. "
                f"Reference: {denied_publication.reference}."
            )


def refuse_denied_pool_h5(path: str | Path, *, consumer: str) -> str:
    """The central refusal boundary for every generic H5 ingress.

    Checks the file's byte digest and its packaging-independent content
    identity against the sealed deny-list, and returns the byte digest so the
    caller can verify with :func:`assert_h5_unchanged` after it has read the
    file (a pathname can be replaced between hashing and reading).
    """

    sha256 = _file_sha256_stream(path)
    refuse_denied_pool_h5_digest(sha256, consumer=consumer)
    identity = pool_h5_content_identity(path)
    if identity is not None:
        _refuse_denied_content_identity(identity, consumer=consumer, how="on disk")
    return sha256


def assert_h5_unchanged(path: str | Path, sha256: str, *, consumer: str) -> None:
    """Refuse a read whose file changed between the refusal check and the read."""

    observed = _file_sha256_stream(path)
    if observed != sha256:
        raise H5RefusalError(
            f"{consumer}: {path} changed while being read (SHA-256 {sha256} before, "
            f"{observed} after); the read is refused."
        )


def refuse_unexpected_h5_digest(
    path: str | Path,
    sha256: str,
    expected_sha256: str | None,
    *,
    consumer: str,
) -> None:
    """Refuse a file whose bytes are not the ones a caller hashed before.

    ``sha256`` is the file's digest when the loader opened it. A caller that
    recorded the file's digest earlier (for a run identity) or reads one file
    in several parts passes it as ``expected_sha256``; ``None`` checks
    nothing. The loaders also refuse a file whose digest when they close it
    differs from its digest when they opened it, so a read this lets through
    found the caller's bytes at both points. Both digests are taken by path,
    so a file replaced and put back while one read holds it open is not seen.
    The digest is compared as given: a SHA-256 hex digest in lower case, as
    ``hashlib`` writes it.
    """

    if expected_sha256 is None:
        return
    if not isinstance(expected_sha256, str):
        raise TypeError(
            f"{consumer}: expected_sha256 must be a hex digest string or None, "
            f"got {type(expected_sha256).__name__}."
        )
    if sha256 != expected_sha256:
        raise ValueError(
            f"{consumer}: {path} is not the file the caller hashed (SHA-256 "
            f"{sha256} now, {expected_sha256} expected); the read is refused."
        )


@dataclass(frozen=True)
class AuthenticatedPoolH5:
    """Immutable identity of the pool H5 authorized by one manifest buffer."""

    path: Path
    sha256: str
    size_bytes: int
    publication_run_id: str
    manifest_sha256: str
    manifest_payload_sha256: str | None = None
    content_identity_sha256: str | None = None
    worker_execution_authentication: Mapping[str, object] | None = None
    _legacy_worker_authentication: (
        worker_identity_runtime.LegacyWorkerIdentityAuthentication | None
    ) = None

    def verified_digest(self, *, consumer: str) -> str:
        """Re-verify the pathname and return only the authenticated digest."""

        try:
            observed_sha256, observed_size_bytes = _file_sha256_and_size(self.path)
        except OSError as exc:
            raise AuthenticatedPoolH5MismatchError(
                "AuthenticatedPoolH5MismatchError: authenticated pool H5 "
                f"became unreadable at consumer {consumer!r}: {self.path}; "
                f"expected sha256={self.sha256}, size_bytes={self.size_bytes}."
            ) from exc
        if observed_sha256 != self.sha256 or observed_size_bytes != self.size_bytes:
            self._raise_mismatch(
                consumer=consumer,
                observed_sha256=observed_sha256,
                observed_size_bytes=observed_size_bytes,
            )
        return self.sha256

    def copy_verified_to(self, destination: str | Path, *, consumer: str) -> Path:
        """Atomically copy the authenticated bytes and reject a raced source."""

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            self.verified_digest(consumer=f"{consumer} source preflight")
            _copy_file_bytes(self.path, temporary)
            observed_sha256, observed_size_bytes = _file_sha256_and_size(temporary)
            if observed_sha256 != self.sha256 or observed_size_bytes != self.size_bytes:
                self._raise_mismatch(
                    consumer=f"{consumer} copied bytes",
                    observed_sha256=observed_sha256,
                    observed_size_bytes=observed_size_bytes,
                )
            os.replace(temporary, destination)
        except AuthenticatedPoolH5MismatchError:
            temporary.unlink(missing_ok=True)
            raise
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise AuthenticatedPoolH5MismatchError(
                "AuthenticatedPoolH5MismatchError: authenticated pool H5 "
                f"became unreadable at {consumer!r}: {self.path}; expected "
                f"sha256={self.sha256}, size_bytes={self.size_bytes}."
            ) from exc
        return destination

    def _raise_mismatch(
        self,
        *,
        consumer: str,
        observed_sha256: str,
        observed_size_bytes: int,
    ) -> None:
        raise AuthenticatedPoolH5MismatchError(
            "AuthenticatedPoolH5MismatchError: authenticated pool H5 changed "
            f"at consumer {consumer!r}: {self.path}; expected "
            f"sha256={self.sha256}, size_bytes={self.size_bytes}, observed "
            f"sha256={observed_sha256}, size_bytes={observed_size_bytes}."
        )


def identify_us_multispine_pool_manifest(path: str | Path) -> Path | None:
    """Return the required sidecar when an H5 positively identifies as a pool.

    A successful pool publication writes ``<stem>.manifest.json`` beside the
    H5 and stamps the H5's artifact-metadata row. Either identity is enough to
    require the manifest. The caller must still authenticate that manifest;
    this classifier deliberately does not turn sidecar existence into trust.
    """

    h5_path = Path(path)
    manifest_path = h5_path.with_suffix(".manifest.json")
    manifest_identifies_pool = False
    if manifest_path.is_file():
        try:
            sibling_manifest = _read_json_object(
                manifest_path,
                label="candidate US multispine pool manifest",
            )
        except (OSError, ValueError):
            sibling_manifest = None
        manifest_identifies_pool = (
            isinstance(sibling_manifest, Mapping)
            and sibling_manifest.get("artifact_kind")
            == US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND
        )

    # A generic PolicyEngine H5 has no Microcosm artifact-metadata table. Open
    # the key inventory first so an unreadable non-pool fixture stays on the
    # generic path, while a present-but-malformed identity row remains a hard
    # error instead of becoming a receipt bypass.
    try:
        with pd.HDFStore(h5_path, mode="r") as store:
            has_artifact_metadata = _METADATA_KEY in {
                key.lstrip("/") for key in store.keys()
            }
    except Exception:
        has_artifact_metadata = False

    h5_identifies_pool = False
    if has_artifact_metadata:
        metadata = read_nullable_us_h5_metadata(h5_path)
        h5_identifies_pool = (
            metadata.get("artifact_kind") == US_MULTISPINE_POOL_H5_ARTIFACT_KIND
        )
    if manifest_identifies_pool or h5_identifies_pool:
        return manifest_path
    return None


def require_authenticated_us_multispine_pool_h5(
    requested_path: str | Path,
    authenticated_pool_h5: AuthenticatedPoolH5,
    *,
    consumer: str,
) -> Path:
    """Require one sidecar to authorize the exact H5 supplied by a consumer."""

    requested = Path(requested_path).resolve()
    authenticated = authenticated_pool_h5.path.resolve()
    if authenticated != requested:
        raise ValueError(
            f"{consumer} supplied US multispine pool H5 {requested}, but its "
            f"sibling manifest authenticates a different H5 {authenticated}."
        )
    return authenticated


def us_multispine_pool_release_receipt(
    manifest: Mapping[str, object],
    authenticated_pool_h5: AuthenticatedPoolH5,
    *,
    checks_mode: CheckGroupMode,
) -> dict[str, object]:
    """Build self-contained release evidence from an authenticated pool.

    ``checks_mode`` is the mode of the check run that reads the pool (the
    national build's or the release preflight's ``--checks``). A pool whose
    own checks failed (``status: gate_failed``) is evidence only for a run
    that doesn't enforce: ``enforce`` refuses it, ``report`` and ``skip``
    carry its red verdict in the receipt.
    """

    if authenticated_pool_h5.manifest_payload_sha256 != _canonical_json_sha256(
        manifest
    ):
        raise ValueError(
            "Authenticated pool manifest payload changed before release receipt "
            "construction."
        )
    worker_authentication = authenticated_pool_h5.worker_execution_authentication
    manifest_schema_version = manifest.get("schema_version")
    if (
        manifest_schema_version == _LEGACY_PORTABLE_WORKER_MANIFEST_SCHEMA_VERSION
        or authenticated_pool_h5._legacy_worker_authentication is not None
        or (
            worker_authentication is not None
            and (
                worker_authentication.get("purpose") == "scoring_only"
                or "compatibility_attestation_sha256" in worker_authentication
            )
        )
    ):
        raise ValueError(
            "Scoring-only worker identity compatibility evidence cannot become "
            "a release receipt."
        )
    manifest_worker_authentication = manifest.get("worker_execution_authentication")
    if manifest_schema_version == US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION:
        if (
            worker_authentication is None
            or manifest_worker_authentication != worker_authentication
        ):
            raise ValueError(
                "Authenticated current worker identity evidence changed before "
                "release receipt construction."
            )
    elif (
        manifest_worker_authentication is not None or worker_authentication is not None
    ):
        raise ValueError(
            "A non-current pool manifest carries unsupported worker identity evidence."
        )

    # The scoring-only loader may authenticate a denied publication; nothing
    # it returns may become release evidence.
    for denied_run_id, denied_publication in DENIED_POOL_PUBLICATIONS.items():
        if (
            authenticated_pool_h5.publication_run_id == denied_run_id
            or authenticated_pool_h5.manifest_sha256
            == denied_publication.manifest_sha256
            or authenticated_pool_h5.sha256 == denied_publication.pool_h5_sha256
            or (
                authenticated_pool_h5.content_identity_sha256 is not None
                and authenticated_pool_h5.content_identity_sha256
                == denied_publication.content_identity_sha256
            )
        ):
            raise ValueError(
                f"US multispine pool publication {denied_run_id!r} is on the "
                "sealed deny-list and cannot become a release receipt, even "
                "from scoring-only evidence. Reason: "
                f"{denied_publication.reason}. Reference: "
                f"{denied_publication.reference}."
            )

    status = manifest.get("status")
    simulation_ready = manifest.get("simulation_ready")
    is_ready = status == "simulation_ready" and simulation_ready is True
    is_gate_failed = status == "gate_failed" and simulation_ready is False
    if not is_ready and not is_gate_failed:
        raise ValueError(
            "Authenticated US multispine pool has an unsupported release status "
            f"pair: status={status!r}, simulation_ready={simulation_ready!r}."
        )
    if checks_mode not in CHECK_GROUP_MODES:
        raise ValueError(
            f"checks_mode must be one of {list(CHECK_GROUP_MODES)}, got "
            f"{checks_mode!r}."
        )
    if is_gate_failed and checks_mode == "enforce":
        raise ValueError(
            "Authenticated US multispine pool failed its own checks "
            "(status=gate_failed); only a run that doesn't enforce its checks "
            "(--checks report or skip) may read it."
        )

    agreement_gate = _mapping(
        manifest.get("agreement_gate"),
        label="authenticated US multispine pool agreement_gate",
    )
    expected_passed = is_ready
    if agreement_gate.get("passed") is not expected_passed:
        raise ValueError(
            "Authenticated US multispine pool status disagrees with its "
            "agreement-gate verdict."
        )
    gates = _mapping(
        agreement_gate.get("gates"),
        label="authenticated US multispine pool agreement_gate.gates",
    )
    if not gates:
        raise ValueError(
            "Authenticated US multispine pool agreement gate has no nested "
            "gate verdicts."
        )
    failures: list[dict[str, str]] = []
    nested_passed: list[bool] = []
    for gate_name, gate_payload in gates.items():
        if not isinstance(gate_name, str) or not gate_name:
            raise ValueError(
                "Authenticated US multispine pool agreement gate has an invalid "
                "gate name."
            )
        gate = _mapping(
            gate_payload,
            label=f"authenticated US multispine pool gate {gate_name!r}",
        )
        gate_passed = gate.get("passed")
        gate_failures = gate.get("failures")
        if (
            type(gate_passed) is not bool
            or not isinstance(gate_failures, list)
            or not all(isinstance(failure, str) for failure in gate_failures)
        ):
            raise ValueError(
                f"Authenticated US multispine pool gate {gate_name!r} has an "
                "invalid passed verdict or failure list."
            )
        if gate_passed is bool(gate_failures):
            raise ValueError(
                f"Authenticated US multispine pool gate {gate_name!r} has an "
                "incoherent passed verdict and failure list."
            )
        nested_passed.append(gate_passed)
        failures.extend(
            {"gate": gate_name, "message": failure} for failure in gate_failures
        )
    if all(nested_passed) is not expected_passed:
        raise ValueError(
            "Authenticated US multispine pool aggregate agreement verdict "
            "disagrees with its nested gate verdicts."
        )

    diagnostics = _mapping(
        manifest.get("agreement_diagnostics"),
        label="authenticated US multispine pool agreement_diagnostics",
    )
    gates_json_sha256 = diagnostics.get("sha256")
    if (
        not isinstance(gates_json_sha256, str)
        or _LOWERCASE_SHA256.fullmatch(gates_json_sha256) is None
    ):
        raise ValueError(
            "Authenticated US multispine pool agreement diagnostics have no "
            "valid SHA-256."
        )

    receipt = {
        "artifact_kind": US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
        "status": status,
        "simulation_ready": simulation_ready,
        "manifest_sha256": authenticated_pool_h5.manifest_sha256,
        "publication_run_id": authenticated_pool_h5.publication_run_id,
        "pool_h5_sha256": authenticated_pool_h5.sha256,
        "pool_h5_size_bytes": authenticated_pool_h5.size_bytes,
        "content_identity_sha256": authenticated_pool_h5.content_identity_sha256,
        "agreement_gate_reference": {
            "battery_status": "green" if is_ready else "red",
            "passed": expected_passed,
            "gates_json_sha256": gates_json_sha256,
            "failure_count": len(failures),
            "failures": failures,
            "verdict": dict(agreement_gate),
        },
    }
    if worker_authentication is not None:
        receipt["worker_execution_authentication"] = deepcopy(
            dict(worker_authentication)
        )
    return receipt


# Pandas drops DataFrame.attrs on H5 export. Persist just the two rule
# identities needed to decide whether a rebuild can reuse these draws.
_REFERENCE_PERSON_RULES = (
    ("person", SCF_EDUCATION_DEBT_RULE_ATTR),
    ("household", SIPP_VEHICLE_RULE_ATTR),
)


def reference_person_rule_attributes(frame: Frame) -> dict[str, str]:
    """Return the recorded draw rules as H5 root attributes."""

    return {
        key: rule
        for entity, key in _REFERENCE_PERSON_RULES
        if isinstance(rule := frame.table(entity).attrs.get(key), str) and rule
    }


def restore_reference_person_rules(
    store: pd.HDFStore, tables: Mapping[str, pd.DataFrame]
) -> None:
    """Restore the recorded rules on freshly read tables, including old versions."""

    attributes = store.get_node("/")._v_attrs
    for entity, key in _REFERENCE_PERSON_RULES:
        rule = _hdf_root_attribute_text(attributes, key)
        if rule is not None:
            tables[entity].attrs[key] = rule


def load_legacy_calibrated_us_h5(
    path: str | Path, *, expected_sha256: str | None = None
) -> Frame:
    """Load a legacy US single-year H5 as a calibrated-weight frame.

    Legacy PolicyEngine US artifacts do not expose typed weight provenance
    through ``USSingleYearDataset``.  This loader therefore preserves the
    historical builder contract and labels their household weights
    ``CALIBRATED``.  It is not the loader for the new pre-calibration
    multispine pool, whose importance-weight receipt lives in its manifest.

    With ``expected_sha256``, a file whose bytes are not those is refused
    before any table is read for the frame (:func:`refuse_unexpected_h5_digest`;
    the denied-pool check before it reads the stored household weights).

    The person table holds the four Social Security amounts under their
    build names, whichever names the file stores them under
    (:func:`microcosm.data.us_stored_names.build_tables`).
    """
    # The legacy calibrated loader is a generic entity-table ingress; a denied
    # pool is refused here, by bytes or by content, before any table is read.
    consumer = "legacy calibrated US H5 loader (load_legacy_calibrated_us_h5)"
    sha256 = refuse_denied_pool_h5(path, consumer=consumer)
    refuse_unexpected_h5_digest(path, sha256, expected_sha256, consumer=consumer)

    with pd.HDFStore(Path(path), mode="r") as store:
        tables = build_tables(
            {entity: read_frame_table(store, entity) for entity in US_SCHEMA.entities}
        )
        restore_reference_person_rules(store, tables)
    household_weights = (
        tables["household"].pop("household_weight").to_numpy(dtype=np.float64)
    )
    frame = Frame.adopt(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                household_weights,
                WeightKind.CALIBRATED,
            )
        },
    )
    assert_h5_unchanged(path, sha256, consumer=consumer)
    refuse_denied_frame(frame, consumer=consumer)
    return canonicalize_frame_string_dtypes(
        frame,
        boundary=_LEGACY_CALIBRATED_LOAD_BOUNDARY,
        in_place=True,
    )


#: The string-dtype boundary named in the legacy calibrated loads' refusals.
_LEGACY_CALIBRATED_LOAD_BOUNDARY = "legacy calibrated US H5 load"
_HOUSEHOLD_WEIGHT_COLUMN = "household_weight"


def _structural_columns(entity: str) -> tuple[str, ...]:
    """The columns every partial load reads: the entity's id column and, on the
    person table, every membership column."""

    if entity == US_SCHEMA.person_entity:
        return (
            US_SCHEMA.person_id_column,
            *(US_SCHEMA.membership_column(group) for group in US_SCHEMA.group_entities),
        )
    return (US_SCHEMA.id_column(entity),)


class _LegacyCalibratedTables:
    """A legacy calibrated US H5's entity tables, opened to be read in parts.

    Opening refuses, before any row is read, what ``load_legacy_calibrated_us_h5``
    refuses about the file as a whole: a denied pool by its bytes or by its
    stored household weights, a missing entity table, a table pandas' fixed
    format does not hold, a household table without ``household_weight``, and
    column names the frame's rules refuse (a name on two tables, a stray
    ``<entity>_weight``), read from every stored column name.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        consumer: str,
        expected_sha256: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.consumer = consumer
        self.sha256 = refuse_denied_pool_h5(self.path, consumer=consumer)
        refuse_unexpected_h5_digest(
            self.path, self.sha256, expected_sha256, consumer=consumer
        )
        self.store = pd.HDFStore(self.path, mode="r")
        try:
            self.readers = {
                entity: FixedFrameTableReader(self.store, entity)
                for entity in US_SCHEMA.entities
            }
            if _HOUSEHOLD_WEIGHT_COLUMN not in self.readers["household"].columns:
                raise KeyError(_HOUSEHOLD_WEIGHT_COLUMN)
            validate_entity_column_names(
                US_SCHEMA,
                {entity: self.stored_columns(entity) for entity in US_SCHEMA.entities},
                ("household",),
            )
        except BaseException:
            self.store.close()
            raise

    def stored_columns(self, entity: str) -> list[str]:
        """The table's stored columns; the household's without its weights."""

        return [
            column
            for column in self.readers[entity].columns
            if not (entity == "household" and column == _HOUSEHOLD_WEIGHT_COLUMN)
        ]

    def read_table(self, entity: str, columns: list[str]) -> pd.DataFrame:
        """Whole ``columns`` of one table, as ``read_frame_table`` decodes them."""

        reader = self.readers[entity]
        table = pd.DataFrame(reader.read_columns(columns), index=reader.index())
        table.columns.name = reader.columns_name
        return table

    def checked_whole_columns(self, entity: str, columns: set[str]):
        """Yield ``(column, values)`` for each of ``columns`` read whole.

        Columns read whole are string columns, object columns and number or
        Boolean columns the nullable-Boolean codec names. Each is decoded and
        held to the whole load's value refusals (a non-Boolean value in a
        nullable-Boolean column, an object column mixing strings with other
        values), one stored block at a time. A string column is given as
        decoded; it needs only the dtype conversion, which the caller makes.
        An object column is given as the whole load's string-dtype conversion
        leaves it.
        """

        reader = self.readers[entity]
        for group in reader.whole_column_groups():
            wanted = [column for column in group if column in columns]
            if not wanted:
                continue
            for column, series in reader.read_columns(wanted).items():
                if not isinstance(series.dtype, pd.StringDtype):
                    series = canonical_string_series(
                        series,
                        boundary=_LEGACY_CALIBRATED_LOAD_BOUNDARY,
                        table_name=entity,
                        column=column,
                    )
                yield column, series

    def refuse_bad_whole_values(self, entity: str, columns: set[str]) -> None:
        """Apply :meth:`checked_whole_columns`' refusals and keep nothing."""

        for _column, _values in self.checked_whole_columns(entity, columns):
            pass

    def require_unchanged(self) -> None:
        assert_h5_unchanged(self.path, self.sha256, consumer=self.consumer)

    def close(self) -> None:
        self.store.close()


def _require_us_entities(by_entity: Mapping[str, object], *, what: str) -> None:
    unknown = sorted(set(by_entity) - set(US_SCHEMA.entities))
    if unknown:
        raise ValueError(
            f"{what} asked for from unknown entity table(s) {unknown}; the US "
            f"schema declares {list(US_SCHEMA.entities)}."
        )


def _wanted_columns(
    stored: Iterable[object],
    entity: str,
    columns: Mapping[str, Iterable[str]],
    column_prefixes: Mapping[str, Iterable[str]],
) -> list[object]:
    """The stored columns a partial load keeps, in stored order: the named
    ones, every one a prefix names, the ids and memberships, and
    ``household_weight``."""

    wanted = set(columns.get(entity, ())) | set(_structural_columns(entity))
    if entity == "household":
        wanted.add(_HOUSEHOLD_WEIGHT_COLUMN)
    prefixes = tuple(column_prefixes.get(entity, ()))
    return [
        column
        for column in stored
        if column in wanted
        or (prefixes and isinstance(column, str) and column.startswith(prefixes))
    ]


def _with_stored_social_security_names(
    columns: Mapping[str, Iterable[str]],
) -> dict[str, list[str]]:
    """``columns`` with the stored name of each Social Security build name
    asked for on the person table added, so a partial load finds the column
    under either name."""

    wanted = {entity: list(names) for entity, names in columns.items()}
    person = wanted.get(US_SCHEMA.person_entity)
    if person is not None:
        person.extend(
            REPORTED_SOCIAL_SECURITY_NAMES[name]
            for name in list(person)
            if name in REPORTED_SOCIAL_SECURITY_NAMES
        )
    return wanted


def _person_with_build_names(
    table: pd.DataFrame, unloaded: set[object]
) -> tuple[pd.DataFrame, set[object]]:
    """A partially loaded person table and its unloaded stored columns, with
    the four Social Security amounts under their build names."""

    return (
        build_tables({US_SCHEMA.person_entity: table})[US_SCHEMA.person_entity],
        set(build_columns(list(unloaded))),
    )


def load_legacy_calibrated_us_h5_columns(
    path: str | Path,
    columns: Mapping[str, Iterable[str]],
    *,
    column_prefixes: Mapping[str, Iterable[str]] | None = None,
    expected_sha256: str | None = None,
) -> Frame:
    """:func:`load_legacy_calibrated_us_h5` limited to some columns of each table.

    ``columns`` maps an entity to the columns wanted from its table, and
    ``column_prefixes`` to name prefixes: every stored column a prefix starts
    is wanted too. Each wanted column the table stores is loaded; one it does
    not store is left out, exactly as the whole load would lack it. Every id
    and membership column is always loaded, and ``household_weight`` always
    becomes the frame's calibrated household weights. Every row is loaded.

    The frame's tables raise ``KeyError`` when asked for a stored column that
    was not loaded (:func:`~microcosm.build.fixed_frame_tables.with_unloaded_columns`),
    so a check that reads a column missing from ``columns`` fails instead of
    reading it as absent.

    As in the whole load, the person table holds the four Social Security
    amounts under their build names, and each is asked for by its build
    name, whichever name the file stores it under.

    Every file the whole load refuses is refused: the denied-pool checks, the
    frame's id, membership, weight and column-name rules, a file that changes
    while it is read, and the value checks of every stored column read whole,
    loaded or not (each unloaded one is decoded, checked and dropped, one
    stored block at a time). A file with a table the fixed-format reader
    cannot read in parts (:class:`~microcosm.build.fixed_frame_tables.FixedFrameLayoutError`)
    is read whole, as before, so it is refused or accepted exactly as the
    whole load refuses or accepts it.

    With ``expected_sha256``, a file whose bytes are not those is refused
    before any table is read for the frame (:func:`refuse_unexpected_h5_digest`;
    the denied-pool check before it reads the stored household weights), on
    either path.
    """

    prefixes = column_prefixes or {}
    _require_us_entities(columns, what="Columns")
    _require_us_entities(prefixes, what="Column prefixes")
    consumer = (
        "legacy calibrated US H5 column loader (load_legacy_calibrated_us_h5_columns)"
    )
    try:
        stored = _LegacyCalibratedTables(
            path, consumer=consumer, expected_sha256=expected_sha256
        )
    except FixedFrameLayoutError:
        return _columns_of_the_whole_load(
            path, columns, prefixes, expected_sha256=expected_sha256
        )
    try:
        wanted = _with_stored_social_security_names(columns)
        tables: dict[str, pd.DataFrame] = {}
        for entity in US_SCHEMA.entities:
            loaded = _wanted_columns(
                stored.readers[entity].columns, entity, wanted, prefixes
            )
            unloaded = set(stored.stored_columns(entity)) - set(loaded)
            stored.refuse_bad_whole_values(entity, unloaded)
            table = stored.read_table(entity, loaded)
            if entity == US_SCHEMA.person_entity:
                table, unloaded = _person_with_build_names(table, unloaded)
            tables[entity] = with_unloaded_columns(table, unloaded)
        household_weights = (
            tables["household"].pop(_HOUSEHOLD_WEIGHT_COLUMN).to_numpy(dtype=np.float64)
        )
        frame = Frame.adopt(
            tables,
            US_SCHEMA,
            {"household": Weights(household_weights, WeightKind.CALIBRATED)},
        )
        stored.require_unchanged()
    except FixedFrameLayoutError:
        stored.close()
        return _columns_of_the_whole_load(
            path, columns, prefixes, expected_sha256=expected_sha256
        )
    finally:
        stored.close()
    refuse_denied_frame(frame, consumer=consumer)
    return canonicalize_frame_string_dtypes(
        frame,
        boundary=_LEGACY_CALIBRATED_LOAD_BOUNDARY,
        in_place=True,
    )


def _columns_of_the_whole_load(
    path: str | Path,
    columns: Mapping[str, Iterable[str]],
    column_prefixes: Mapping[str, Iterable[str]],
    *,
    expected_sha256: str | None = None,
) -> Frame:
    """The whole load, limited to the wanted columns afterwards.

    The wanted columns are copied out of the whole load, so the frame holds
    none of its arrays and they are freed when this returns.
    """

    whole = load_legacy_calibrated_us_h5(path, expected_sha256=expected_sha256)
    tables = {}
    for entity in US_SCHEMA.entities:
        table = whole.table(entity)
        loaded = _wanted_columns(table.columns, entity, columns, column_prefixes)
        tables[entity] = with_unloaded_columns(
            table[loaded].copy(), set(table.columns) - set(loaded)
        )
    return Frame.adopt(tables, US_SCHEMA, {"household": whole.weights_for("household")})


class LegacyCalibratedUSH5Households:
    """A legacy calibrated US H5 read some households at a time.

    :meth:`select` gives the frame ``Frame.select`` gives on the whole
    :func:`load_legacy_calibrated_us_h5` frame for the persons of the chosen
    households: those persons in stored order with their stored row labels, the
    group rows they reference in stored order, every column, and the
    households' calibrated weights.

    Opening the file refuses every file the whole load refuses before any
    selection is made: the denied-pool checks, the frame's id, membership,
    weight and column-name rules over every row (the ids, memberships and
    weights are read whole and validated as one frame), and the value checks
    of every column read whole. Those columns (strings, objects and codec-named
    columns) can only be decoded whole, so each is decoded once and kept: a
    string column in pandas' pyarrow-backed form, about 20 bytes a value, and
    each selection converts only its own rows to the whole load's Python-backed
    strings. Number and Boolean columns are read from the file for each
    selection, in row ranges from its first to its last selected row (at most
    64 MiB of an array at a time), keeping only the selected rows; with persons
    stored next to their household's other persons, that is about the
    selection's own rows.

    A file with a table the fixed-format reader cannot read in parts is loaded
    whole, as before, and each selection is ``Frame.select`` on it.

    Leaving a ``with`` block without an exception refuses a file that changed
    since it was opened (:meth:`require_unchanged`), then closes it.

    With ``expected_sha256``, a file whose bytes are not those when it is
    opened is refused before any table is read for a selection
    (:func:`refuse_unexpected_h5_digest`; the denied-pool check before it
    reads the stored household weights), whether it is read in parts or
    whole.
    """

    def __init__(self, path: str | Path, *, expected_sha256: str | None = None) -> None:
        self._consumer = (
            "legacy calibrated US H5 household reader (LegacyCalibratedUSH5Households)"
        )
        self._path = Path(path)
        self._expected_sha256 = expected_sha256
        self._stored: _LegacyCalibratedTables | None = None
        self._whole_frame: Frame | None = None
        try:
            self._open_in_parts()
        except FixedFrameLayoutError:
            self._open_whole()

    def _open_in_parts(self) -> None:
        stored = _LegacyCalibratedTables(
            self._path,
            consumer=self._consumer,
            expected_sha256=self._expected_sha256,
        )
        try:
            structure = {}
            for entity in US_SCHEMA.entities:
                structural = [*_structural_columns(entity)]
                if entity == "household":
                    structural.append(_HOUSEHOLD_WEIGHT_COLUMN)
                stored_columns = set(stored.readers[entity].columns)
                # A missing id or membership column is refused below by the
                # frame's own rules, with the whole load's message.
                structure[entity] = stored.read_table(
                    entity,
                    [column for column in structural if column in stored_columns],
                )
            weights = (
                structure["household"]
                .pop(_HOUSEHOLD_WEIGHT_COLUMN)
                .to_numpy(dtype=np.float64)
            )
            whole_structure = Frame.adopt(
                structure,
                US_SCHEMA,
                {"household": Weights(weights, WeightKind.CALIBRATED)},
            )
            refuse_denied_frame(whole_structure, consumer=self._consumer)
            self._set_structure(whole_structure)
            del structure, whole_structure
            self._whole_columns: dict[str, dict[object, tuple[str, object]]] = {}
            for entity in US_SCHEMA.entities:
                kept: dict[object, tuple[str, object]] = {}
                for column, values in stored.checked_whole_columns(
                    entity, set(stored.stored_columns(entity))
                ):
                    kept[column] = _compact_whole_column(values)
                self._whole_columns[entity] = kept
        except BaseException:
            stored.close()
            raise
        self._stored = stored
        self._sha256 = stored.sha256

    def _open_whole(self) -> None:
        self._sha256 = refuse_denied_pool_h5(self._path, consumer=self._consumer)
        refuse_unexpected_h5_digest(
            self._path, self._sha256, self._expected_sha256, consumer=self._consumer
        )
        self._whole_frame = load_legacy_calibrated_us_h5(
            self._path, expected_sha256=self._expected_sha256
        )
        self._set_structure(self._whole_frame)

    def _set_structure(self, frame: Frame) -> None:
        """Ids, memberships and weights of every row, from a frame holding them.

        Each array is copied, so the frame's tables (and columns no selection
        needs, such as ``person_id``) are not kept alive.
        """

        self.household_weights: np.ndarray = np.array(
            frame.weights_for("household").values, dtype=np.float64
        )
        self.household_ids: np.ndarray = frame.table("household")[
            "household_id"
        ].to_numpy(copy=True)
        self.n_households: int = len(self.household_ids)
        person = frame.table(US_SCHEMA.person_entity)
        self._memberships = {
            group: person[US_SCHEMA.membership_column(group)].to_numpy(copy=True)
            for group in US_SCHEMA.group_entities
        }
        self.person_household_ids: np.ndarray = self._memberships["household"]
        self._group_ids = {
            group: frame.table(group)[US_SCHEMA.id_column(group)].to_numpy(copy=True)
            for group in US_SCHEMA.group_entities
        }
        self._person_household_positions = np.searchsorted(
            self.household_ids, self.person_household_ids
        )

    def columns(self, entity: str) -> list[object]:
        """The columns a selection's ``entity`` table holds, in stored order,
        with the four Social Security amounts under their build names."""

        if self._whole_frame is not None:
            return list(self._whole_frame.table(entity).columns)
        columns = self._stored.stored_columns(entity)
        if entity == US_SCHEMA.person_entity:
            return build_columns(columns)
        return columns

    def __enter__(self) -> LegacyCalibratedUSH5Households:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if exc_type is None:
                self.require_unchanged()
        finally:
            self.close()

    def require_unchanged(self) -> None:
        """Refuse a file whose bytes changed since it was opened."""

        assert_h5_unchanged(self._path, self._sha256, consumer=self._consumer)

    def close(self) -> None:
        if self._stored is not None:
            self._stored.close()

    def select(self, household_positions) -> Frame:
        """The frame of the households at ``household_positions``.

        ``household_positions`` is a strictly increasing integer array of
        household row numbers.
        """

        positions = checked_row_positions(
            household_positions, self.n_households, what="household positions"
        )
        chosen = np.zeros(self.n_households, dtype=bool)
        chosen[positions] = True
        person_chosen = chosen[self._person_household_positions]
        if self._whole_frame is not None:
            return self._whole_frame.select(person_chosen)
        rows = {US_SCHEMA.person_entity: np.flatnonzero(person_chosen)}
        for group in US_SCHEMA.group_entities:
            referenced = np.unique(
                self._memberships[group][rows[US_SCHEMA.person_entity]]
            )
            rows[group] = np.searchsorted(self._group_ids[group], referenced)
        # The person table holds the four Social Security amounts under their
        # build names, as in the whole load.
        tables = build_tables(
            {
                entity: self._selected_table(entity, rows[entity])
                for entity in US_SCHEMA.entities
            }
        )
        frame = Frame.adopt(
            tables,
            US_SCHEMA,
            {
                "household": Weights(
                    self.household_weights[rows["household"]], WeightKind.CALIBRATED
                )
            },
        )
        return canonicalize_frame_string_dtypes(
            frame,
            boundary=_LEGACY_CALIBRATED_LOAD_BOUNDARY,
            in_place=True,
        )

    def _selected_table(self, entity: str, rows: np.ndarray) -> pd.DataFrame:
        reader = self._stored.readers[entity]
        columns = self._stored.stored_columns(entity)
        whole = self._whole_columns[entity]
        by_rows = reader.read_rows_at(
            [column for column in columns if column not in whole], rows
        )
        if entity == US_SCHEMA.person_entity:
            # Frame.select keeps the person rows' labels ...
            index = reader.index_at(rows)
        else:
            # ... and renumbers the group rows from zero.
            index = pd.RangeIndex(len(rows))
        # Built with a copy, so pandas groups the columns into one array per
        # NumPy dtype, as in a whole-loaded table. pandas stacks the columns
        # of one dtype into one array only where they are next to each
        # other, and joins those arrays in a second copy, so the table is
        # built with each dtype's columns together and then put in stored
        # order: two copies of the columns read by row are held at once, not
        # three (tracker task 3.1 · 7).
        data = {
            column: (
                _whole_column_rows(whole[column], rows, index)
                if column in whole
                else by_rows.pop(column)
            )
            for column in columns
        }
        del by_rows
        dtype_names = {column: str(values.dtype) for column, values in data.items()}
        dtype_order = {
            name: place
            for place, name in enumerate(dict.fromkeys(dtype_names.values()))
        }
        grouped = sorted(columns, key=lambda column: dtype_order[dtype_names[column]])
        table = pd.DataFrame(data, index=index, columns=grouped)
        del data
        if grouped != list(columns):
            table = table.reindex(columns=columns)
        table.columns.name = reader.columns_name
        return table


def _compact_whole_column(values: pd.Series) -> tuple[str, object]:
    """A column read whole, kept for selections.

    Strings are kept in pyarrow-backed form; any other pandas extension array
    (a period, interval or time-zone column pandas inferred from objects) as
    itself; anything else as its NumPy values.
    """

    if isinstance(values.dtype, pd.StringDtype):
        return "strings", values.array.astype(
            pd.StringDtype("pyarrow", na_value=np.nan)
        )
    if isinstance(values.dtype, np.dtype):
        return "numpy", values.to_numpy(copy=False)
    return "extension", values.array


def _whole_column_rows(
    kept: tuple[str, object], rows: np.ndarray, index: pd.Index
) -> pd.Series:
    """The rows of a kept whole column, as the whole load holds them.

    The dtype is explicit: pandas would read an object column whose selected
    rows are all missing as strings.
    """

    kind, data = kept
    if kind == "strings":
        values = pd.array(data.take(rows), dtype=CANONICAL_STRING_DTYPE)
    elif kind == "extension":
        values = data.take(rows)
    else:
        values = data[rows]
    return pd.Series(values, index=index, dtype=values.dtype, copy=False)


def load_simulation_ready_us_multispine_pool_manifest(
    path: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> dict[str, object]:
    """Validate and return one ready manifest bound to its H5 and diagnostics.

    The manifest is the readiness authority. A caller cannot treat an H5 as
    ready merely because it exists: the manifest, nested artifact receipts,
    H5 metadata, diagnostics, and file digests must all bind the same
    publication run. When ``expected_manifest_sha256`` is supplied, this
    function hashes and parses one byte buffer so a replacement cannot inherit
    the authenticated manifest identity.
    """

    manifest, _ = _load_authenticated_us_multispine_pool_manifest(
        path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    return manifest


def _stacked_primary_execution_config(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
) -> tuple[Mapping[str, object], object]:
    """Return the signed primary execution config and nested worker binding."""

    stage_receipts = _mapping(
        manifest.get("stage_receipts"),
        label=f"US stacked pool manifest {manifest_path}.stage_receipts",
    )
    impute = _mapping(
        stage_receipts.get("impute"),
        label=f"US stacked pool manifest {manifest_path}.stage_receipts.impute",
    )
    dag = _mapping(
        impute.get("stacked_late_producer_dag"),
        label=f"US stacked pool manifest {manifest_path} late-producer DAG",
    )
    execution = dag.get("execution")
    if not isinstance(execution, list):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has no execution rows."
        )
    primary_rows = [
        row
        for row in execution
        if isinstance(row, Mapping) and row.get("producer") == "primary_puf_qrf"
    ]
    if len(primary_rows) != 1:
        raise ValueError(
            f"US stacked pool manifest {manifest_path} must carry exactly one "
            "primary-QRF execution row."
        )
    available = _mapping(
        primary_rows[0].get("available_input_receipts"),
        label=f"US stacked pool manifest {manifest_path} primary resources",
    )
    receipt = _mapping(
        available.get("tax_unit.@primary_puf_execution_config"),
        label=f"US stacked pool manifest {manifest_path} primary config receipt",
    )
    config = _mapping(
        receipt.get("binding"),
        label=f"US stacked pool manifest {manifest_path} primary execution config",
    )
    qrf = _mapping(
        config.get("qrf"),
        label=f"US stacked pool manifest {manifest_path} primary QRF config",
    )
    return config, qrf.get("worker_execution")


def _current_worker_execution_authentication(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
) -> dict[str, object]:
    """Derive current authentication evidence from the signed nested worker."""

    from microcosm.build.us_runtime.stacked_spine import (
        PRIMARY_PUF_EXECUTION_CONFIG_SCHEMA_VERSION,
    )

    config, worker = _stacked_primary_execution_config(
        manifest, manifest_path=manifest_path
    )
    if config.get("schema_version") != PRIMARY_PUF_EXECUTION_CONFIG_SCHEMA_VERSION:
        raise ValueError(
            f"US stacked pool manifest {manifest_path} primary execution-config "
            "version changed."
        )
    return worker_identity_runtime.current_worker_execution_authentication_receipt(
        worker,
        manifest_schema_version=US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION,
        execution_config_schema_version=PRIMARY_PUF_EXECUTION_CONFIG_SCHEMA_VERSION,
        boundary=f"US stacked pool manifest {manifest_path} primary-QRF worker",
    )


def _load_authenticated_us_multispine_pool_manifest(
    path: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
    accept_gate_failed: bool = False,
    scoring_only: bool = False,
    worker_identity_attestation: str | Path | None = None,
) -> tuple[dict[str, object], AuthenticatedPoolH5]:
    """Return a validated manifest and its authenticated pool-H5 identity.

    By default this is the production readiness boundary. The scoring-only
    caller may also authenticate a current stacked publication whose terminal
    gates failed. That exception changes no digest, schema, run-ID, H5,
    diagnostics, or gate-alias validation and never labels the artifact ready.
    """

    manifest_path = Path(path)
    manifest, manifest_sha256, _ = _read_json_object_with_identity(
        manifest_path,
        label="pool manifest",
        expected_sha256=expected_manifest_sha256,
    )
    if not scoring_only:
        manifest_run_id = manifest.get("publication_run_id")
        pool_h5_block = manifest.get("pool_h5")
        manifest_pool_h5_sha256 = (
            pool_h5_block.get("sha256") if isinstance(pool_h5_block, Mapping) else None
        )
        for denied_run_id, denied_publication in DENIED_POOL_PUBLICATIONS.items():
            # Three independent identities, so a re-serialized manifest, a
            # renamed publication, or a repackaged H5 is still refused.
            match = None
            if manifest_run_id == denied_run_id:
                match = "publication_run_id"
            elif manifest_sha256 == denied_publication.manifest_sha256:
                match = "manifest SHA-256"
            elif manifest_pool_h5_sha256 == denied_publication.pool_h5_sha256:
                match = "pool H5 SHA-256"
            if match is not None:
                raise ValueError(
                    f"US multispine pool publication {denied_run_id!r} matched "
                    f"the sealed deny-list by {match} and is refused for "
                    "readiness and release; manifest presented "
                    f"publication_run_id={manifest_run_id!r}, release_id="
                    f"{denied_publication.release_id!r}. Reason: "
                    f"{denied_publication.reason}. Reference: "
                    f"{denied_publication.reference}."
                )
    if manifest.get("artifact_kind") != US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND:
        raise ValueError(
            f"US multispine pool manifest {manifest_path} has an unsupported "
            "artifact binding."
        )
    is_ready = (
        manifest.get("simulation_ready") is True
        and manifest.get("status") == "simulation_ready"
    )
    is_terminal_gate_failure = (
        manifest.get("simulation_ready") is False
        and manifest.get("status") == "gate_failed"
    )
    if not is_ready and not (accept_gate_failed and is_terminal_gate_failure):
        raise ValueError(
            f"US multispine pool manifest {manifest_path} is not simulation-ready."
        )
    legacy_worker_authentication = None
    if (
        manifest.get("schema_version")
        == _LEGACY_PORTABLE_WORKER_MANIFEST_SCHEMA_VERSION
    ):
        envelope = _validated_pool_manifest_envelope(
            manifest,
            manifest_path=manifest_path,
        )
        if not scoring_only or not is_terminal_gate_failure:
            raise ValueError(
                f"US multispine pool manifest {manifest_path} has an "
                "unsupported artifact binding."
            )
        if "worker_execution_authentication" in manifest:
            raise ValueError(
                f"US legacy pool manifest {manifest_path} carries an "
                "unauthenticated worker receipt."
            )
        if worker_identity_attestation is None:
            raise ValueError(
                f"US multispine pool manifest {manifest_path} requires an "
                "explicit compatibility attestation for legacy worker relocation."
            )
        config, recorded_worker = _stacked_primary_execution_config(
            manifest, manifest_path=manifest_path
        )
        if config.get("schema_version") != 4:
            raise ValueError(
                f"US multispine pool manifest {manifest_path} legacy primary "
                "execution-config version changed."
            )
        declared_pool = _mapping(
            manifest.get("pool_h5"),
            label=f"US multispine pool manifest {manifest_path}.pool_h5",
        )
        legacy_worker_authentication = (
            worker_identity_runtime.authenticate_legacy_worker_identity_attestation(
                worker_identity_attestation,
                sealed_manifest_sha256=manifest_sha256,
                sealed_pool_h5_sha256=declared_pool.get("sha256"),
                recorded_worker_execution=recorded_worker,
                boundary=(
                    f"US multispine pool manifest {manifest_path} compatibility "
                    "attestation"
                ),
            )
        )
    else:
        if worker_identity_attestation is not None:
            raise ValueError(
                f"US multispine pool manifest {manifest_path} does not permit a "
                "worker identity compatibility attestation."
            )
        envelope = _validated_pool_manifest_envelope(
            manifest,
            manifest_path=manifest_path,
        )
    _validated_stacked_sampling_manifest_binding(
        manifest,
        manifest_path=manifest_path,
    )
    expected_schema_version = (
        (
            _LEGACY_PORTABLE_WORKER_MANIFEST_SCHEMA_VERSION
            if legacy_worker_authentication is not None
            else US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION
        )
        if envelope == "stacked"
        else _LEGACY_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION
    )
    if is_terminal_gate_failure and envelope != "stacked":
        raise ValueError(
            f"US multispine pool manifest {manifest_path} may expose a failed "
            "terminal-gate publication for scoring only under the current "
            "stacked envelope."
        )
    _validate_stacked_late_dag_manifest_binding(
        manifest,
        manifest_path=manifest_path,
        legacy_worker_authentication=legacy_worker_authentication,
    )
    if legacy_worker_authentication is not None:
        worker_execution_authentication = legacy_worker_authentication.receipt()
    elif envelope == "stacked":
        worker_execution_authentication = _current_worker_execution_authentication(
            manifest,
            manifest_path=manifest_path,
        )
        if manifest.get("worker_execution_authentication") != (
            worker_execution_authentication
        ):
            raise ValueError(
                f"US stacked pool manifest {manifest_path} worker execution "
                "authentication receipt changed."
            )
    else:
        worker_execution_authentication = None
    checkpoint_provenance = _mapping(
        manifest.get("stage_checkpoints"),
        label=f"US multispine pool manifest {manifest_path}.stage_checkpoints",
    )
    checkpoint_agreement = _mapping(
        checkpoint_provenance.get("agreement"),
        label=(
            f"US multispine pool manifest {manifest_path}.stage_checkpoints.agreement"
        ),
    )
    if (
        checkpoint_agreement.get("source") != "always_fresh"
        or checkpoint_agreement.get("cached") is not False
        or checkpoint_agreement.get("terminal_verdict_persisted") is not False
    ):
        raise ValueError(
            f"US multispine pool manifest {manifest_path} does not bind the "
            "terminal agreement verdict as always-fresh."
        )
    publication_run_id = _publication_run_id(
        manifest.get("publication_run_id"),
        label=f"US multispine pool manifest {manifest_path}",
    )

    pool_receipt = _mapping(
        manifest.get("pool_h5"),
        label=f"US multispine pool manifest {manifest_path}.pool_h5",
    )
    if pool_receipt.get("artifact_kind") != US_MULTISPINE_POOL_H5_ARTIFACT_KIND:
        raise ValueError(
            f"US multispine pool manifest {manifest_path} names the wrong H5 "
            "artifact kind."
        )
    _require_matching_run_id(
        pool_receipt,
        publication_run_id,
        label=f"US multispine pool manifest {manifest_path}.pool_h5",
    )
    pool_path = _artifact_path(
        pool_receipt,
        label=f"US multispine pool manifest {manifest_path}.pool_h5",
    )
    pool_sha256, pool_size_bytes = _require_matching_sha256(
        pool_path,
        pool_receipt,
        label=f"US multispine pool manifest {manifest_path}.pool_h5",
        require_size=True,
    )
    h5_metadata = read_nullable_us_h5_metadata(pool_path)
    if h5_metadata.get("artifact_kind") != US_MULTISPINE_POOL_H5_ARTIFACT_KIND:
        raise ValueError(
            f"US multispine pool H5 {pool_path} has the wrong artifact kind."
        )
    if h5_metadata.get("publication_run_id") != publication_run_id:
        raise ValueError(
            f"US multispine pool H5 {pool_path} publication run ID does not "
            "match its manifest."
        )
    if envelope == "stacked":
        receipt_materializer = pool_receipt.get("materializer_version")
        h5_materializer = h5_metadata.get("materializer_version")
        if (
            type(receipt_materializer) is not int
            or receipt_materializer != US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION
            or type(h5_materializer) is not int
            or h5_materializer != US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION
        ):
            raise ValueError(
                f"US stacked pool publication {manifest_path} does not bind "
                "the current H5 materializer version in both its manifest "
                f"receipt and H5 metadata: receipt={receipt_materializer!r}, "
                f"h5={h5_materializer!r}, expected="
                f"{US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION}."
            )
    elif (
        "materializer_version" in pool_receipt or "materializer_version" in h5_metadata
    ):
        raise ValueError(
            f"US multispine pool manifest {manifest_path} legacy envelope "
            "carries a stacked-only H5 materializer version."
        )

    diagnostics_receipt = _mapping(
        manifest.get("agreement_diagnostics"),
        label=(f"US multispine pool manifest {manifest_path}.agreement_diagnostics"),
    )
    _require_matching_run_id(
        diagnostics_receipt,
        publication_run_id,
        label=(f"US multispine pool manifest {manifest_path}.agreement_diagnostics"),
    )
    diagnostics_path = _artifact_path(
        diagnostics_receipt,
        label=(f"US multispine pool manifest {manifest_path}.agreement_diagnostics"),
    )
    _require_matching_sha256(
        diagnostics_path,
        diagnostics_receipt,
        label=(f"US multispine pool manifest {manifest_path}.agreement_diagnostics"),
    )
    diagnostics = _read_json_object(
        diagnostics_path,
        label="pool agreement diagnostics",
    )
    diagnostics_stacked_fields = set(diagnostics) & {
        "pipeline",
        "semantic_kind",
        "release_id",
        "terminal_gates",
    }
    if envelope == "stacked":
        if (
            diagnostics.get("pipeline") != _STACKED_PIPELINE
            or diagnostics.get("semantic_kind") != "stacked_terminal_gates"
        ):
            raise ValueError(
                f"US multispine pool diagnostics {diagnostics_path} have an "
                "ambiguous stacked envelope."
            )
    elif diagnostics_stacked_fields:
        raise ValueError(
            f"US multispine pool diagnostics {diagnostics_path} legacy "
            "envelope carries stacked-only field(s) "
            f"{sorted(diagnostics_stacked_fields)}."
        )
    if (
        diagnostics.get("artifact_kind")
        != US_MULTISPINE_AGREEMENT_DIAGNOSTICS_ARTIFACT_KIND
        or diagnostics.get("schema_version") != expected_schema_version
        or diagnostics.get("simulation_ready") != manifest.get("simulation_ready")
        or diagnostics.get("publication_run_id") != publication_run_id
    ):
        raise ValueError(
            f"US multispine pool diagnostics {diagnostics_path} do not match "
            "the authenticated manifest publication."
        )
    if envelope == "stacked":
        diagnostics_worker_authentication = diagnostics.get(
            "worker_execution_authentication"
        )
        if legacy_worker_authentication is not None:
            if diagnostics_worker_authentication is not None:
                raise ValueError(
                    f"US legacy pool diagnostics {diagnostics_path} carry an "
                    "unauthenticated worker receipt."
                )
        elif diagnostics_worker_authentication != worker_execution_authentication:
            raise ValueError(
                f"US stacked pool diagnostics {diagnostics_path} worker "
                "authentication differs from its manifest."
            )
    manifest_agreement_gate = _mapping(
        manifest.get("agreement_gate"),
        label=f"US multispine pool manifest {manifest_path}.agreement_gate",
    )
    diagnostics_agreement_gate = _mapping(
        diagnostics.get("agreement_gate"),
        label=f"US multispine pool diagnostics {diagnostics_path}.agreement_gate",
    )
    _require_matching_terminal_gate_aliases(
        manifest,
        diagnostics,
        manifest_path=manifest_path,
        diagnostics_path=diagnostics_path,
        manifest_agreement_gate=manifest_agreement_gate,
        diagnostics_agreement_gate=diagnostics_agreement_gate,
        require_canonical_gate_set=legacy_worker_authentication is None,
    )
    if diagnostics_agreement_gate != manifest_agreement_gate:
        raise ValueError(
            f"US multispine pool diagnostics {diagnostics_path} agreement-gate "
            "verdict does not match the authenticated manifest."
        )
    content_identity = pool_h5_content_identity(pool_path)
    if not scoring_only and content_identity is not None:
        _refuse_denied_content_identity(
            content_identity,
            consumer="authenticated US multispine pool manifest",
            how="authenticated H5",
        )
    returned_manifest = manifest
    if legacy_worker_authentication is not None:
        returned_manifest = deepcopy(manifest)
        returned_manifest["worker_execution_authentication"] = (
            worker_execution_authentication
        )
    return returned_manifest, AuthenticatedPoolH5(
        path=pool_path.resolve(),
        sha256=pool_sha256,
        size_bytes=pool_size_bytes,
        publication_run_id=publication_run_id,
        manifest_sha256=manifest_sha256,
        manifest_payload_sha256=_canonical_json_sha256(returned_manifest),
        content_identity_sha256=content_identity,
        worker_execution_authentication=worker_execution_authentication,
        _legacy_worker_authentication=legacy_worker_authentication,
    )


def _validate_stacked_late_dag_manifest_binding(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
    legacy_worker_authentication: (
        worker_identity_runtime.LegacyWorkerIdentityAuthentication | None
    ) = None,
) -> None:
    """Make stacked consumers authenticate geography and late-DAG proofs."""

    if manifest.get("pipeline") != "us-stacked-pool":
        return
    # A current pool binds the order its geography rule selects. An attested
    # schema-9 pool binds the literal order it sealed, which predates both
    # the immigration composition gate and the block_v1 rule.
    expected_operator_order = (
        us_stacked_pool_operator_order(manifest)
        if legacy_worker_authentication is None
        else _SCHEMA9_STACKED_POOL_OPERATOR_ORDER
    )
    if manifest.get("operator_order") != list(expected_operator_order):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} does not bind the "
            "canonical late-DAG operator order."
        )
    _validate_stacked_geography_assignment_manifest_binding(
        manifest,
        manifest_path=manifest_path,
    )
    stage_receipts = manifest.get("stage_receipts")
    impute = (
        stage_receipts.get("impute") if isinstance(stage_receipts, Mapping) else None
    )
    dag = (
        impute.get("stacked_late_producer_dag") if isinstance(impute, Mapping) else None
    )
    if not isinstance(dag, Mapping):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has no late-producer "
            "DAG receipt."
        )
    from microcosm.build.us_runtime.stacked_spine import (
        validate_stacked_late_producer_receipt,
    )

    validate_stacked_late_producer_receipt(
        dag,
        boundary=f"US stacked pool manifest {manifest_path}",
        legacy_worker_authentication=legacy_worker_authentication,
    )
    _stacked_late_transition_binding(
        manifest,
        manifest_path=manifest_path,
        legacy_worker_authentication=legacy_worker_authentication,
    )
    transfer_alias = impute.get("stacked_post_puf_transfer")
    source_chain = impute.get("source_operator_chain")
    source_alias = (
        source_chain.get("late_dag_completion")
        if isinstance(source_chain, Mapping)
        else None
    )
    if transfer_alias != dag.get("post_puf_transfer"):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} post-PUF transfer alias "
            "differs from its late-DAG proof."
        )
    if source_alias != dag.get("source_completion"):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} source-completion alias "
            "differs from its late-DAG proof."
        )


def _stacked_geography_algorithm_id(manifest: Mapping[str, object]) -> object:
    """The manifest's geography algorithm id, or ``None`` when absent."""

    assignment = manifest.get("geography_assignment")
    contract = assignment.get("contract") if isinstance(assignment, Mapping) else None
    algorithm = contract.get("algorithm") if isinstance(contract, Mapping) else None
    return algorithm.get("id") if isinstance(algorithm, Mapping) else None


def us_stacked_pool_operator_order(
    manifest: Mapping[str, object],
) -> tuple[str, ...]:
    """The operator order a stacked manifest must bind, chosen by its rule.

    A ``block_v1`` geography algorithm selects the block-location order;
    every other manifest (including one without a geography receipt, which
    the geography validator then refuses) expects the legacy order.
    """

    if _stacked_geography_algorithm_id(manifest) == (
        US_STACKED_BLOCK_LOCATION_ALGORITHM_ID
    ):
        return US_STACKED_POOL_BLOCK_LOCATION_OPERATOR_ORDER
    return US_STACKED_POOL_OPERATOR_ORDER


def _validate_stacked_geography_assignment_manifest_binding(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
) -> None:
    """Authenticate the post-assembly household-CD authority and receipt."""

    if _stacked_geography_algorithm_id(manifest) == (
        US_STACKED_BLOCK_LOCATION_ALGORITHM_ID
    ):
        _validate_stacked_block_location_manifest_binding(
            manifest,
            manifest_path=manifest_path,
        )
        return
    assignment = manifest.get("geography_assignment")
    if not isinstance(assignment, Mapping):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has no geography "
            "assignment receipt."
        )
    stage_receipts = manifest.get("stage_receipts")
    stage_assignment = (
        stage_receipts.get("geography_assignment")
        if isinstance(stage_receipts, Mapping)
        else None
    )
    if stage_assignment != assignment:
        raise ValueError(
            f"US stacked pool manifest {manifest_path} geography assignment "
            "differs from its assembled-stage receipt."
        )
    if (
        assignment.get("artifact_kind")
        != ("populace_us_stacked_household_geography_assignment")
        or assignment.get("schema_version") != 1
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has an unsupported "
            "geography assignment receipt."
        )
    contract = assignment.get("contract")
    if not isinstance(contract, Mapping):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} geography assignment "
            "has no contract."
        )
    expected_declaration = {
        "anchor": "puma",
        "order": "before_gap_fill",
        "kernels": {
            "assign": "kernel:assign_us_puma_ladder",
            "validate": "kernel:us_puma_ladder_gate",
        },
        "draw": {
            "asec": {
                "universe": "puma_within_state",
                "weight": "puma_population_2020",
            },
            "congressional_district": {
                "universe": "congressional_district_within_puma",
                "weight": "block_population_overlap",
            },
            "county": {
                "universe": "county_within_puma",
                "weight": "block_population_overlap",
            },
        },
        "derive": ["puma", "congressional_district_geoid", "county_fips"],
        "assertions": [
            "observed_acs_puma_preserved",
            "geography_state_prefix_consistent",
        ],
        "ladder_source": "source:us_puma_ladder_2020",
        "congressional_district_vintage_crosswalk": {
            "source_ref": (
                "source:us_congressional_district_vintage_crosswalk_117_to_119"
            ),
            "source_vintage": "vintage:cd_117",
            "target_vintage": "vintage:cd_119",
        },
        "seed": "stream:geography_legacy",
        "default_seed": 0,
        "assign_tract": False,
        "layer_vintages": {
            "congressional_district": "vintage:cd_119",
            "county": "vintage:census_2020",
            "puma": "vintage:puma_2020",
            "tract": "vintage:census_2020",
        },
        "validation": ["puma_ladder_gate", "vintage_refusal"],
    }
    if contract.get("declaration") != expected_declaration:
        raise ValueError(
            f"US stacked pool manifest {manifest_path} geography declaration changed."
        )
    algorithm = contract.get("algorithm")
    expected_algorithm = {
        "id": "assign_us_puma_ladder.population_weighted_overlap.v1",
        "kernel": "assign_us_puma_ladder",
        "operator": "assign_us_puma_ladder",
        "order": "before_gap_fill",
        "assign_tract": False,
    }
    if algorithm != expected_algorithm:
        raise ValueError(
            f"US stacked pool manifest {manifest_path} geography assignment "
            "algorithm changed."
        )
    seed = contract.get("seed")
    expected_seed = {
        "site": "legacy_puma_ladder",
        "stream": "geography_legacy",
        "value_source": "run_request.build_model_seed",
        "value": manifest.get("random_seed"),
    }
    if seed != expected_seed or manifest.get("random_seed") != 0:
        raise ValueError(
            f"US stacked pool manifest {manifest_path} geography assignment "
            "seed changed."
        )
    authorities = contract.get("authorities")
    expected_roles = {
        "puma_ladder",
        "congressional_district_vintage_crosswalk",
    }
    if not isinstance(authorities, Mapping) or set(authorities) != expected_roles:
        raise ValueError(
            f"US stacked pool manifest {manifest_path} geography authorities changed."
        )
    provenance_pins = manifest.get("provenance_pins")
    if not isinstance(provenance_pins, Mapping):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has no provenance pins."
        )
    for role in sorted(expected_roles):
        authority = authorities.get(role)
        pin = provenance_pins.get(role)
        if (
            not isinstance(authority, Mapping)
            or authority.get("input_role") != role
            or not isinstance(pin, Mapping)
            or authority.get("sha256") != pin.get("actual_sha256")
            or pin.get("expected_sha256") != pin.get("actual_sha256")
        ):
            raise ValueError(
                f"US stacked pool manifest {manifest_path} geography authority "
                f"{role!r} differs from its authenticated input pin."
            )
    puma = authorities["puma_ladder"]
    if not isinstance(puma, Mapping) or puma.get("source_ref") != (
        "source:us_puma_ladder_2020"
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} PUMA-ladder source "
            "authority changed."
        )
    crosswalk = authorities["congressional_district_vintage_crosswalk"]
    if (
        not isinstance(crosswalk, Mapping)
        or crosswalk.get("source_ref")
        != "source:us_congressional_district_vintage_crosswalk_117_to_119"
        or crosswalk.get("source_vintage_ref") != "vintage:cd_117"
        or crosswalk.get("source_vintage") != "117th_congress"
        or crosswalk.get("target_vintage_ref") != "vintage:cd_119"
        or crosswalk.get("target_vintage") != "119th_congress"
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} congressional-district "
            "vintage authority changed."
        )
    output = assignment.get("output")
    if not isinstance(output, Mapping):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} geography output is missing."
        )
    rows = output.get("household_rows")
    positive_rows = output.get("positive_congressional_district_rows")
    unique_values = output.get("unique_congressional_district_values")
    if (
        isinstance(rows, bool)
        or not isinstance(rows, int)
        or rows < 1
        or positive_rows != rows
        or isinstance(unique_values, bool)
        or not isinstance(unique_values, int)
        or unique_values < 1
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} does not prove positive "
            "household congressional-district support."
        )
    order = assignment.get("pre_assignment_household_order")
    if (
        not isinstance(order, Mapping)
        or order.get("column") != "household_id"
        or order.get("codec") != "int64_little_endian.v1"
        or order.get("row_count") != rows
        or not isinstance(order.get("sha256"), str)
        or _LOWERCASE_SHA256.fullmatch(str(order["sha256"])) is None
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has an invalid seeded "
            "household-order receipt."
        )
    assigned_geography = assignment.get("assigned_household_geography")
    if (
        not isinstance(assigned_geography, Mapping)
        or assigned_geography.get("columns")
        != [
            "household_id",
            "puma",
            "congressional_district_geoid",
            "county_fips",
        ]
        or assigned_geography.get("codec") != "column_major_int64_little_endian.v1"
        or assigned_geography.get("row_count") != rows
        or not isinstance(assigned_geography.get("sha256"), str)
        or _LOWERCASE_SHA256.fullmatch(str(assigned_geography["sha256"])) is None
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has an invalid ordered "
            "household-geography output receipt."
        )
    summary = assignment.get("summary")
    if (
        not isinstance(summary, Mapping)
        or summary.get("applied") is not True
        or summary.get("household_rows") != rows
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has an invalid geography "
            "assignment summary."
        )
    gate = assignment.get("gate")
    gates = gate.get("gates") if isinstance(gate, Mapping) else None
    puma_gate = gates.get("us_puma_ladder") if isinstance(gates, Mapping) else None
    if (
        not isinstance(gate, Mapping)
        or not isinstance(puma_gate, Mapping)
        or not _admits_location_verdicts(
            manifest, gate.get("passed"), (puma_gate.get("passed"),)
        )
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} does not carry a passed "
            "PUMA-ladder gate."
        )
    universe = assignment.get("target_universe")
    if (
        not isinstance(universe, Mapping)
        or isinstance(universe.get("district_count"), bool)
        or not isinstance(universe.get("district_count"), int)
        or universe["district_count"] < 1
        or not isinstance(universe.get("geoids_sha256"), str)
        or _LOWERCASE_SHA256.fullmatch(str(universe["geoids_sha256"])) is None
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has an invalid "
            "congressional-district target-universe receipt."
        )


def expected_us_stacked_block_location_contract(
    *,
    seed: int,
    clones: int,
    block_ladder_sha256: str,
    crosswalk_sha256: str,
    cps_asec_sha256: Mapping[int, str],
) -> dict[str, object]:
    """The closed ``block_v1`` household-location contract a stacked pool binds.

    This is the consumer's independent statement of the contract the stacked
    pool tool writes (``_stacked_block_location_contract``); a differential
    test pins the two together.  Only the seed, the clone count and the
    authenticated input digests vary between runs.
    """

    authorities: dict[str, object] = {
        _STACKED_BLOCK_LADDER_ROLE: {
            "input_role": _STACKED_BLOCK_LADDER_ROLE,
            "source_ref": _STACKED_BLOCK_LADDER_SOURCE_REF,
            "sha256": block_ladder_sha256,
        },
        _STACKED_CD_CROSSWALK_ROLE: {
            "input_role": _STACKED_CD_CROSSWALK_ROLE,
            "source_ref": (
                "source:us_congressional_district_vintage_crosswalk_117_to_119"
            ),
            "sha256": crosswalk_sha256,
            "source_vintage_ref": "vintage:cd_117",
            "source_vintage": "117th_congress",
            "target_vintage_ref": "vintage:cd_119",
            "target_vintage": CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
        },
    }
    for income_year, sha256 in sorted(cps_asec_sha256.items()):
        role = f"{_STACKED_CPS_ASEC_ROLE_PREFIX}{int(income_year)}"
        authorities[role] = {
            "input_role": role,
            "source_ref": f"source:census_cps_{int(income_year)}",
            "income_year": int(income_year),
            "sha256": sha256,
        }
    return {
        "declaration": {
            "anchor": "block",
            "order": "before_gap_fill",
            "location_rule": _STACKED_BLOCK_LOCATION_RULE,
            "kernels": {
                "assign": "kernel:assign_us_block_location",
                "validate": "kernel:us_block_location_gate",
            },
            "draw": {
                "unit": "household",
                "universe": "census_block_2020",
                "weight": "block_population_2020",
                "candidate_sets": {
                    "acs": "blocks_within_observed_puma",
                    "asec": "cps_asec_source_geography",
                },
                "uniforms": "stable_identity_uniforms",
            },
            "derive": list(_STACKED_BLOCK_LOCATION_COHERENT_COLUMNS),
            "assertions": [
                "observed_acs_puma_preserved",
                "block_state_matches_state_fips",
                "geography_derived_from_block",
            ],
            "ladder_source": _STACKED_BLOCK_LADDER_SOURCE_REF,
            "congressional_district_vintage_crosswalk": {
                "source_ref": (
                    "source:us_congressional_district_vintage_crosswalk_117_to_119"
                ),
                "source_vintage": "vintage:cd_117",
                "target_vintage": "vintage:cd_119",
            },
            "seed": "stream:household_location_block_v1",
            "clones": clones,
            "validation": [
                "us_block_location_gate",
                "puma_ladder_gate",
                "vintage_refusal",
            ],
        },
        "algorithm": {
            "id": US_STACKED_BLOCK_LOCATION_ALGORITHM_ID,
            "kernel": "with_household_us_block_location",
            "operator": "assign_us_block_location",
            "order": "before_gap_fill",
            "location_rule": _STACKED_BLOCK_LOCATION_RULE,
            "clones": clones,
        },
        "authorities": authorities,
        "seed": {
            "site": "us_block_location",
            "stream": "household_location_block_v1",
            "value_source": "cli.location_seed",
            "value": seed,
        },
    }


def _is_whole_number(value: object, *, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _validate_stacked_block_location_manifest_binding(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
) -> None:
    """Authenticate a ``block_v1`` household-location authority and receipt."""

    label = f"US stacked pool manifest {manifest_path}"
    assignment = manifest.get("geography_assignment")
    if not isinstance(assignment, Mapping):
        raise ValueError(f"{label} has no geography assignment receipt.")
    stage_receipts = manifest.get("stage_receipts")
    stage_assignment = (
        stage_receipts.get("geography_assignment")
        if isinstance(stage_receipts, Mapping)
        else None
    )
    if stage_assignment != assignment:
        raise ValueError(
            f"{label} geography assignment differs from its assembled-stage receipt."
        )
    if (
        assignment.get("artifact_kind")
        != "populace_us_stacked_household_geography_assignment"
        or assignment.get("schema_version") != 1
    ):
        raise ValueError(f"{label} has an unsupported geography assignment receipt.")
    contract = _mapping(
        assignment.get("contract"),
        label=f"{label} geography assignment contract",
    )
    seed_block = contract.get("seed")
    algorithm = contract.get("algorithm")
    authorities = contract.get("authorities")
    if (
        not isinstance(seed_block, Mapping)
        or not isinstance(algorithm, Mapping)
        or not isinstance(authorities, Mapping)
    ):
        raise ValueError(f"{label} block-location contract is malformed.")
    seed = seed_block.get("value")
    clones = algorithm.get("clones")
    if not _is_whole_number(seed, minimum=0):
        raise ValueError(f"{label} block-location seed must be a whole number >= 0.")
    if clones != 1 or isinstance(clones, bool):
        raise ValueError(
            f"{label} binds {clones!r} location clones; the stacked pool admits "
            "exactly one location per household."
        )
    block_authority = authorities.get(_STACKED_BLOCK_LADDER_ROLE)
    crosswalk_authority = authorities.get(_STACKED_CD_CROSSWALK_ROLE)
    if not isinstance(block_authority, Mapping) or not isinstance(
        crosswalk_authority, Mapping
    ):
        raise ValueError(f"{label} block-location authorities are incomplete.")
    cps_asec_sha256: dict[int, str] = {}
    for role, authority in authorities.items():
        if not str(role).startswith(_STACKED_CPS_ASEC_ROLE_PREFIX):
            continue
        income_year = (
            authority.get("income_year") if isinstance(authority, Mapping) else None
        )
        if not _is_whole_number(income_year, minimum=1) or role != (
            f"{_STACKED_CPS_ASEC_ROLE_PREFIX}{income_year}"
        ):
            raise ValueError(f"{label} CPS ASEC authority {role!r} is malformed.")
        cps_asec_sha256[int(income_year)] = str(authority.get("sha256"))
    if not cps_asec_sha256:
        raise ValueError(
            f"{label} block-location contract binds no CPS ASEC source geography."
        )
    expected_contract = expected_us_stacked_block_location_contract(
        seed=int(seed),
        clones=1,
        block_ladder_sha256=str(block_authority.get("sha256")),
        crosswalk_sha256=str(crosswalk_authority.get("sha256")),
        cps_asec_sha256=cps_asec_sha256,
    )
    if contract != expected_contract:
        raise ValueError(f"{label} block-location contract changed.")
    if manifest.get("random_seed") != 0:
        raise ValueError(f"{label} model random_seed changed.")

    provenance_pins = manifest.get("provenance_pins")
    if not isinstance(provenance_pins, Mapping):
        raise ValueError(f"{label} has no provenance pins.")
    for role in sorted(authorities):
        authority = authorities[role]
        pin = provenance_pins.get(role)
        sha256 = authority.get("sha256") if isinstance(authority, Mapping) else None
        if (
            not isinstance(pin, Mapping)
            or not isinstance(sha256, str)
            or _LOWERCASE_SHA256.fullmatch(sha256) is None
            or sha256 != pin.get("actual_sha256")
            or pin.get("expected_sha256") != pin.get("actual_sha256")
        ):
            raise ValueError(
                f"{label} geography authority {role!r} differs from its "
                "authenticated input pin."
            )

    location = manifest.get("household_location")
    ladder_record = (
        location.get("block_ladder") if isinstance(location, Mapping) else None
    )
    if (
        not isinstance(location, Mapping)
        or location != assignment.get("household_location")
        or location.get("rule") != US_STACKED_BLOCK_LOCATION_ALGORITHM_ID
        or location.get("location_rule") != _STACKED_BLOCK_LOCATION_RULE
        or location.get("seed") != seed
        or location.get("clones") != 1
        or not isinstance(ladder_record, Mapping)
        or ladder_record.get("sha256") != block_authority.get("sha256")
    ):
        raise ValueError(
            f"{label} household_location record does not match its "
            "block-location contract."
        )
    _block_ladder_layer_vintages(manifest, manifest_path=manifest_path)

    output = assignment.get("output")
    if not isinstance(output, Mapping):
        raise ValueError(f"{label} geography output is missing.")
    rows = output.get("household_rows")
    positive_rows = output.get("positive_congressional_district_rows")
    unique_values = output.get("unique_congressional_district_values")
    if (
        not _is_whole_number(rows, minimum=1)
        or positive_rows != rows
        or not _is_whole_number(unique_values, minimum=1)
        or location.get("households") != rows
        or location.get("rows") != rows
    ):
        raise ValueError(
            f"{label} does not prove one located block and a positive "
            "congressional district for every household."
        )
    order = assignment.get("pre_assignment_household_order")
    if (
        not isinstance(order, Mapping)
        or order.get("column") != "household_id"
        or order.get("codec") != "int64_little_endian.v1"
        or order.get("row_count") != rows
        or not isinstance(order.get("sha256"), str)
        or _LOWERCASE_SHA256.fullmatch(str(order["sha256"])) is None
    ):
        raise ValueError(f"{label} has an invalid seeded household-order receipt.")
    assigned_geography = assignment.get("assigned_household_geography")
    if (
        not isinstance(assigned_geography, Mapping)
        or assigned_geography.get("columns")
        != list(US_STACKED_BLOCK_LOCATION_DIGEST_COLUMNS)
        or assigned_geography.get("codec")
        != "block_location_column_major_int64_little_endian.v1"
        or assigned_geography.get("row_count") != rows
        or not isinstance(assigned_geography.get("sha256"), str)
        or _LOWERCASE_SHA256.fullmatch(str(assigned_geography["sha256"])) is None
    ):
        raise ValueError(
            f"{label} has an invalid ordered household block-location receipt."
        )
    summary = assignment.get("summary")
    if (
        not isinstance(summary, Mapping)
        or summary.get("applied") is not True
        or summary.get("household_rows") != rows
    ):
        raise ValueError(f"{label} has an invalid geography assignment summary.")
    gate = assignment.get("gate")
    gates = gate.get("gates") if isinstance(gate, Mapping) else None
    if (
        not isinstance(gate, Mapping)
        or not isinstance(gates, Mapping)
        or set(gates) != {"us_block_location", "us_puma_ladder"}
        or any(not isinstance(gates[name], Mapping) for name in gates)
        or not _admits_location_verdicts(
            manifest,
            gate.get("passed"),
            [gates[name].get("passed") for name in gates],
        )
    ):
        raise ValueError(
            f"{label} does not carry passed block-location and PUMA-ladder gates."
        )
    universe = assignment.get("target_universe")
    if (
        not isinstance(universe, Mapping)
        or not _is_whole_number(universe.get("district_count"), minimum=1)
        or not isinstance(universe.get("geoids_sha256"), str)
        or _LOWERCASE_SHA256.fullmatch(str(universe["geoids_sha256"])) is None
    ):
        raise ValueError(
            f"{label} has an invalid congressional-district target-universe receipt."
        )


def _ordered_household_id_receipt(
    household: pd.DataFrame,
    *,
    boundary: str,
) -> dict[str, object]:
    """Recompute the assignment receipt's ordered native-household identity."""

    column = "household_id"
    if column not in household:
        raise ValueError(f"{boundary} has no {column!r} column.")
    numeric = pd.to_numeric(household[column], errors="coerce").to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )
    valid = np.isfinite(numeric) & (numeric == np.floor(numeric))
    if not valid.all():
        raise ValueError(f"{boundary} {column} values must be integral.")
    ordered = numeric.astype("<i8", copy=False)
    digest = hashlib.sha256()
    digest.update(b"populace-ordered-household-id-int64-le-v1\0")
    digest.update(len(ordered).to_bytes(8, byteorder="little", signed=False))
    digest.update(ordered.tobytes(order="C"))
    return {
        "column": column,
        "codec": "int64_little_endian.v1",
        "row_count": len(ordered),
        "sha256": digest.hexdigest(),
    }


def _positive_integral_district_values(
    household: pd.DataFrame,
    *,
    boundary: str,
) -> np.ndarray:
    if CONGRESSIONAL_DISTRICT_GEOID_COLUMN not in household:
        raise ValueError(
            f"{boundary} has no {CONGRESSIONAL_DISTRICT_GEOID_COLUMN!r} column."
        )
    numeric = pd.to_numeric(
        household[CONGRESSIONAL_DISTRICT_GEOID_COLUMN],
        errors="coerce",
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    valid = np.isfinite(numeric) & (numeric > 0) & (numeric == np.floor(numeric))
    if not valid.all():
        raise ValueError(
            f"{boundary} requires a positive integral "
            f"{CONGRESSIONAL_DISTRICT_GEOID_COLUMN} on every household."
        )
    return numeric.astype(np.int64)


def _ordered_household_geography_receipt(
    household: pd.DataFrame,
    *,
    boundary: str,
) -> dict[str, object]:
    """Recompute the producer's ordered native-household geography digest."""

    columns = (
        "household_id",
        "puma",
        CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
        "county_fips",
    )
    missing = [column for column in columns if column not in household]
    if missing:
        raise ValueError(f"{boundary} is missing geography column(s): {missing}.")

    household_ids = pd.to_numeric(
        household["household_id"],
        errors="coerce",
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    valid_ids = np.isfinite(household_ids) & (household_ids == np.floor(household_ids))
    if not valid_ids.all():
        raise ValueError(f"{boundary} household_id values must be integral.")

    def fixed_width_values(column: str, width: int) -> np.ndarray:
        text = household[column].astype(str)
        if not text.str.fullmatch(rf"[0-9]{{{width}}}").all():
            raise ValueError(
                f"{boundary} {column!r} must contain exactly {width}-digit codes."
            )
        return text.astype(np.int64).to_numpy(dtype="<i8", copy=False)

    arrays = (
        household_ids.astype("<i8", copy=False),
        fixed_width_values("puma", 7),
        _positive_integral_district_values(
            household,
            boundary=boundary,
        ).astype("<i8", copy=False),
        fixed_width_values("county_fips", 5),
    )
    digest = hashlib.sha256()
    digest.update(b"populace-ordered-household-geography-column-major-int64-le-v1\0")
    digest.update(len(household).to_bytes(8, byteorder="little", signed=False))
    for values in arrays:
        digest.update(values.tobytes(order="C"))
    return {
        "columns": list(columns),
        "codec": "column_major_int64_little_endian.v1",
        "row_count": len(household),
        "sha256": digest.hexdigest(),
    }


def ordered_household_block_location_receipt(
    household: pd.DataFrame,
    *,
    boundary: str,
) -> dict[str, object]:
    """Digest ordered native household IDs and their located block geography.

    The producer (stacked pool tool) and every consumer compute this one
    function: household id, 15-digit block, 7-digit PUMA, positive integral
    congressional district and 5-digit county, column-major little-endian
    int64 under their own domain tag.
    """

    missing = [
        column
        for column in US_STACKED_BLOCK_LOCATION_DIGEST_COLUMNS
        if column not in household
    ]
    if missing:
        raise ValueError(f"{boundary} is missing geography column(s): {missing}.")
    household_ids = pd.to_numeric(
        household["household_id"],
        errors="coerce",
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    valid_ids = np.isfinite(household_ids) & (household_ids == np.floor(household_ids))
    if not valid_ids.all():
        raise ValueError(f"{boundary} household_id values must be integral.")

    def fixed_width_values(column: str, width: int) -> np.ndarray:
        text = household[column].astype(str)
        if not text.str.fullmatch(rf"[0-9]{{{width}}}").all():
            raise ValueError(
                f"{boundary} {column!r} must contain exactly {width}-digit codes."
            )
        return text.astype(np.int64).to_numpy(dtype="<i8", copy=False)

    arrays = (
        household_ids.astype("<i8", copy=False),
        fixed_width_values("block_geoid", 15),
        fixed_width_values("puma", 7),
        _positive_integral_district_values(
            household,
            boundary=boundary,
        ).astype("<i8", copy=False),
        fixed_width_values("county_fips", 5),
    )
    digest = hashlib.sha256()
    digest.update(
        b"populace-ordered-household-block-location-column-major-int64-le-v1\0"
    )
    digest.update(len(household).to_bytes(8, byteorder="little", signed=False))
    for values in arrays:
        digest.update(values.tobytes(order="C"))
    return {
        "columns": list(US_STACKED_BLOCK_LOCATION_DIGEST_COLUMNS),
        "codec": "block_location_column_major_int64_little_endian.v1",
        "row_count": len(household),
        "sha256": digest.hexdigest(),
    }


def _block_ladder_layer_vintages(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
) -> Mapping[str, str]:
    """The block ladder's layer vintages a block_v1 manifest records."""

    location = manifest.get("household_location")
    ladder = location.get("block_ladder") if isinstance(location, Mapping) else None
    vintages = ladder.get("layer_vintages") if isinstance(ladder, Mapping) else None
    if (
        not isinstance(vintages, Mapping)
        or not vintages
        or not all(
            isinstance(key, str) and isinstance(value, str) and key and value
            for key, value in vintages.items()
        )
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} household_location does "
            "not record its block ladder's layer vintages."
        )
    return vintages


def _validate_stacked_block_location_h5_binding(
    manifest: Mapping[str, object],
    household: pd.DataFrame,
    root_attributes: Mapping[str, str | None],
    *,
    manifest_path: Path,
    pool_path: Path,
) -> None:
    """Bind a ``block_v1`` manifest's location claims to the authenticated H5."""

    assignment = _mapping(
        manifest.get("geography_assignment"),
        label=f"US stacked pool manifest {manifest_path}.geography_assignment",
    )
    contract = _mapping(
        assignment.get("contract"),
        label=(
            f"US stacked pool manifest {manifest_path}.geography_assignment.contract"
        ),
    )
    authorities = _mapping(
        contract.get("authorities"),
        label=(
            "US stacked pool manifest "
            f"{manifest_path}.geography_assignment.contract.authorities"
        ),
    )
    crosswalk = _mapping(
        authorities.get(_STACKED_CD_CROSSWALK_ROLE),
        label=(
            "US stacked pool manifest "
            f"{manifest_path}.geography_assignment crosswalk authority"
        ),
    )
    block_ladder = _mapping(
        authorities.get(_STACKED_BLOCK_LADDER_ROLE),
        label=(
            "US stacked pool manifest "
            f"{manifest_path}.geography_assignment block-ladder authority"
        ),
    )
    seed = _mapping(
        contract.get("seed"),
        label=f"US stacked pool manifest {manifest_path} block-location seed",
    ).get("value")
    clones = _mapping(
        contract.get("algorithm"),
        label=f"US stacked pool manifest {manifest_path} block-location algorithm",
    ).get("clones")
    expected_attributes = {
        CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR: crosswalk.get("sha256"),
        CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR: crosswalk.get("target_vintage"),
        POPULACE_LOCATION_RULE_ATTR: _STACKED_BLOCK_LOCATION_RULE,
        POPULACE_LOCATION_SEED_ATTR: str(seed),
        POPULACE_LOCATION_CLONES_ATTR: str(clones),
        POPULACE_BLOCK_LADDER_SHA256_ATTR: block_ladder.get("sha256"),
        POPULACE_BLOCK_LADDER_VINTAGES_ATTR: json.dumps(
            dict(_block_ladder_layer_vintages(manifest, manifest_path=manifest_path)),
            sort_keys=True,
        ),
    }
    if (
        expected_attributes[CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR]
        != CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} does not name the current "
            "congressional-district target vintage."
        )
    mismatched_attributes = {
        key: {"expected": expected, "actual": root_attributes.get(key)}
        for key, expected in expected_attributes.items()
        if root_attributes.get(key) != expected
    }
    if mismatched_attributes:
        raise ValueError(
            f"US stacked pool H5 {pool_path} location root attributes do not "
            f"match its manifest: {mismatched_attributes}."
        )

    boundary = f"US stacked pool H5 {pool_path}"
    native_household, source_column = _stacked_native_households(
        household,
        boundary=boundary,
    )
    expected_order = assignment.get("pre_assignment_household_order")
    actual_order = _ordered_household_id_receipt(
        native_household,
        boundary=boundary,
    )
    if actual_order != expected_order:
        raise ValueError(
            f"{boundary} native household order differs from its manifest "
            "geography assignment receipt."
        )
    actual_geography = ordered_household_block_location_receipt(
        native_household,
        boundary=boundary,
    )
    if actual_geography != assignment.get("assigned_household_geography"):
        raise ValueError(
            f"{boundary} native household block location differs from its "
            "manifest assignment output receipt."
        )
    native_districts = _positive_integral_district_values(
        native_household,
        boundary=boundary,
    )
    _positive_integral_district_values(household, boundary=boundary)
    actual_output = {
        "household_rows": len(native_household),
        "positive_congressional_district_rows": len(native_districts),
        "unique_congressional_district_values": int(len(np.unique(native_districts))),
    }
    if assignment.get("output") != actual_output:
        raise ValueError(
            f"{boundary} household geography counts differ from its manifest "
            "assignment output receipt."
        )
    block = household["block_geoid"].astype(str)
    for column, width in (("tract_geoid", 11), ("county_fips", 5)):
        if column not in household:
            raise ValueError(f"{boundary} is missing geography column {column!r}.")
        if not household[column].astype(str).eq(block.str[:width]).all():
            raise ValueError(
                f"{boundary} {column!r} is not the prefix of its household's "
                "located block."
            )
    missing_coherent = [
        column
        for column in _STACKED_BLOCK_LOCATION_COHERENT_COLUMNS
        if column not in household
    ]
    if missing_coherent:
        raise ValueError(
            f"{boundary} is missing block-location column(s): {missing_coherent}."
        )
    grouped = household.groupby(source_column, sort=False, dropna=False)
    for column in _STACKED_BLOCK_LOCATION_COHERENT_COLUMNS:
        incoherent = grouped[column].nunique(dropna=False) > 1
        if bool(incoherent.any()):
            raise ValueError(
                f"{boundary} cloned household rows disagree on assigned "
                f"geography column {column!r}."
            )


def _stacked_native_households(
    household: pd.DataFrame,
    *,
    boundary: str,
) -> tuple[pd.DataFrame, str]:
    """Validate PUF-support clone lineage; return native rows and source column."""

    clone_column = support_clone_index_column("household")
    source_column = support_source_id_column("household")
    missing_lineage = [
        column for column in (source_column, clone_column) if column not in household
    ]
    if missing_lineage:
        raise ValueError(
            f"{boundary} is missing household clone-lineage column(s): "
            f"{missing_lineage}."
        )
    clone_index = pd.to_numeric(household[clone_column], errors="coerce")
    clone_numeric = clone_index.to_numpy(dtype=np.float64, na_value=np.nan)
    valid_clone_index = (
        np.isfinite(clone_numeric)
        & (clone_numeric >= 0)
        & (clone_numeric == np.floor(clone_numeric))
    )
    if not valid_clone_index.all():
        raise ValueError(f"{boundary} has invalid {clone_column!r} values.")
    source_ids = pd.to_numeric(household[source_column], errors="coerce")
    source_numeric = source_ids.to_numpy(dtype=np.float64, na_value=np.nan)
    valid_source_ids = np.isfinite(source_numeric) & (
        source_numeric == np.floor(source_numeric)
    )
    if not valid_source_ids.all():
        raise ValueError(f"{boundary} has invalid {source_column!r} values.")
    lineage = pd.DataFrame(
        {
            "source_id": source_numeric.astype(np.int64),
            "clone_index": clone_numeric.astype(np.int64),
        },
        index=household.index,
    )
    if lineage.duplicated(["source_id", "clone_index"]).any():
        raise ValueError(f"{boundary} has duplicate household clone-lineage roles.")
    native_counts = lineage["clone_index"].eq(0).groupby(lineage["source_id"]).sum()
    if not native_counts.eq(1).all():
        raise ValueError(
            f"{boundary} requires exactly one native household for every clone lineage."
        )
    native_mask = lineage["clone_index"].eq(0)
    native_household = household.loc[native_mask]
    native_ids = pd.to_numeric(
        native_household["household_id"], errors="coerce"
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    native_source_ids = lineage.loc[native_mask, "source_id"].to_numpy(dtype=np.float64)
    if not np.array_equal(native_ids, native_source_ids):
        raise ValueError(
            f"{boundary} native household IDs differ from their clone-lineage "
            "source IDs."
        )
    return native_household, source_column


def _validate_stacked_geography_h5_binding(
    manifest: Mapping[str, object],
    household: pd.DataFrame,
    root_attributes: Mapping[str, str | None],
    *,
    manifest_path: Path,
    pool_path: Path,
) -> None:
    """Bind current-schema manifest geography claims to the authenticated H5."""

    if manifest.get("pipeline") != _STACKED_PIPELINE:
        return
    if _stacked_geography_algorithm_id(manifest) == (
        US_STACKED_BLOCK_LOCATION_ALGORITHM_ID
    ):
        _validate_stacked_block_location_h5_binding(
            manifest,
            household,
            root_attributes,
            manifest_path=manifest_path,
            pool_path=pool_path,
        )
        return
    # A legacy-rule pool never writes location-rule root attributes; an H5
    # that carries them claims a rule its manifest does not bind.
    claimed_location_attributes = sorted(
        key
        for key in US_STACKED_BLOCK_LOCATION_ROOT_ATTRIBUTES
        if root_attributes.get(key) is not None
    )
    if claimed_location_attributes:
        raise ValueError(
            f"US stacked pool H5 {pool_path} carries location-rule root "
            f"attribute(s) {claimed_location_attributes} that its legacy-rule "
            f"manifest {manifest_path} does not bind."
        )
    assignment = _mapping(
        manifest.get("geography_assignment"),
        label=f"US stacked pool manifest {manifest_path}.geography_assignment",
    )
    contract = _mapping(
        assignment.get("contract"),
        label=(
            f"US stacked pool manifest {manifest_path}.geography_assignment.contract"
        ),
    )
    authorities = _mapping(
        contract.get("authorities"),
        label=(
            "US stacked pool manifest "
            f"{manifest_path}.geography_assignment.contract.authorities"
        ),
    )
    crosswalk = _mapping(
        authorities.get("congressional_district_vintage_crosswalk"),
        label=(
            "US stacked pool manifest "
            f"{manifest_path}.geography_assignment crosswalk authority"
        ),
    )
    expected_attributes = {
        CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR: crosswalk.get("sha256"),
        CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR: crosswalk.get("target_vintage"),
    }
    if (
        expected_attributes[CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR]
        != CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} does not name the current "
            "congressional-district target vintage."
        )
    mismatched_attributes = {
        key: {"expected": expected, "actual": root_attributes.get(key)}
        for key, expected in expected_attributes.items()
        if root_attributes.get(key) != expected
    }
    if mismatched_attributes:
        raise ValueError(
            f"US stacked pool H5 {pool_path} congressional-district root "
            f"attributes do not match its manifest: {mismatched_attributes}."
        )

    boundary = f"US stacked pool H5 {pool_path}"
    clone_column = support_clone_index_column("household")
    source_column = support_source_id_column("household")
    missing_lineage = [
        column for column in (source_column, clone_column) if column not in household
    ]
    if missing_lineage:
        raise ValueError(
            f"{boundary} is missing household clone-lineage column(s): "
            f"{missing_lineage}."
        )
    clone_index = pd.to_numeric(household[clone_column], errors="coerce")
    clone_numeric = clone_index.to_numpy(dtype=np.float64, na_value=np.nan)
    valid_clone_index = (
        np.isfinite(clone_numeric)
        & (clone_numeric >= 0)
        & (clone_numeric == np.floor(clone_numeric))
    )
    if not valid_clone_index.all():
        raise ValueError(f"{boundary} has invalid {clone_column!r} values.")
    source_ids = pd.to_numeric(household[source_column], errors="coerce")
    source_numeric = source_ids.to_numpy(dtype=np.float64, na_value=np.nan)
    valid_source_ids = np.isfinite(source_numeric) & (
        source_numeric == np.floor(source_numeric)
    )
    if not valid_source_ids.all():
        raise ValueError(f"{boundary} has invalid {source_column!r} values.")
    lineage = pd.DataFrame(
        {
            "source_id": source_numeric.astype(np.int64),
            "clone_index": clone_numeric.astype(np.int64),
        },
        index=household.index,
    )
    if lineage.duplicated(["source_id", "clone_index"]).any():
        raise ValueError(f"{boundary} has duplicate household clone-lineage roles.")
    native_counts = lineage["clone_index"].eq(0).groupby(lineage["source_id"]).sum()
    if not native_counts.eq(1).all():
        raise ValueError(
            f"{boundary} requires exactly one native household for every clone lineage."
        )
    native_mask = lineage["clone_index"].eq(0)
    native_household = household.loc[native_mask]
    native_ids = pd.to_numeric(
        native_household["household_id"], errors="coerce"
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    native_source_ids = lineage.loc[native_mask, "source_id"].to_numpy(dtype=np.float64)
    if not np.array_equal(native_ids, native_source_ids):
        raise ValueError(
            f"{boundary} native household IDs differ from their clone-lineage "
            "source IDs."
        )

    expected_order = assignment.get("pre_assignment_household_order")
    actual_order = _ordered_household_id_receipt(
        native_household,
        boundary=boundary,
    )
    if actual_order != expected_order:
        raise ValueError(
            f"{boundary} native household order differs from its manifest "
            "geography assignment receipt."
        )
    expected_geography = assignment.get("assigned_household_geography")
    actual_geography = _ordered_household_geography_receipt(
        native_household,
        boundary=boundary,
    )
    if actual_geography != expected_geography:
        raise ValueError(
            f"{boundary} native household geography differs from its manifest "
            "assignment output receipt."
        )

    native_districts = _positive_integral_district_values(
        native_household,
        boundary=boundary,
    )
    _positive_integral_district_values(household, boundary=boundary)
    actual_output = {
        "household_rows": len(native_household),
        "positive_congressional_district_rows": len(native_districts),
        "unique_congressional_district_values": int(len(np.unique(native_districts))),
    }
    if assignment.get("output") != actual_output:
        raise ValueError(
            f"{boundary} household geography counts differ from its manifest "
            "assignment output receipt."
        )

    geography_columns = (
        "puma",
        CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
        "county_fips",
    )
    grouped = household.groupby(source_column, sort=False, dropna=False)
    for column in geography_columns:
        incoherent = grouped[column].nunique(dropna=False) > 1
        if bool(incoherent.any()):
            raise ValueError(
                f"{boundary} cloned household rows disagree on assigned "
                f"geography column {column!r}."
            )


def _stacked_late_transition_binding(
    manifest: Mapping[str, object],
    *,
    manifest_path: Path,
    legacy_worker_authentication: (
        worker_identity_runtime.LegacyWorkerIdentityAuthentication | None
    ) = None,
) -> tuple[Mapping[str, object], Mapping[str, object], str] | None:
    """Return the signed DAG, derived authority, and independent authority SHA."""

    if manifest.get("pipeline") != "us-stacked-pool":
        return None
    stage_receipts = manifest.get("stage_receipts")
    impute = (
        stage_receipts.get("impute") if isinstance(stage_receipts, Mapping) else None
    )
    dag = (
        impute.get("stacked_late_producer_dag") if isinstance(impute, Mapping) else None
    )
    if not isinstance(dag, Mapping):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} has no late-producer "
            "DAG receipt."
        )
    from microcosm.build.us_runtime.stacked_spine import (
        _late_producer_transition_authority_receipt,
    )

    derived_authority = _late_producer_transition_authority_receipt(dag)
    expected_sha256 = derived_authority["sha256"]
    observed_sha256 = manifest.get("late_producer_transition_authority_sha256")
    if (
        not isinstance(observed_sha256, str)
        or _LOWERCASE_SHA256.fullmatch(observed_sha256) is None
        or observed_sha256 != expected_sha256
    ):
        raise ValueError(
            f"US stacked pool manifest {manifest_path} independently carried "
            "late-producer transition authority does not match its signed DAG "
            f"receipt; expected={expected_sha256!r}, observed={observed_sha256!r}."
        )
    return dag, derived_authority, observed_sha256


def load_simulation_ready_us_multispine_pool(
    path: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> tuple[Frame, dict[str, object], AuthenticatedPoolH5]:
    """Load a manifest-bound multispine pool with its importance weights.

    The companion manifest remains the readiness authority.  This loader first
    validates the manifest/H5/agreement publication triple, then reads the
    fixed-format entity tables and checks the H5 digest again after the read so
    bytes changed concurrently cannot be treated as the validated pool.  The
    pool's household weights retain their ``IMPORTANCE`` provenance; the
    legacy US loader deliberately labels historical datasets ``CALIBRATED``
    and is therefore not a valid consumer for this artifact.

    Returns:
        The reconstructed pool :class:`~microcosm.frame.Frame`, the exact
        manifest object whose artifact receipts authorized the load, and one
        immutable identity object for every downstream H5 consumer.
    """

    return _load_us_multispine_pool(
        path,
        expected_manifest_sha256=expected_manifest_sha256,
        require_simulation_ready=True,
    )


def load_authenticated_us_multispine_pool_for_scoring(
    path: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
    worker_identity_attestation: str | Path | None = None,
) -> tuple[Frame, dict[str, object], AuthenticatedPoolH5]:
    """Load authenticated pool evidence without promoting failed gates.

    A current stacked publication with ``status=gate_failed`` and
    ``simulation_ready=false`` remains useful as head-to-head evidence. This
    loader accepts that exact status pair, authenticates the same manifest,
    diagnostics, H5 bytes, run ID, terminal-gate aliases, and row counts as the
    production loader, and preserves the failed receipt. It is deliberately
    separate from :func:`load_simulation_ready_us_multispine_pool`, whose
    readiness contract is unchanged.
    """

    return _load_us_multispine_pool(
        path,
        expected_manifest_sha256=expected_manifest_sha256,
        require_simulation_ready=False,
        scoring_only=True,
        worker_identity_attestation=worker_identity_attestation,
    )


def load_authenticated_us_multispine_pool_for_release(
    path: str | Path,
    *,
    checks_mode: CheckGroupMode,
    expected_manifest_sha256: str | None = None,
) -> tuple[Frame, dict[str, object], AuthenticatedPoolH5]:
    """Load an authenticated pool for release build or release preflight.

    ``checks_mode`` is the mode of the check run that reads the pool. Under
    ``enforce`` this is the public simulation-ready loader. A run that
    doesn't enforce (``report`` or ``skip``) also admits the current stacked
    ``gate_failed`` status pair accepted for evidence scoring. Both branches
    authenticate the complete manifest/H5/diagnostics publication; neither
    changes the contract of the strict or scoring-only public loaders.
    """

    if checks_mode not in CHECK_GROUP_MODES:
        raise ValueError(
            f"checks_mode must be one of {list(CHECK_GROUP_MODES)}, got "
            f"{checks_mode!r}."
        )
    if checks_mode == "enforce":
        return load_simulation_ready_us_multispine_pool(
            path,
            expected_manifest_sha256=expected_manifest_sha256,
        )
    return _load_us_multispine_pool(
        path,
        expected_manifest_sha256=expected_manifest_sha256,
        require_simulation_ready=False,
    )


def _load_us_multispine_pool(
    path: str | Path,
    *,
    expected_manifest_sha256: str | None,
    require_simulation_ready: bool,
    scoring_only: bool = False,
    worker_identity_attestation: str | Path | None = None,
) -> tuple[Frame, dict[str, object], AuthenticatedPoolH5]:
    """Shared authenticated H5 reconstruction for readiness and scoring."""

    manifest_path = Path(path)
    manifest, authenticated_pool_h5 = _load_authenticated_us_multispine_pool_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
        accept_gate_failed=not require_simulation_ready,
        scoring_only=scoring_only,
        worker_identity_attestation=worker_identity_attestation,
    )
    agreement_gate = _mapping(
        manifest.get("agreement_gate"),
        label=f"US multispine pool manifest {manifest_path}.agreement_gate",
    )
    if require_simulation_ready and agreement_gate.get("passed") is not True:
        raise ValueError(
            f"US multispine pool manifest {manifest_path} has no passing "
            "agreement-gate verdict."
        )

    pool_path = authenticated_pool_h5.path
    metadata = read_nullable_us_h5_metadata(pool_path)
    stored_kind = metadata.get("household_weight_kind")
    if stored_kind != WeightKind.IMPORTANCE.value:
        raise ValueError(
            f"US multispine pool H5 {pool_path} must carry importance weights, "
            f"got {stored_kind!r}."
        )

    with pd.HDFStore(pool_path, mode="r") as store:
        keys = {key.lstrip("/") for key in store.keys()}
        missing = sorted(set(US_SCHEMA.entities) - keys)
        if missing:
            raise ValueError(
                f"US multispine pool H5 {pool_path} is missing entity table(s): "
                f"{missing}."
            )
        tables = {
            entity: canonicalize_table_string_dtypes(
                read_frame_table(store, entity),
                boundary="simulation-ready US pool H5 load",
                table_name=entity,
            )
            for entity in US_SCHEMA.entities
        }
        period = store[_TIME_PERIOD_KEY]
        root_attribute_set = store.get_node("/")._v_attrs
        geography_root_attributes = {
            key: _hdf_root_attribute_text(root_attribute_set, key)
            for key in (
                CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR,
                CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR,
                *US_STACKED_BLOCK_LOCATION_ROOT_ATTRIBUTES,
            )
        }

    if len(period) != 1 or period.tolist() != [manifest.get("period")]:
        raise ValueError(
            f"US multispine pool H5 {pool_path} period does not match its "
            f"manifest: H5={period.tolist()!r}, manifest={manifest.get('period')!r}."
        )
    household = tables["household"].copy()
    if "household_weight" not in household:
        raise ValueError(
            f"US multispine pool H5 {pool_path} household table has no "
            "household_weight column."
        )
    _validate_stacked_geography_h5_binding(
        manifest,
        household,
        geography_root_attributes,
        manifest_path=manifest_path,
        pool_path=pool_path,
    )
    household_weights = household.pop("household_weight").to_numpy(dtype=np.float64)
    tables["household"] = household
    late_transition = _stacked_late_transition_binding(
        manifest,
        manifest_path=manifest_path,
        legacy_worker_authentication=(
            authenticated_pool_h5._legacy_worker_authentication
        ),
    )
    frame_metadata: dict[str, object] = {}
    stack_manifest = _validated_stacked_sampling_manifest_binding(
        manifest,
        manifest_path=manifest_path,
    )
    if stack_manifest is not None:
        from microcosm.build.us_runtime.stacked_spine import (
            STACKED_SPINE_MANIFEST_KEY,
        )

        frame_metadata[STACKED_SPINE_MANIFEST_KEY] = deepcopy(stack_manifest)
    if late_transition is not None:
        _dag, transition_authority, _transition_authority_sha256 = late_transition
        from microcosm.build.us_runtime.stacked_spine import (
            US_LATE_PRODUCER_TRANSITION_AUTHORITY_KEY,
        )

        frame_metadata[US_LATE_PRODUCER_TRANSITION_AUTHORITY_KEY] = transition_authority
    frame = Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                household_weights,
                WeightKind.IMPORTANCE,
            )
        },
        metadata=frame_metadata,
    )
    if late_transition is not None:
        dag, _transition_authority, transition_authority_sha256 = late_transition
        from microcosm.build.us_runtime.stacked_spine import (
            validate_stacked_late_producer_transition_authority,
        )

        validate_stacked_late_producer_transition_authority(
            frame,
            dag,
            boundary=f"US stacked pool H5 {pool_path}",
            expected_transition_authority_sha256=transition_authority_sha256,
            legacy_worker_authentication=(
                authenticated_pool_h5._legacy_worker_authentication
            ),
        )

    provenance_counts = _mapping(
        manifest.get("provenance_counts"),
        label=f"US multispine pool manifest {manifest_path}.provenance_counts",
    )
    household_counts = _mapping(
        provenance_counts.get("household"),
        label=(
            f"US multispine pool manifest {manifest_path}.provenance_counts.household"
        ),
    )
    expected_households = household_counts.get("rows")
    if (
        isinstance(expected_households, bool)
        or not isinstance(expected_households, int)
        or expected_households != frame.n("household")
    ):
        raise ValueError(
            f"US multispine pool manifest {manifest_path} household row count "
            f"{expected_households!r} does not match H5 count "
            f"{frame.n('household')}."
        )

    # Close the validation/read time-of-check-to-time-of-use window.  A file
    # replacement during the HDF read must not inherit the first digest check.
    authenticated_pool_h5.verified_digest(
        consumer="pool loader post-HDF read",
    )
    if not scoring_only:
        refuse_denied_frame(
            frame, consumer="authenticated US multispine pool loader (loaded frame)"
        )
    return frame, manifest, authenticated_pool_h5


def read_nullable_us_h5_metadata(path: str | Path) -> dict[str, object]:
    """Read and validate the single JSON artifact-metadata row from an H5."""

    h5_path = Path(path)
    if not h5_path.is_file():
        raise FileNotFoundError(f"Nullable US H5 is not a file: {h5_path}")
    with pd.HDFStore(h5_path, mode="r") as store:
        try:
            raw_metadata = store[_METADATA_KEY]
        except KeyError as exc:
            raise ValueError(
                f"Nullable US H5 {h5_path} has no artifact metadata."
            ) from exc
    if len(raw_metadata) != 1:
        raise ValueError(
            f"Nullable US H5 {h5_path} must carry exactly one artifact metadata row."
        )
    try:
        metadata = json.loads(str(raw_metadata.iloc[0]))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Nullable US H5 {h5_path} artifact metadata is not valid JSON."
        ) from exc
    if not isinstance(metadata, dict):
        raise ValueError(
            f"Nullable US H5 {h5_path} artifact metadata must be a JSON object."
        )
    return metadata


def write_nullable_us_h5(
    frame: Frame,
    path: str | Path,
    *,
    period: int,
    artifact_kind: str,
    publication_run_id: str | None = None,
    materializer_version: int | None = None,
    root_attributes: Mapping[str, str] | None = None,
) -> None:
    """Atomically write and verify a nullable US single-year H5.

    The destination is replaced only after a temporary sibling has round-trip
    verified every nonempty entity table, household weights, period metadata,
    fixed-format storage, caller-declared root attributes, and the
    ``artifact_kind``.  A failed write or verification leaves any existing
    destination bytes untouched.  A raw write into a column the frame shares
    raises ``SharedColumnChangedError`` before anything is written; string
    columns are converted below, so the check must come first.
    """

    if not isinstance(frame, Frame):
        raise TypeError(f"frame must be a Frame, got {type(frame).__name__}.")
    frame.check_shared_columns()
    if not isinstance(artifact_kind, str) or not artifact_kind.strip():
        raise ValueError("artifact_kind must be a non-empty string.")
    if publication_run_id is not None and (
        not isinstance(publication_run_id, str) or not publication_run_id.strip()
    ):
        raise ValueError("publication_run_id must be a non-empty string when set.")
    if materializer_version is not None and (
        type(materializer_version) is not int or materializer_version <= 0
    ):
        raise ValueError("materializer_version must be a positive integer when set.")
    normalized_root_attributes = _validated_root_attributes(root_attributes)
    rules = reference_person_rule_attributes(frame)
    if rules:
        normalized_root_attributes = _validated_root_attributes(
            {**dict(normalized_root_attributes), **rules}
        )

    for entity in US_SCHEMA.entities:
        canonicalize_table_string_dtypes(
            frame.table(entity),
            boundary="nullable US H5 export",
            table_name=entity,
            reject_untyped_all_missing_object=True,
        )

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        _write_nullable_us_h5_file(
            frame,
            temporary,
            period=int(period),
            artifact_kind=artifact_kind,
            publication_run_id=publication_run_id,
            materializer_version=materializer_version,
            root_attributes=normalized_root_attributes,
        )
        _verify_nullable_us_h5(
            frame,
            temporary,
            period=int(period),
            artifact_kind=artifact_kind,
            publication_run_id=publication_run_id,
            materializer_version=materializer_version,
            root_attributes=normalized_root_attributes,
        )
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class StreamedEntityTable:
    """One entity table :func:`write_streamed_nullable_us_h5` writes in parts.

    ``columns`` lists each stored column in order with the dtype it is stored
    as (see :func:`microcosm.build.fixed_frame_tables.write_fixed_frame_table`);
    ``index`` is the row labels. ``row_values(names, start, stop)`` returns the
    named number or Boolean columns' values for rows ``start`` to ``stop``;
    ``whole_columns(names)`` returns the named string and object columns
    whole. Both are called again, with the same arguments, to verify the
    written file, so they must return the same values each time.
    ``nullable_boolean_columns`` are the object columns holding nullable
    Booleans that ``put_frame_table`` would record in its codec attribute;
    ``columns_name`` is the column labels' name (``DataFrame.columns.name``).
    """

    columns: tuple[tuple[str, object], ...]
    index: pd.Index
    row_values: Callable[[Sequence[str], int, int], Mapping[str, np.ndarray]]
    whole_columns: Callable[[Sequence[str]], Mapping[str, object]]
    nullable_boolean_columns: tuple[str, ...] = ()
    columns_name: object = None


def write_streamed_nullable_us_h5(
    tables: Mapping[str, StreamedEntityTable],
    path: str | Path,
    *,
    period: int,
    artifact_kind: str,
    household_weight_kind: str,
    chunk_rows: int,
    root_attributes: Mapping[str, str] | None = None,
    before_replace: Callable[[], None] | None = None,
) -> None:
    """:func:`write_nullable_us_h5` for tables too large to hold whole.

    Writes the same file ``write_nullable_us_h5`` writes from a frame with
    these tables: each entity table in the pandas fixed-format layout, the
    period table, the artifact metadata row and the root attributes. The
    tables are written in parts, a row range of the number and Boolean
    columns or one string column or object block at a time, through
    :func:`microcosm.build.fixed_frame_tables.write_fixed_frame_table`.

    The destination is replaced only after a temporary sibling has been
    reopened and verified: every column's stored values against the table's
    callbacks (number and Boolean values bit for bit, string and object
    columns as decoded and canonicalized, as ``write_nullable_us_h5``
    compares them), the row labels, column order, codec attribute, period,
    metadata and root attributes. The stored tables are decoded with
    :class:`~microcosm.build.fixed_frame_tables.FixedFrameTableReader`, which
    reads the labels with pandas' own code and decodes each array as pandas'
    fixed-format reader does. ``before_replace`` runs after verification and
    before the replace; an exception there, as anywhere, leaves any existing
    destination untouched.
    """

    if not isinstance(artifact_kind, str) or not artifact_kind.strip():
        raise ValueError("artifact_kind must be a non-empty string.")
    unknown = sorted(set(tables) - set(US_SCHEMA.entities))
    if unknown:
        raise ValueError(f"Streamed US H5 tables name unknown entities {unknown}.")
    normalized_root_attributes = _validated_root_attributes(root_attributes)
    metadata = _artifact_metadata_fields(
        household_weight_kind=household_weight_kind,
        artifact_kind=artifact_kind,
        publication_run_id=None,
        materializer_version=None,
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        with pd.HDFStore(temporary, mode="w") as store:
            for entity in US_SCHEMA.entities:
                if entity not in tables:
                    continue
                table = tables[entity]
                write_fixed_frame_table(
                    store,
                    entity,
                    table.columns,
                    index=table.index,
                    row_values=table.row_values,
                    whole_columns=table.whole_columns,
                    nullable_boolean_columns=table.nullable_boolean_columns,
                    chunk_rows=chunk_rows,
                    columns_name=table.columns_name,
                )
            _write_nullable_us_h5_trailer(
                store,
                period=int(period),
                metadata=metadata,
                root_attributes=normalized_root_attributes,
            )
        with pd.HDFStore(temporary, mode="r") as store:
            for entity in US_SCHEMA.entities:
                if entity in tables:
                    _verify_streamed_table(
                        store, entity, tables[entity], chunk_rows=chunk_rows
                    )
            _verify_nullable_us_h5_trailer(
                store,
                period=int(period),
                expected_metadata=metadata,
                root_attributes=normalized_root_attributes,
            )
        if before_replace is not None:
            before_replace()
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _verify_streamed_table(
    store: pd.HDFStore, entity: str, table: StreamedEntityTable, *, chunk_rows: int
) -> None:
    """Compare one written table with the values it was written from."""

    def refuse(detail: str) -> RuntimeError:
        return RuntimeError(
            f"Streamed US H5 round trip changed entity {entity!r}: {detail}"
        )

    if store.get_storer(entity).is_table:
        raise refuse("it is stored in table format")
    reader = FixedFrameTableReader(store, entity)
    names = [column for column, _ in table.columns]
    if list(reader.columns) != names:
        raise refuse(f"columns {list(reader.columns)}, expected {names}")
    if reader.columns_name != table.columns_name:
        raise refuse(
            f"column labels named {reader.columns_name!r}, expected "
            f"{table.columns_name!r}"
        )
    try:
        # As write_nullable_us_h5's verification compares them: a RangeIndex
        # is stored as integers and read back as an integer Index.
        pd.testing.assert_index_equal(reader.index(), table.index, exact="equiv")
    except AssertionError as exc:
        raise refuse(f"row labels: {exc}") from exc
    if reader.nullable_boolean_columns != frozenset(table.nullable_boolean_columns):
        raise refuse(
            f"nullable Boolean columns {sorted(reader.nullable_boolean_columns)}, "
            f"expected {sorted(table.nullable_boolean_columns)}"
        )
    rows = len(table.index)
    by_dtype: dict[str, list[str]] = {}
    pickled: list[str] = []
    for column, dtype in table.columns:
        if reader.is_row_readable(column):
            if reader.dtype(column) != dtype:
                raise refuse(f"column {column!r} stored as {reader.dtype(column)}")
            by_dtype.setdefault(np.dtype(dtype).name, []).append(column)
        else:
            pickled.append(column)
    for block_columns in by_dtype.values():
        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            stored = reader.read_rows(block_columns, start, stop)
            expected = table.row_values(block_columns, start, stop)
            for column in block_columns:
                written = np.ascontiguousarray(expected[column])
                if stored[column].dtype != written.dtype or (
                    stored[column].tobytes() != written.tobytes()
                ):
                    raise refuse(f"column {column!r} rows {start}:{stop} differ")
            del stored, expected
    string_columns = [
        column for column in pickled if dict(table.columns)[column] != np.dtype(object)
    ]
    object_columns = [column for column in pickled if column not in string_columns]
    groups = [([column], False) for column in string_columns]
    if object_columns:
        groups.append((object_columns, True))
    for group, is_object_block in groups:
        stored = reader.read_columns(group)
        expected = table.whole_columns(group)
        # pandas reads an object block whose every value is a string or
        # missing back as strings, an all-missing column included; the reader
        # then restores the nullable Boolean columns. The source columns are
        # converted the same way.
        source_read_as_strings = is_object_block and (
            pandas_reads_object_block_as_strings(expected[column] for column in group)
        )
        for column in group:
            stored_column = canonical_string_series(
                stored[column],
                boundary="nullable US H5 verification load",
                table_name=entity,
                column=column,
            )
            expected_values = expected[column]
            source_column = pd.Series(
                expected_values.array
                if isinstance(expected_values, pd.Series)
                else expected_values,
                index=table.index,
                name=column,
                copy=False,
            )
            if source_read_as_strings and column not in table.nullable_boolean_columns:
                source_column = source_column.astype(CANONICAL_STRING_DTYPE)
            # Both sides as decoded and canonicalized: pandas reads an object
            # column holding only strings back as a string column, so the
            # values it was written from are converted the same way.
            expected_column = canonical_string_series(
                source_column,
                boundary="nullable US H5 verification source",
                table_name=entity,
                column=column,
            )
            try:
                pd.testing.assert_series_equal(
                    stored_column, expected_column, check_exact=True
                )
            except AssertionError as exc:
                raise refuse(f"column {column!r}: {exc}") from exc
            # Release this column's converted copies before the next is read.
            del stored_column, source_column, expected_column
        del stored, expected


def _write_nullable_us_h5_file(
    frame: Frame,
    path: Path,
    *,
    period: int,
    artifact_kind: str,
    publication_run_id: str | None,
    materializer_version: int | None,
    root_attributes: tuple[tuple[str, str], ...],
) -> None:
    with pd.HDFStore(path, mode="w") as store:
        for entity in frame.entities:
            table = _export_table(frame, entity)
            if not len(table):
                continue
            put_frame_table(
                store,
                entity,
                table,
                preferred_format="fixed",
            )
        _write_nullable_us_h5_trailer(
            store,
            period=period,
            metadata=_artifact_metadata(
                frame,
                artifact_kind=artifact_kind,
                publication_run_id=publication_run_id,
                materializer_version=materializer_version,
            ),
            root_attributes=root_attributes,
        )


def _write_nullable_us_h5_trailer(
    store: pd.HDFStore,
    *,
    period: int,
    metadata: Mapping[str, object],
    root_attributes: tuple[tuple[str, str], ...],
) -> None:
    """The period table, the artifact metadata row and the root attributes."""

    store.put(
        _TIME_PERIOD_KEY,
        pd.Series([period]),
        format="table",
    )
    store.put(
        _METADATA_KEY,
        pd.Series([json.dumps(metadata, sort_keys=True)]),
        format="table",
    )
    root_node_attributes = store.get_node("/")._v_attrs
    for key, value in root_attributes:
        root_node_attributes[key] = value


def _verify_nullable_us_h5(
    frame: Frame,
    path: Path,
    *,
    period: int,
    artifact_kind: str,
    publication_run_id: str | None,
    materializer_version: int | None,
    root_attributes: tuple[tuple[str, str], ...],
) -> None:
    with pd.HDFStore(path, mode="r") as store:
        for entity in frame.entities:
            expected = _export_table(frame, entity)
            if not len(expected):
                continue
            expected = materialize_nullable_booleans_for_pytables(expected).table
            try:
                stored = canonicalize_table_string_dtypes(
                    read_frame_table(store, entity),
                    boundary="nullable US H5 verification load",
                    table_name=entity,
                )
            except KeyError as exc:
                raise RuntimeError(
                    f"Nullable US H5 round trip omitted entity {entity!r}."
                ) from exc
            try:
                pd.testing.assert_frame_equal(
                    stored,
                    expected,
                    check_exact=True,
                )
            except AssertionError as exc:
                raise RuntimeError(
                    f"Nullable US H5 round trip changed entity {entity!r}: {exc}"
                ) from exc
            if store.get_storer(entity).is_table:
                raise RuntimeError(
                    f"Nullable US H5 stored entity {entity!r} in table format."
                )

        _verify_nullable_us_h5_trailer(
            store,
            period=period,
            expected_metadata=_artifact_metadata(
                frame,
                artifact_kind=artifact_kind,
                publication_run_id=publication_run_id,
                materializer_version=materializer_version,
            ),
            root_attributes=root_attributes,
        )


def _verify_nullable_us_h5_trailer(
    store: pd.HDFStore,
    *,
    period: int,
    expected_metadata: Mapping[str, object],
    root_attributes: tuple[tuple[str, str], ...],
) -> None:
    stored_period = store[_TIME_PERIOD_KEY]
    if stored_period.tolist() != [period]:
        raise RuntimeError(
            "Nullable US H5 round trip changed the time period: "
            f"expected {period}, got {stored_period.tolist()}."
        )
    raw_metadata = store[_METADATA_KEY]
    if len(raw_metadata) != 1:
        raise RuntimeError(
            "Nullable US H5 must carry exactly one artifact metadata row."
        )
    try:
        stored_metadata = json.loads(str(raw_metadata.iloc[0]))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "Nullable US H5 artifact metadata is not valid JSON."
        ) from exc
    if stored_metadata != expected_metadata:
        raise RuntimeError(
            "Nullable US H5 round trip changed artifact metadata: "
            f"expected {expected_metadata}, got {stored_metadata}."
        )
    stored_root_attributes = store.get_node("/")._v_attrs
    for key, expected_value in root_attributes:
        try:
            stored_value = stored_root_attributes[key]
        except KeyError as exc:
            raise RuntimeError(
                f"Nullable US H5 round trip omitted root attribute {key!r}."
            ) from exc
        actual_value = _h5_root_attribute_text(stored_value)
        if actual_value != expected_value:
            raise RuntimeError(
                "Nullable US H5 round trip changed root attribute "
                f"{key!r}: expected {expected_value!r}, got {actual_value!r}."
            )


def _validated_root_attributes(
    root_attributes: Mapping[str, str] | None,
) -> tuple[tuple[str, str], ...]:
    if root_attributes is None:
        return ()
    if not isinstance(root_attributes, Mapping):
        raise TypeError("root_attributes must be a mapping of string names to strings.")

    pytables_owned_names = frozenset(
        {"CLASS", "PYTABLES_FORMAT_VERSION", "TITLE", "VERSION"}
    )
    normalized: list[tuple[str, str]] = []
    for key, value in root_attributes.items():
        if not isinstance(key, str):
            raise TypeError("root attribute names must be strings.")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(
                f"root attribute names must be non-empty HDF identifiers; got {key!r}."
            )
        if key in pytables_owned_names:
            raise ValueError(
                f"root attribute {key!r} is owned by the HDF materializer."
            )
        if not isinstance(value, str):
            raise TypeError(f"root attribute {key!r} must have a string value.")
        if not value:
            raise ValueError(f"root attribute {key!r} must not be empty.")
        normalized.append((key, value))
    return tuple(sorted(normalized))


def _h5_root_attribute_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode()
    return str(value)


def _hdf_root_attribute_text(attributes: object, key: str) -> str | None:
    try:
        value = attributes[key]  # type: ignore[index]
    except KeyError:
        return None
    return _h5_root_attribute_text(value)


def _export_table(frame: Frame, entity: str) -> pd.DataFrame:
    table = canonicalize_table_string_dtypes(
        frame.table(entity),
        boundary="nullable US H5 entity export",
        table_name=entity,
    )
    if entity != "household":
        return table
    household = table.copy(deep=False)
    # The household table keeps one block for each column the stages added,
    # so pandas would warn that it is highly fragmented.
    with fragmentation_warnings_silenced():
        household["household_weight"] = frame.weights_for("household").values
    return household


def _artifact_metadata(
    frame: Frame,
    *,
    artifact_kind: str,
    publication_run_id: str | None,
    materializer_version: int | None,
) -> dict[str, object]:
    return _artifact_metadata_fields(
        household_weight_kind=frame.weights_for("household").kind.value,
        artifact_kind=artifact_kind,
        publication_run_id=publication_run_id,
        materializer_version=materializer_version,
    )


def _artifact_metadata_fields(
    *,
    household_weight_kind: str,
    artifact_kind: str,
    publication_run_id: str | None,
    materializer_version: int | None,
) -> dict[str, object]:
    metadata = {
        "artifact_kind": artifact_kind,
        "entity_hdf_format": "fixed_nullable",
        "household_weight_kind": household_weight_kind,
    }
    if publication_run_id is not None:
        metadata["publication_run_id"] = publication_run_id
    if materializer_version is not None:
        metadata["materializer_version"] = materializer_version
    return metadata


def _read_json_object(
    path: Path,
    *,
    label: str,
    expected_sha256: str | None = None,
) -> dict[str, object]:
    payload, _, _ = _read_json_object_with_identity(
        path,
        label=label,
        expected_sha256=expected_sha256,
    )
    return payload


def _read_json_object_with_identity(
    path: Path,
    *,
    label: str,
    expected_sha256: str | None = None,
) -> tuple[dict[str, object], str, int]:
    try:
        raw = Path(path).read_bytes()
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} {path} is not readable valid JSON.") from exc
    observed_sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not _LOWERCASE_SHA256.fullmatch(
            expected_sha256
        ):
            raise ValueError(
                f"Expected {label} SHA-256 must be 64 lowercase hexadecimal characters."
            )
        if observed_sha256 != expected_sha256:
            raise ValueError(
                f"{label.capitalize()} SHA-256 mismatch for {path}: got "
                f"{observed_sha256}, expected {expected_sha256}."
            )
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} {path} is not readable valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} {path} must contain a JSON object.")
    return payload, observed_sha256, len(raw)


def _mapping(value: object, *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object.")
    return value


def _require_matching_terminal_gate_aliases(
    manifest: Mapping[str, object],
    diagnostics: Mapping[str, object],
    *,
    manifest_path: Path,
    diagnostics_path: Path,
    manifest_agreement_gate: Mapping[str, object],
    diagnostics_agreement_gate: Mapping[str, object],
    require_canonical_gate_set: bool = True,
) -> None:
    """Bind stacked terminal gates to the legacy compatibility aliases.

    Legacy two-spine manifests predate ``terminal_gates`` and remain valid
    without it.  The stacked pipeline declares that field as its terminal
    authority, so both publication documents must carry it and must reproduce
    their existing ``agreement_gate`` compatibility aliases exactly.
    """

    is_stacked = manifest.get("pipeline") == "us-stacked-pool"
    manifest_has_terminal = "terminal_gates" in manifest
    diagnostics_has_terminal = "terminal_gates" in diagnostics
    if not (is_stacked or manifest_has_terminal or diagnostics_has_terminal):
        return
    if not manifest_has_terminal:
        raise ValueError(
            f"US stacked pool manifest {manifest_path}.terminal_gates must be "
            "an object matching agreement_gate."
        )
    if not diagnostics_has_terminal:
        raise ValueError(
            f"US stacked pool diagnostics {diagnostics_path}.terminal_gates must "
            "be an object matching agreement_gate."
        )
    manifest_terminal_gates = _mapping(
        manifest.get("terminal_gates"),
        label=f"US stacked pool manifest {manifest_path}.terminal_gates",
    )
    diagnostics_terminal_gates = _mapping(
        diagnostics.get("terminal_gates"),
        label=f"US stacked pool diagnostics {diagnostics_path}.terminal_gates",
    )
    if manifest_terminal_gates != manifest_agreement_gate:
        raise ValueError(
            f"US stacked pool manifest {manifest_path} terminal_gates do not "
            "match agreement_gate."
        )
    if diagnostics_terminal_gates != diagnostics_agreement_gate:
        raise ValueError(
            f"US stacked pool diagnostics {diagnostics_path} terminal_gates do "
            "not match agreement_gate."
        )
    manifest_gates = _mapping(
        manifest_terminal_gates.get("gates"),
        label=f"US stacked pool manifest {manifest_path}.terminal_gates.gates",
    )
    diagnostics_gates = _mapping(
        diagnostics_terminal_gates.get("gates"),
        label=(f"US stacked pool diagnostics {diagnostics_path}.terminal_gates.gates"),
    )
    # The canonical gate set arrived with manifest schema 10. Attested
    # schema-9 pools sealed whatever terminal gates their build ran, so only
    # the alias equalities above apply to them. A manifest marked gate_failed
    # may also carry failed verdicts of the stages before the pool's end
    # (--checks report, 2.1 · 4).
    if not require_canonical_gate_set:
        return
    for label, gates in (
        (f"US stacked pool manifest {manifest_path}", manifest_gates),
        (f"US stacked pool diagnostics {diagnostics_path}", diagnostics_gates),
    ):
        if not _admits_extra_failed_verdicts(
            manifest, gates, _STACKED_TERMINAL_GATE_NAMES
        ):
            raise ValueError(
                f"{label} does not carry the canonical terminal gate set; "
                f"expected={sorted(_STACKED_TERMINAL_GATE_NAMES)}, "
                f"observed={sorted(gates)}."
            )


def _publication_run_id(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must name a non-empty publication run ID.")
    return value


def _require_matching_run_id(
    receipt: Mapping[str, object],
    publication_run_id: str,
    *,
    label: str,
) -> None:
    if receipt.get("publication_run_id") != publication_run_id:
        raise ValueError(f"{label} publication run ID does not match the manifest.")


def _artifact_path(receipt: Mapping[str, object], *, label: str) -> Path:
    raw_path = receipt.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{label}.path must be a non-empty string.")
    path = Path(raw_path)
    if not path.is_file():
        raise ValueError(f"{label}.path is not a file: {path}")
    return path


def _require_matching_sha256(
    path: Path,
    receipt: Mapping[str, object],
    *,
    label: str,
    require_size: bool = False,
) -> tuple[str, int]:
    expected = receipt.get("sha256")
    if not isinstance(expected, str) or not _LOWERCASE_SHA256.fullmatch(expected):
        raise ValueError(f"{label}.sha256 must be a lowercase SHA-256 digest.")
    expected_size = receipt.get("size_bytes")
    if require_size and (
        isinstance(expected_size, bool)
        or not isinstance(expected_size, int)
        or expected_size < 0
    ):
        raise ValueError(f"{label}.size_bytes must be a non-negative integer.")
    observed_sha256, observed_size_bytes = _file_sha256_and_size(path)
    if observed_sha256 != expected:
        raise ValueError(f"{label} SHA-256 does not match the published artifact.")
    if require_size and observed_size_bytes != expected_size:
        raise ValueError(
            f"{label} size_bytes {observed_size_bytes} does not match the "
            f"published artifact size {expected_size}."
        )
    return observed_sha256, observed_size_bytes


def _file_sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size_bytes = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size_bytes += len(chunk)
    return digest.hexdigest(), size_bytes


def _copy_file_bytes(source: Path, destination: Path) -> None:
    with (
        source.open("rb") as source_stream,
        destination.open("xb") as destination_stream,
    ):
        shutil.copyfileobj(source_stream, destination_stream, length=1024 * 1024)
