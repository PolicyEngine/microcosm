#!/usr/bin/env python3
"""Build the SHA-pinned, pre-calibration US input pool.

The default production path is the stacked pipeline:

``stack -> geography -> gap-fill -> PUF pass + tail -> late DAG -> derive -> seed -> simulate -> gates``.

Both survey arms use one composition-preserving ``--sample-fraction``; PUF
donors always remain full. The terminal completeness, by-origin, and
humanitarian-immigration gates replace two-spine agreement.
``--legacy-two-spine`` retains the retiring pipeline byte-for-byte for
reproducibility.

Every input is local and explicitly SHA-pinned; this tool never downloads
data. It writes a nullable input-only H5 plus a manifest and terminal gate
diagnostics. A failed gate still leaves diagnostic artifacts but returns
nonzero and never marks the pool simulation-ready. Calibration is downstream.

The standard 1% local smoke rung is expected to take roughly 2--4 hours and
stay within a 64 GiB memory envelope on a modern workstation. Most battery
comparisons receipt ``insufficient_support`` by design at this rung; that is a
validity-domain receipt, not a relaxed tolerance. Example (the committed
``tools/us_stacked_pool_smoke.sh.example`` carries the same invocation):

.. code-block:: console

   PYTHONPATH=packages/microcosm-frame/src:packages/microcosm-fit/src:packages/microcosm-calibrate/src:packages/microcosm-build/src:packages/microcosm-data/src \\
     /path/to/microcosm/.venv/bin/python tools/build_us_multispine_pool.py \\
     --sample-fraction 0.01 --sample-seed 578 \\
     --clone-attachment-fraction 1.0 --clone-attachment-seed 578 \\
     --asec-raw-stage-h5 "$ASEC_H5" --asec-raw-stage-h5-sha256 "$ASEC_SHA" \\
     --acs-household-zip "$ACS_H_ZIP" --acs-household-zip-sha256 "$ACS_H_SHA" \\
     --acs-person-zip "$ACS_P_ZIP" --acs-person-zip-sha256 "$ACS_P_SHA" \\
     --acs-rent-h5 "$RENT_H5" --acs-rent-h5-sha256 "$RENT_SHA" \\
     --puf-h5 "$PUF_H5" --puf-h5-sha256 "$PUF_SHA" \\
     --puf-source-year-csv "$PUF_CSV" \\
     --puf-source-year-csv-sha256 "$PUF_CSV_SHA" \\
     --ledger-facts "$FEED" --ledger-facts-sha256 "$FEED_SHA" \\
     --puma-ladder "$PUMA_LADDER" --puma-ladder-sha256 "$PUMA_LADDER_SHA" \\
     --congressional-district-vintage-crosswalk "$CD_CROSSWALK" \\
     --congressional-district-vintage-crosswalk-sha256 "$CD_CROSSWALK_SHA" \\
     --out "$OUT"
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import re
import subprocess
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from datetime import UTC, datetime
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.check_run import (
    CHECK_RESULTS_FILENAME,
    STEP_CHECK_RESULTS_DIRECTORY,
    CheckRun,
    StageBlockedError,
    StageResult,
    current_check_run,
    open_check_run,
    run_stage,
)
from microcosm.build.frame_checkpoint import (
    load_frame_checkpoint,
    write_frame_checkpoint,
)
from microcosm.build.frame_sampling import EXACT_COUNT_RULE
from microcosm.build.gate_battery import ReducedBuild
from microcosm.build.gates import (
    FitWeightRecord,
    GateReport,
    GateResult,
)
from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.logbook import record_build_attempt
from microcosm.build.serialization_dtypes import canonicalize_frame_string_dtypes
from microcosm.build.spec_engine import (
    assert_legacy_payload_equal,
    compile_to_legacy_payload,
    load_bundle,
)
from microcosm.build.spec_engine.battery_semantics import (
    project_battery_legacy_contract,
)
from microcosm.build.us_runtime.acs_bedrooms import (
    acs_bedroom_contract_identity,
    prepare_acs_bedroom_donor,
)
from microcosm.build.us_runtime.acs_income_universe import (
    acs_pums_earnings_universe_contract_identity,
)
from microcosm.build.us_runtime.acs_inputs import (
    AcsNativeInputResult,
    map_acs_native_inputs,
)
from microcosm.build.us_runtime.acs_pums import (
    AcsPumsSource,
    build_acs_pums_unit_frame,
)
from microcosm.build.us_runtime.acs_sources import (
    AcsSourceArtifact,
    AcsSourceManifest,
    load_acs_source_manifest,
)
from microcosm.build.us_runtime.acs_transfer import (
    ACS_DONOR_CHANNEL_AUTO,
    DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
    transfer_acs_inputs,
)
from microcosm.build.us_runtime.acs_transfer_bank import AcsTransferTargetBankStore
from microcosm.build.us_runtime.asec_checkpoint import (
    load_asec_raw_stage_checkpoint,
)
from microcosm.build.us_runtime.battery_bindings import us_part_manifest
from microcosm.build.us_runtime.block_location import (
    US_BLOCK_LOCATION_RULE_ID,
    US_LOCATION_RULE_BLOCK_V1,
    US_LOCATION_RULE_CHOICES,
    US_LOCATION_RULE_LEGACY,
    UsLocationLadder,
    load_us_location_ladder,
    us_block_location_gate,
    us_block_location_manifest,
    with_household_us_block_location,
)
from microcosm.build.us_runtime.congressional_district_geography import (
    CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR,
    CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR,
    CURRENT_CONGRESSIONAL_DISTRICT_PREFIX,
    CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
    load_congressional_district_vintage_crosswalk,
)
from microcosm.build.us_runtime.county_vintage import COUNTY_FIPS_2023_COLUMN
from microcosm.build.us_runtime.cps_source_geography import (
    cps_source_geography,
    load_cps_household_geography,
)
from microcosm.build.us_runtime.eligibility_inputs import (
    US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS,
    US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS,
)
from microcosm.build.us_runtime.h5_io import (
    POPULACE_BLOCK_LADDER_SHA256_ATTR,
    POPULACE_BLOCK_LADDER_VINTAGES_ATTR,
    POPULACE_LOCATION_CLONES_ATTR,
    POPULACE_LOCATION_RULE_ATTR,
    POPULACE_LOCATION_SEED_ATTR,
    US_LEGACY_MULTISPINE_POOL_CHECKPOINT_MATERIALIZER_VERSION,
    US_MULTISPINE_AGREEMENT_DIAGNOSTICS_ARTIFACT_KIND,
    US_MULTISPINE_POOL_H5_ARTIFACT_KIND,
    US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION,
    US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND,
    US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION,
    US_STACKED_POOL_BLOCK_LOCATION_OPERATOR_ORDER,
    US_STACKED_POOL_OPERATOR_ORDER,
    load_simulation_ready_us_multispine_pool_manifest,
    ordered_household_block_location_receipt,
    write_nullable_us_h5,
)
from microcosm.build.us_runtime.housing_inputs import (
    ACS_2022_RENT_ARTIFACT_SHA256,
    load_acs_2022_rent_donor,
)

# The pool's end checks call this, by_origin_battery and
# stacked_completeness_gate as ``tool:`` references: the check run looks them
# up in this module's globals, where a test patches them.
from microcosm.build.us_runtime.immigration import (
    us_immigration_composition_gate,  # noqa: F401
)
from microcosm.build.us_runtime.multispine_pool import (
    POOL_CHECKPOINT_STAGE_ORDER,
    POOL_DERIVE_OPERATOR_ORDER,
    POOL_HOUSEHOLD_MASS_SHARES,
    POOL_OPERATOR_ORDER,
    POOL_POST_CLONE_SOURCE_OPERATOR_ORDER,
    POOL_PRE_CLONE_SOURCE_OPERATOR_ORDER,
    POOL_RANDOM_SEED,
    POOL_SIMULATION_HOUSEHOLD_BATCH_SIZE,
    POOL_SPINE_AGREEMENT_REGISTRY,
    POOL_TIME_PERIOD,
    MultispinePoolCheckpoint,
    MultispinePoolResult,
    PoolStageOutput,
    assert_no_model_simulated_take_up_columns,
    complete_multispine_source_inputs,
    derive_multispine_pool_inputs,
    materialize_multispine_agreement_outputs,
    pool_remaining_stage_input_manifest_receipt,
    pool_transfer_target_families,
    prepare_multispine_source_inputs_for_clone,
    run_multispine_pool_path,
    seed_multispine_pool_inputs,
)
from microcosm.build.us_runtime.operator_boundary import (
    assert_operator_free_source_frame,
)
from microcosm.build.us_runtime.pool_checks import (
    US_POOL_PART,
    pool_check_verdicts,
    pool_end_verdicts,
    raise_sealed_end_check_errors,
)
from microcosm.build.us_runtime.puf_capital_gains_tail import (
    PUF_CAPITAL_GAINS_TAIL_MANIFEST_SCHEMA_VERSION,
    preflight_puf_capital_gains_tail,
    puf_capital_gains_tail_support_contract_identity,
    transfer_puf_capital_gains_tail,
    validate_puf_capital_gains_tail_manifest,
)
from microcosm.build.us_runtime.puf_donor_io import load_puf_tax_unit_donor
from microcosm.build.us_runtime.puf_qrf_chain import (
    PRIMARY_QRF_CHECKPOINT_SCHEMA_VERSION,
    PRIMARY_QRF_MANIFEST_FILENAME,
    PRIMARY_QRF_TARGET_ORDER,
    finalize_primary_puf_qrf_chain,
    initialize_primary_puf_qrf_chain,
    run_primary_puf_qrf_chain,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID,
    US_PUF_SUPPORT_FIT_NAME,
)
from microcosm.build.us_runtime.puma_ladder import (
    UsPumaLadder,
    load_us_puma_ladder,
    us_puma_ladder_assignment_summary,
    us_puma_ladder_gate,
    with_household_us_puma_ladder,
)
from microcosm.build.us_runtime.qbi_inputs import (
    us_qbi_post_reconciliation_person_columns,
    us_qbi_reconciliation_contract_identity,
    validate_us_qbi_reconciliation_live_output,
)
from microcosm.build.us_runtime.relationship_inputs import US_UNMARRIED_PARTNER_FLAG
from microcosm.build.us_runtime.stacked_battery_contract import (
    build_live_stacked_battery_contract,
)
from microcosm.build.us_runtime.stacked_spine import (
    ACS_STACKED_SUPPORT_CHANNEL,
    CANONICAL_STACKED_GAP_FILL_SURFACE,
    CANONICAL_STACKED_POST_PUF_TRANSFER_SURFACE,
    DEFAULT_STACKED_HOUSEHOLD_MASS_SHARES,
    PRIMARY_PUF_EXECUTION_CONFIG_SCHEMA_VERSION,
    assemble_stacked_spine,
    assert_stacked_tail_cells_preserved,
    by_origin_battery,  # noqa: F401
    finalize_pool_retirement_transfers,
    gap_fill_stacked_spine,
    prepare_stacked_tail_derivation,
    run_stacked_late_producer_dag,
    run_stacked_puf_pass,
    stacked_completeness_gate,  # noqa: F401
    stacked_gap_fill_plan,
    stacked_gap_fill_producer_schedule_receipt,
    stacked_late_primary_checkpoint_input_binding,
    stacked_late_primary_resource_receipts,
    stacked_late_producer_resource_semantics_receipt,
    stacked_spine_authority_receipt,
    validate_stacked_late_producer_receipt,
    validate_stacked_late_producer_transition_authority,
    validate_stacked_spine_frame,
)
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    SPINE_ASSEMBLY_MANIFEST_KEY,
    spine_provenance_counts,
    support_clone_index_column,
    support_source_id_column,
    validate_assembly_provenance,
)
from microcosm.build.us_runtime.take_up_contract import take_up_contract_identity
from microcosm.build.us_runtime.us_late_overlap_ownership import (
    us_late_overlap_ownership_receipt,
)
from microcosm.build.us_runtime.us_late_producer_registry import (
    CANONICAL_US_LATE_TRANSFER_GROUPS,
    us_late_producer_schedule_receipt,
)
from microcosm.build.us_runtime.worker_identity import (
    current_worker_execution_authentication_receipt,
)
from microcosm.frame import US_SCHEMA, Frame

__all__ = [
    "POOL_H5_ARTIFACT_KIND",
    "POOL_MANIFEST_SCHEMA_VERSION",
    "POOL_STAGE_CHECKPOINT_MATERIALIZER_VERSION",
    "POOL_STAGE_CHECKPOINT_SCHEMA_VERSION",
    "PoolBuildOutputs",
    "StackedPoolBuildResult",
    "build_multispine_pool",
    "build_stacked_pool",
    "load_simulation_ready_us_multispine_pool_manifest",
    "main",
    "stacked_checkpoint_artifact_protocol_identity",
]

POOL_MANIFEST_SCHEMA_VERSION = US_MULTISPINE_POOL_MANIFEST_SCHEMA_VERSION
"""Schema version for the companion pool build manifest."""

# ``--legacy-two-spine`` retains the retiring publication envelope. Stacked
# publication and checkpoint-envelope versions may advance independently.
_LEGACY_POOL_MANIFEST_SCHEMA_VERSION = 4

POOL_H5_ARTIFACT_KIND = US_MULTISPINE_POOL_H5_ARTIFACT_KIND
"""Neutral H5 artifact kind; readiness is asserted only by the manifest."""

POOL_STAGE_CHECKPOINT_SCHEMA_VERSION = 1
"""Serialization contract for pool stage checkpoint metadata and sidecars."""

# Pool stage checkpoint semantic-invalidation ledger.
#
# 1: Initial resumable pool path. It binds the assembled-source producer,
#    pre/post-clone operator registries, physical PUF clone and QRF target
#    order, tail and ACS transfer producers, derive registry, take-up seeding,
#    SSI materialization, fixed seeds/period/fit sizes, and PolicyEngine-US.
# 2: The take-up contract identity binds the canonical SHA-256 of the entire
#    parsed resource, plus readable explicit fields. Version-1 volume
#    checkpoints are deliberately stale.
# 3: The tail-manifest schema and filing-status-exact recipient-support
#    contract are explicit identity fields.  Earlier checkpoints may have
#    silently hard-failed a thin status and are deliberately stale.
# 4: The declared late-stage producer-input DAG, including its derived order,
#    full source-input inventories, and nineteen bounded transfer groups, is
#    bound into checkpoint identity.  Fixed source-then-transfer checkpoints
#    are deliberately stale.
# 5: Stacked transferred and simulated checkpoints carry and validate the
#    independently propagated late-producer transition authority. Earlier
#    envelopes cannot authenticate a reissued execution receipt.
# 6: Frame-checkpoint schema v3 materializes pandas nullable booleans as bool
#    values plus an explicit null mask when needed. Earlier envelopes cannot
#    prove that declared absences survived serialization.
# 7: Stacked primary-PUF output universes are explicit. Earlier envelopes can
#    contain nulls outside the PUF clone for an output declared over the whole
#    pool and therefore cannot resume safely even when their bank is reusable.
# 8: The pre-clone housing callback fills CPS bedrooms from the full mapped
#    ACS-2024 donor. Earlier materializations lack this input and are stale.
# 9: The PUF donor ages to the pool period by us/puf_donor_aging.json from the
#    pinned feed, and finalization pins the PUF arm's level per carrier to the
#    aged donor's (microcosm#1248). Earlier checkpoints hold draws from an
#    unaged donor and are stale.
# 10: ACS native citizenship/origin/arrival inputs, pooled immigration control
#    scaling, and hard post-transfer humanitarian reconciliation change the
#    assembled and transferred outputs (microcosm#767). Earlier checkpoints
#    cannot resume.
# 11: Survey contributions use one SCF account mix per contributor. This
#    changes the survey amounts and the training data for copies.
# 12: Service placement and net business income change the retirement
#    deductions and the forest's predictors.
# 13: An owner household whose copy drew no property tax keeps the survey's
#    amount (microcosm#2242). Earlier checkpoints hold a zero there.
#
# Bump this version whenever any producer above changes a stage output without
# changing one of the explicit identity fields below. In particular, adding,
# removing, reordering, or changing an operator kernel requires a bump even if
# its public registry name stays constant. Correctness takes priority over
# retaining warm checkpoints (the same rule as TARGET_FRAME_CHECKPOINT's
# materializer-version ledger in build_us_fiscal_refresh_release.py).
#
# Pure-string object columns and canonical pandas string columns are two
# supported physical encodings of the same v2 logical values. The reader
# authenticates the literal stored bytes and sidecar schema first, then
# normalizes that logical view in memory. Moving between those encodings does
# not change a producer's scalar output and therefore does not advance this
# ledger; changing string values or the canonical logical dtype policy does.
POOL_STAGE_CHECKPOINT_MATERIALIZER_VERSION = 13

# Bind both checkpoint paths to the padded integer and clone reference types.
_SPINE_INTEGER_CONTRACT = "float64_nan_exact_int64_clone_references"

_PRIMARY_QRF_N_ESTIMATORS = 100
_ACS_TRANSFER_N_ESTIMATORS = 100
_PRIMARY_QRF_INPUT_BINDING_FILENAME = "pool-input-binding.json"
_PRIMARY_QRF_INPUT_BINDING_SCHEMA_VERSION = 1
_POOL_STAGE_CHECKPOINT_ARTIFACT_KIND = "populace_us_multispine_pool_stage_checkpoint"
_POOL_STAGE_CHECKPOINT_MANIFEST_ARTIFACT_KIND = (
    "populace_us_multispine_pool_stage_checkpoint_manifest"
)
_POOL_STAGE_CHECKPOINT_RECEIPTS_ARTIFACT_KIND = (
    "populace_us_multispine_pool_stage_checkpoint_operational_receipts"
)
_POOL_STAGE_CHECKPOINT_FILENAMES: Mapping[str, str] = {
    stage: f"{stage}.checkpoint.h5" for stage in POOL_CHECKPOINT_STAGE_ORDER
}
_POOL_SIMULATION_OUTPUT_COLUMN = "ssi"
_LOWERCASE_SHA256 = re.compile(r"[0-9a-f]{64}")
_BANK_IDENTITY_SIBLING_SCAN_LIMIT = 64
_STACKED_SAMPLE_RUNG_TOKENS: Mapping[float, str] = {
    0.01: "f001",
    0.04: "f004",
    0.10: "f010",
    0.25: "f025",
    1.00: "f100",
}
_STACKED_LEGACY_RELEASE_LINE = "populace-us-2024"
_STACKED_PIPELINE = "us-stacked-pool"
_STACKED_CHECKPOINT_IDENTITY_ARTIFACT_KIND = (
    "populace_us_stacked_pool_checkpoint_identity"
)
# Version 15 ages the PUF donor from the pinned feed and pins the PUF arm's
# level per carrier to the aged donor's (microcosm#1248). Native ACS
# humanitarian eligibility, pooled immigration control scaling,
# reconciliation and the final composition gate (microcosm#767) take no
# version of their own: they move the late-producer schedule and the stacked
# authority receipt that this identity binds.
# Version 14 binds the full ACS-2024 bedroom donor and pre-clone CPS draw.
# Version 13 binds the portable authenticated primary-QRF worker identity.
# Version 12 binds the post-assembly household geography assignment authority,
# target vintage, algorithm, operator order, and seed.  Earlier checkpoints
# predate the congressional-district support required by release preflight.
# Version 11 additionally bound the primary-PUF whole-pool universe semantics.
# Earlier checkpoints must rebuild rather than resume with a nullable
# s_corp_income leaf. Version 10 bound the complete late-resource semantics and
# corrected outer order (the primary PUF callback is nested inside the DAG).
_STACKED_CHECKPOINT_MATERIALIZER_VERSION = 15
_STACKED_RELEASE_ID_PATTERN = re.compile(
    r"^populace-us-2024-stacked-f(?:001|004|010|025|100)-s[0-9]+-"
    r"asec[0-9]+-acs[0-9]+-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$"
)

_STACKED_GEOGRAPHY_ASSIGNMENT_ALGORITHM = (
    "assign_us_puma_ladder.population_weighted_overlap.v1"
)
_STACKED_GEOGRAPHY_ASSIGNMENT_ORDER = "before_gap_fill"
_STACKED_GEOGRAPHY_ASSIGNMENT_SEED_SITE = "legacy_puma_ladder"
_STACKED_PUMA_LADDER_INPUT_ROLE = "puma_ladder"
_STACKED_PUMA_LADDER_SOURCE_REF = "source:us_puma_ladder_2020"
_STACKED_PUMA_LADDER_SHA256 = (
    "39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8"
)
_STACKED_CD_CROSSWALK_INPUT_ROLE = "congressional_district_vintage_crosswalk"
_STACKED_CD_CROSSWALK_SOURCE_REF = (
    "source:us_congressional_district_vintage_crosswalk_117_to_119"
)
_STACKED_CD_CROSSWALK_SHA256 = (
    "a347303fff3fea145f758488c43cb94355df5a8cb5e512552b2ee3791d2aa233"
)
_STACKED_CD_CROSSWALK_SOURCE_VINTAGE_REF = "vintage:cd_117"
_STACKED_CD_CROSSWALK_SOURCE_VINTAGE = "117th_congress"
_STACKED_CD_CROSSWALK_TARGET_VINTAGE_REF = "vintage:cd_119"
# --location-rule block_v1 (microcosm#696).  Its seed site and stream are
# deliberately outside the spec engine's legacy-v1 seed protocol, which pins
# only the default (legacy) geography operator.
_STACKED_BLOCK_LOCATION_OPERATOR = "assign_us_block_location"
_STACKED_BLOCK_LOCATION_SEED_SITE = "us_block_location"
_STACKED_BLOCK_LOCATION_SEED_STREAM = "household_location_block_v1"
_STACKED_BLOCK_LADDER_INPUT_ROLE = "block_ladder"
_STACKED_BLOCK_LADDER_SOURCE_REF = "source:us_block_ladder_2020_puma"
_STACKED_CPS_ASEC_INPUT_ROLE_PREFIX = "cps_asec_household_geography_"
_STACKED_BLOCK_LOCATION_DERIVED_COLUMNS = (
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
# The downstream checks that fix one household row per source record and so
# cannot yet admit K > 1 location clones on the stacked line.
_STACKED_LOCATION_CLONE_BLOCKERS = (
    "support_provenance.validate_assembly_provenance (exact native row counts "
    "per survey channel)",
    "stacked_spine.validate_stacked_spine_frame (realized stack counts and "
    "lineage digests, re-checked against the stack receipt in "
    "build_us_multispine_pool.build_stacked_pool)",
    "stacked_spine._validate_stacked_clone_role_lifecycle (household clone "
    "roles {0}, {0,1} or {0,1,2} only)",
    "build_us_multispine_pool._validate_stacked_geography_assignment_receipt "
    "(ordered native household-id digest and household_rows)",
)

type PoolOperator = Callable[[Frame], PoolStageOutput]


def stacked_checkpoint_artifact_protocol_identity() -> dict[str, object]:
    """Return the static generation-0 stacked checkpoint identity envelope."""

    return {
        "artifact_kind": _STACKED_CHECKPOINT_IDENTITY_ARTIFACT_KIND,
        "schema_version": POOL_STAGE_CHECKPOINT_SCHEMA_VERSION,
        "materializer_version": _STACKED_CHECKPOINT_MATERIALIZER_VERSION,
        "pipeline": _STACKED_PIPELINE,
    }


@dataclass(frozen=True)
class PoolBuildOutputs:
    """Deterministic output paths derived from the requested H5 path."""

    pool_h5: Path
    manifest: Path
    agreement_diagnostics: Path
    checkpoint_root: Path
    primary_qrf_checkpoint_dir: Path
    acs_transfer_checkpoint_dir: Path


@dataclass(frozen=True)
class StackedPoolBuildResult:
    """Input-only stacked pool and its fresh terminal gate verdicts."""

    frame: Frame
    stack_receipt: Mapping[str, object]
    assembly_receipt: Mapping[str, object]
    provenance_counts: Mapping[str, Mapping[str, object]]
    stage_receipts: Mapping[str, Mapping[str, object]]
    terminal_gates: tuple[GateResult, ...]
    release_id: str
    qbi_transition_authority_sha256: str | None = None
    late_producer_transition_authority_sha256: str | None = None

    @property
    def simulation_ready(self) -> bool:
        return all(gate.passed for gate in self.terminal_gates)


@dataclass
class _StackedAttemptState:
    """Mutable terminal-attempt evidence collected for Logbook emission."""

    build_id: str
    identity_digest: str
    input_pins_digest: str
    phases_reached: list[str]
    gate_verdicts: dict[str, dict[str, object]]
    artifact_location: str | None = None


@dataclass(frozen=True)
class _VerifiedInput:
    role: str
    path: Path
    expected_sha256: str
    actual_sha256: str
    size_bytes: int

    def to_manifest(self) -> dict[str, object]:
        return {
            "path": str(self.path.resolve()),
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class _LoadedInputs:
    asec: Frame
    acs: Frame
    acs_rent_donor: pd.DataFrame
    acs_bedroom_donor: pd.DataFrame
    puf_donor: pd.DataFrame
    asec_raw_stage_checkpoint: Mapping[str, object]
    acs_build: Mapping[str, object]
    acs_native_inputs: Mapping[str, Mapping[str, Any]]
    puf_donor_build: Mapping[str, object]


def _sha256_argument(value: str) -> str:
    if not _LOWERCASE_SHA256.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "SHA-256 pins must be exactly 64 lowercase hexadecimal characters."
        )
    return value


def _standard_sample_fraction(value: str) -> float:
    try:
        fraction = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "sample fraction must be one of 0.01, 0.04, 0.10, 0.25, or 1.0."
        ) from exc
    if fraction not in _STACKED_SAMPLE_RUNG_TOKENS:
        raise argparse.ArgumentTypeError(
            "sample fraction must be one of 0.01, 0.04, 0.10, 0.25, or 1.0."
        )
    return fraction


def _unit_fraction(value: str) -> float:
    try:
        fraction = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "clone attachment fraction must be greater than zero and at most one."
        ) from exc
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise argparse.ArgumentTypeError(
            "clone attachment fraction must be greater than zero and at most one."
        )
    return fraction


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asec-raw-stage-h5",
        required=True,
        type=Path,
        help="Operator-untouched ASEC raw_source_mapping Frame checkpoint.",
    )
    parser.add_argument(
        "--asec-raw-stage-h5-sha256",
        required=True,
        type=_sha256_argument,
        help="Expected SHA-256 of --asec-raw-stage-h5.",
    )
    parser.add_argument(
        "--acs-household-zip",
        required=True,
        type=Path,
        help="Local packaged-pin ACS 2024 1-year household PUMS archive.",
    )
    parser.add_argument(
        "--acs-household-zip-sha256",
        required=True,
        type=_sha256_argument,
        help="Expected SHA-256 of --acs-household-zip.",
    )
    parser.add_argument(
        "--acs-person-zip",
        required=True,
        type=Path,
        help="Local packaged-pin ACS 2024 1-year person PUMS archive.",
    )
    parser.add_argument(
        "--acs-person-zip-sha256",
        required=True,
        type=_sha256_argument,
        help="Expected SHA-256 of --acs-person-zip.",
    )
    parser.add_argument(
        "--acs-rent-h5",
        required=True,
        type=Path,
        help="Local canonical ACS 2022 rent-donor H5.",
    )
    parser.add_argument(
        "--acs-rent-h5-sha256",
        required=True,
        type=_sha256_argument,
        help="Expected canonical SHA-256 of --acs-rent-h5.",
    )
    parser.add_argument(
        "--puf-h5",
        required=True,
        type=Path,
        help="Processed PUF tax-unit donor H5.",
    )
    parser.add_argument(
        "--puf-h5-sha256",
        required=True,
        type=_sha256_argument,
        help="Expected SHA-256 of --puf-h5.",
    )
    parser.add_argument(
        "--puf-source-year-csv",
        required=True,
        type=Path,
        help="Restricted source-year PUF CSV used for E00100 alignment.",
    )
    parser.add_argument(
        "--puf-source-year-csv-sha256",
        required=True,
        type=_sha256_argument,
        help="Expected SHA-256 of --puf-source-year-csv.",
    )
    parser.add_argument(
        "--ledger-facts",
        required=True,
        type=Path,
        help=(
            "Ledger consumer facts JSONL. The PUF donor ages to the pool "
            "period from its SOI rows and the targets' CBO series "
            "(us/puf_donor_aging.json, microcosm#1248): pass the feed the "
            "release compiles its targets from."
        ),
    )
    parser.add_argument(
        "--ledger-facts-sha256",
        required=True,
        type=_sha256_argument,
        help="Expected SHA-256 of --ledger-facts.",
    )
    parser.add_argument(
        "--puma-ladder",
        type=Path,
        help=(
            "Pinned national PUMA-overlap ladder. Required by the default "
            "stacked pipeline; unused by --legacy-two-spine."
        ),
    )
    parser.add_argument(
        "--puma-ladder-sha256",
        type=_sha256_argument,
        help=(
            "Canonical SHA-256 of --puma-ladder. Required by the default "
            "stacked pipeline; unused by --legacy-two-spine."
        ),
    )
    parser.add_argument(
        "--congressional-district-vintage-crosswalk",
        type=Path,
        help=(
            "Pinned 117th-to-119th congressional-district crosswalk. Required "
            "by the default stacked pipeline; unused by --legacy-two-spine."
        ),
    )
    parser.add_argument(
        "--congressional-district-vintage-crosswalk-sha256",
        type=_sha256_argument,
        help=(
            "Canonical SHA-256 of --congressional-district-vintage-crosswalk. "
            "Required by the default stacked pipeline; unused by "
            "--legacy-two-spine."
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Destination nullable input-pool H5; sidecars derive from this path.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        help=(
            "Durable root for stage and primary-QRF checkpoints. Defaults to "
            "<out-stem>.checkpoints alongside --out; point it at a persistent "
            "volume to resume across fresh workers and output directories."
        ),
    )
    parser.add_argument(
        "--sample-fraction",
        type=_standard_sample_fraction,
        default=1.0,
        help="Uniform survey-arm rung: 0.01/0.04 smoke, 0.10 dev, 0.25 probe, or 1.0 full.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=578,
        help="Non-negative whole-household survey sampling seed (default: 578).",
    )
    parser.add_argument(
        "--clone-attachment-fraction",
        type=_unit_fraction,
        default=1.0,
        help="Separate PUF clone attachment fraction (default: 1.0).",
    )
    parser.add_argument(
        "--clone-attachment-seed",
        type=int,
        default=578,
        help="Non-negative PUF clone attachment seed (default: 578).",
    )
    parser.add_argument(
        "--logbook-prev-row-digest",
        type=_sha256_argument,
        help=(
            "Optional current Logbook chain head. If omitted, "
            "POPULACE_LOGBOOK_PREV_ROW_DIGEST is used, then genesis null."
        ),
    )
    parser.add_argument(
        "--legacy-two-spine",
        action="store_true",
        help="Run the byte-compatible retiring two-spine pipeline.",
    )
    parser.add_argument(
        "--config-authority",
        choices=("constants", "constants_adapter"),
        default="constants",
        help=(
            "Configuration receipt mode. constants_adapter compiles and "
            "equality-attests the packaged US bundle, then still executes "
            "through the generation-0 constants path (default: constants)."
        ),
    )
    parser.add_argument(
        "--checks",
        choices=("enforce", "report"),
        default="enforce",
        help=(
            "The mode of the pool's checks (us/checks.json, part pool). "
            "enforce (the default) stops the build at a failed location, "
            "hours-worked or weights-audit check, and marks the pool not "
            "ready when an end check fails. report records every check and "
            "goes on; a pool whose checks failed is written gate_failed, "
            "which only a run that doesn't enforce its checks reads, and the "
            "tool exits 1. The pool's manifest records readiness from its "
            "checks' verdicts, so it takes no skip."
        ),
    )
    return parser


def _location_parser() -> argparse.ArgumentParser:
    """Household-location options (microcosm#696), parsed beside ``_parser``.

    They live in their own parser so the pinned stacked parser surface and
    its tests stay byte-identical; ``main`` merges both namespaces.
    """

    parser = argparse.ArgumentParser(
        add_help=False,
        allow_abbrev=False,
        description="Household location options (default: --location-rule legacy).",
    )
    parser.add_argument(
        "--location-rule",
        choices=US_LOCATION_RULE_CHOICES,
        default=US_LOCATION_RULE_LEGACY,
        help=(
            "Household location rule. legacy (default) keeps the pinned "
            "PUMA-ladder draw byte-for-byte; block_v1 draws one 2020 census "
            "block per household within its finest source geography (ACS "
            "PUMA; CPS ASEC county, or state minus identified counties) and "
            "derives every other geography from the block (microcosm#696)."
        ),
    )
    parser.add_argument(
        "--location-seed",
        type=int,
        default=0,
        help="Non-negative block_v1 location seed (default: 0; legacy refuses others).",
    )
    parser.add_argument(
        "--location-clones",
        type=int,
        default=1,
        help=(
            "Locations per household (default: 1). The stacked pool refuses "
            "more than one; see the error for the checks that still fix one "
            "row per source household."
        ),
    )
    parser.add_argument(
        "--block-ladder",
        type=Path,
        help=(
            "2020 block ladder carrying the additive per-block PUMA array. "
            "Required by --location-rule block_v1; refused otherwise."
        ),
    )
    parser.add_argument(
        "--block-ladder-sha256",
        type=_sha256_argument,
        help="Expected SHA-256 of --block-ladder (required by block_v1).",
    )
    parser.add_argument(
        "--cps-asec-h5",
        action="append",
        metavar="INCOME_YEAR=PATH",
        help=(
            "Processed CPS ASEC H5 (census_cps_{INCOME_YEAR}.h5) whose "
            "household GESTFIPS/GTCO/GTCBSA define ASEC candidate blocks. "
            "Repeat once per ASEC source year; required by block_v1."
        ),
    )
    parser.add_argument(
        "--cps-asec-h5-sha256",
        action="append",
        metavar="INCOME_YEAR=SHA256",
        help="Expected SHA-256 of each --cps-asec-h5, keyed by the same year.",
    )
    return parser


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Parse the location options, then the pinned stacked/legacy options."""

    location_parser = _location_parser()
    location_args, remaining = location_parser.parse_known_args(argv)
    if any(token in {"-h", "--help"} for token in remaining):
        location_parser.print_help()
    args = _parser().parse_args(remaining)
    for key, value in vars(location_args).items():
        setattr(args, key, value)
    return args


def _output_paths(
    path: Path,
    *,
    checkpoint_root: Path | None = None,
) -> PoolBuildOutputs:
    pool_h5 = Path(path)
    if pool_h5.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError("--out must name an .h5 or .hdf5 file.")
    resolved_checkpoint_root = (
        Path(checkpoint_root)
        if checkpoint_root is not None
        else pool_h5.with_suffix(".checkpoints")
    )
    return PoolBuildOutputs(
        pool_h5=pool_h5,
        manifest=pool_h5.with_suffix(".manifest.json"),
        agreement_diagnostics=pool_h5.with_suffix(".agreement.json"),
        checkpoint_root=resolved_checkpoint_root,
        primary_qrf_checkpoint_dir=resolved_checkpoint_root / "primary-qrf",
        acs_transfer_checkpoint_dir=resolved_checkpoint_root / "acs-transfer",
    )


def _stacked_output_paths(
    path: Path,
    *,
    checkpoint_root: Path | None = None,
) -> PoolBuildOutputs:
    """Use a terminal-gates sidecar without changing legacy output names."""

    outputs = _output_paths(path, checkpoint_root=checkpoint_root)
    return replace(
        outputs,
        agreement_diagnostics=outputs.pool_h5.with_suffix(".gates.json"),
    )


def _with_checkpoint_identity(
    outputs: PoolBuildOutputs,
    *,
    base_identity_sha256: str,
) -> PoolBuildOutputs:
    """Select non-mixing intra-phase bank directories for one pool identity."""

    return replace(
        outputs,
        primary_qrf_checkpoint_dir=(
            outputs.checkpoint_root / "primary-qrf" / base_identity_sha256
        ),
        acs_transfer_checkpoint_dir=(
            outputs.checkpoint_root / "acs-transfer" / base_identity_sha256
        ),
    )


def _identity_routed_bank_open_receipt(
    selected_dir: Path,
    *,
    current_base_identity_sha256: str,
) -> dict[str, object]:
    """Name bypassed prior-identity siblings without opening their contents."""

    selected = Path(selected_dir)
    if not _LOWERCASE_SHA256.fullmatch(current_base_identity_sha256):
        raise ValueError("Current bank base identity must be a lowercase SHA-256.")
    if selected.name != current_base_identity_sha256:
        raise ValueError(
            "Identity-routed bank path does not end in its current base identity: "
            f"{selected}."
        )
    bank_root = selected.parent
    entries_examined = 0
    truncated = False
    mismatches: list[dict[str, object]] = []
    if bank_root.exists():
        if not bank_root.is_dir():
            raise ValueError(
                f"Identity-routed bank root is not a directory: {bank_root}."
            )
        with os.scandir(bank_root) as entries:
            for entry in entries:
                if entries_examined == _BANK_IDENTITY_SIBLING_SCAN_LIMIT:
                    truncated = True
                    break
                entries_examined += 1
                stale_digest = entry.name
                if (
                    stale_digest == current_base_identity_sha256
                    or not _LOWERCASE_SHA256.fullmatch(stale_digest)
                    or not entry.is_dir(follow_symlinks=False)
                ):
                    continue
                mismatches.append(
                    {
                        "load_status": "identity_mismatch",
                        "stale_base_identity_sha256": stale_digest,
                        "current_base_identity_sha256": (current_base_identity_sha256),
                        "disposition": "bypassed",
                        "path": str((bank_root / stale_digest).resolve()),
                    }
                )
    mismatches.sort(key=lambda record: str(record["stale_base_identity_sha256"]))
    return {
        "bank_root": str(bank_root.resolve()),
        "selected_path": str(selected.resolve()),
        "current_base_identity_sha256": current_base_identity_sha256,
        "scan": {
            "limit": _BANK_IDENTITY_SIBLING_SCAN_LIMIT,
            "entries_examined": entries_examined,
            "truncated": truncated,
        },
        "identity_mismatches": mismatches,
    }


def _verify_file(role: str, path: Path, expected_sha256: str) -> _VerifiedInput:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"{role} input is not a file: {source}")
    actual_sha256 = _file_sha256(source)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{role} SHA-256 mismatch for {source}: got {actual_sha256}, "
            f"expected {expected_sha256}."
        )
    return _VerifiedInput(
        role=role,
        path=source,
        expected_sha256=expected_sha256,
        actual_sha256=actual_sha256,
        size_bytes=source.stat().st_size,
    )


def _verify_acs_file(
    role: str,
    path: Path,
    expected_sha256: str,
    packaged: AcsSourceArtifact,
) -> _VerifiedInput:
    if expected_sha256 != packaged.sha256:
        raise ValueError(
            f"{role} CLI pin differs from the packaged ACS source pin: "
            f"got {expected_sha256}, expected {packaged.sha256}."
        )
    verified = _verify_file(role, path, expected_sha256)
    if verified.size_bytes != packaged.size_bytes:
        raise ValueError(
            f"{role} byte-size mismatch for {path}: got {verified.size_bytes}, "
            f"expected packaged size {packaged.size_bytes}."
        )
    return verified


def _stacked_geography_assignment_contract() -> dict[str, object]:
    """Return the closed household-geography authority bound by every cache."""

    return {
        "declaration": {
            "anchor": "puma",
            "order": _STACKED_GEOGRAPHY_ASSIGNMENT_ORDER,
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
            "derive": [
                "puma",
                CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
                "county_fips",
            ],
            "assertions": [
                "observed_acs_puma_preserved",
                "geography_state_prefix_consistent",
            ],
            "ladder_source": _STACKED_PUMA_LADDER_SOURCE_REF,
            "congressional_district_vintage_crosswalk": {
                "source_ref": _STACKED_CD_CROSSWALK_SOURCE_REF,
                "source_vintage": _STACKED_CD_CROSSWALK_SOURCE_VINTAGE_REF,
                "target_vintage": _STACKED_CD_CROSSWALK_TARGET_VINTAGE_REF,
            },
            "seed": "stream:geography_legacy",
            "default_seed": POOL_RANDOM_SEED,
            "assign_tract": False,
            "layer_vintages": {
                "congressional_district": _STACKED_CD_CROSSWALK_TARGET_VINTAGE_REF,
                "county": "vintage:census_2020",
                "puma": "vintage:puma_2020",
                "tract": "vintage:census_2020",
            },
            "validation": ["puma_ladder_gate", "vintage_refusal"],
        },
        "algorithm": {
            "id": _STACKED_GEOGRAPHY_ASSIGNMENT_ALGORITHM,
            "kernel": "assign_us_puma_ladder",
            "operator": "assign_us_puma_ladder",
            "order": _STACKED_GEOGRAPHY_ASSIGNMENT_ORDER,
            "assign_tract": False,
        },
        "authorities": {
            _STACKED_PUMA_LADDER_INPUT_ROLE: {
                "input_role": _STACKED_PUMA_LADDER_INPUT_ROLE,
                "source_ref": _STACKED_PUMA_LADDER_SOURCE_REF,
                "sha256": _STACKED_PUMA_LADDER_SHA256,
            },
            _STACKED_CD_CROSSWALK_INPUT_ROLE: {
                "input_role": _STACKED_CD_CROSSWALK_INPUT_ROLE,
                "source_ref": _STACKED_CD_CROSSWALK_SOURCE_REF,
                "sha256": _STACKED_CD_CROSSWALK_SHA256,
                "source_vintage_ref": _STACKED_CD_CROSSWALK_SOURCE_VINTAGE_REF,
                "source_vintage": _STACKED_CD_CROSSWALK_SOURCE_VINTAGE,
                "target_vintage_ref": _STACKED_CD_CROSSWALK_TARGET_VINTAGE_REF,
                "target_vintage": CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
            },
        },
        "seed": {
            "site": _STACKED_GEOGRAPHY_ASSIGNMENT_SEED_SITE,
            "stream": "geography_legacy",
            "value_source": "run_request.build_model_seed",
            "value": POOL_RANDOM_SEED,
        },
    }


def _stacked_block_location_contract(
    seed: int,
    clones: int,
    ladder_sha256: str,
    *,
    cps_asec_sha256: Mapping[int, str],
    crosswalk_sha256: str = _STACKED_CD_CROSSWALK_SHA256,
) -> dict[str, object]:
    """Return the closed ``block_v1`` household-location authority.

    The legacy contract (:func:`_stacked_geography_assignment_contract`) is
    untouched; this one replaces it only under ``--location-rule block_v1``.
    Its algorithm id is the shared block-location rule id, its seed site and
    stream are outside the legacy-v1 seed protocol, and its authorities are
    the block ladder, the congressional-district vintage crosswalk (target
    universe and release attrs) and every CPS ASEC household-geography H5
    the ASEC candidate sets read.  ``h5_io.expected_us_stacked_block_location_contract``
    is the consumer's independent copy.
    """

    authorities: dict[str, object] = {
        _STACKED_BLOCK_LADDER_INPUT_ROLE: {
            "input_role": _STACKED_BLOCK_LADDER_INPUT_ROLE,
            "source_ref": _STACKED_BLOCK_LADDER_SOURCE_REF,
            "sha256": ladder_sha256,
        },
        _STACKED_CD_CROSSWALK_INPUT_ROLE: {
            "input_role": _STACKED_CD_CROSSWALK_INPUT_ROLE,
            "source_ref": _STACKED_CD_CROSSWALK_SOURCE_REF,
            "sha256": crosswalk_sha256,
            "source_vintage_ref": _STACKED_CD_CROSSWALK_SOURCE_VINTAGE_REF,
            "source_vintage": _STACKED_CD_CROSSWALK_SOURCE_VINTAGE,
            "target_vintage_ref": _STACKED_CD_CROSSWALK_TARGET_VINTAGE_REF,
            "target_vintage": CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
        },
    }
    for income_year, sha256 in sorted(cps_asec_sha256.items()):
        role = _stacked_cps_asec_input_role(income_year)
        authorities[role] = {
            "input_role": role,
            "source_ref": f"source:census_cps_{int(income_year)}",
            "income_year": int(income_year),
            "sha256": sha256,
        }
    return {
        "declaration": {
            "anchor": "block",
            "order": _STACKED_GEOGRAPHY_ASSIGNMENT_ORDER,
            "location_rule": US_LOCATION_RULE_BLOCK_V1,
            "kernels": {
                "assign": f"kernel:{_STACKED_BLOCK_LOCATION_OPERATOR}",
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
            "derive": list(_STACKED_BLOCK_LOCATION_DERIVED_COLUMNS),
            "assertions": [
                "observed_acs_puma_preserved",
                "block_state_matches_state_fips",
                "geography_derived_from_block",
            ],
            "ladder_source": _STACKED_BLOCK_LADDER_SOURCE_REF,
            "congressional_district_vintage_crosswalk": {
                "source_ref": _STACKED_CD_CROSSWALK_SOURCE_REF,
                "source_vintage": _STACKED_CD_CROSSWALK_SOURCE_VINTAGE_REF,
                "target_vintage": _STACKED_CD_CROSSWALK_TARGET_VINTAGE_REF,
            },
            "seed": f"stream:{_STACKED_BLOCK_LOCATION_SEED_STREAM}",
            "clones": int(clones),
            "validation": [
                "us_block_location_gate",
                "puma_ladder_gate",
                "vintage_refusal",
            ],
        },
        "algorithm": {
            "id": US_BLOCK_LOCATION_RULE_ID,
            "kernel": "with_household_us_block_location",
            "operator": _STACKED_BLOCK_LOCATION_OPERATOR,
            "order": _STACKED_GEOGRAPHY_ASSIGNMENT_ORDER,
            "location_rule": US_LOCATION_RULE_BLOCK_V1,
            "clones": int(clones),
        },
        "authorities": authorities,
        "seed": {
            "site": _STACKED_BLOCK_LOCATION_SEED_SITE,
            "stream": _STACKED_BLOCK_LOCATION_SEED_STREAM,
            "value_source": "cli.location_seed",
            "value": int(seed),
        },
    }


def _stacked_cps_asec_input_role(income_year: int) -> str:
    return f"{_STACKED_CPS_ASEC_INPUT_ROLE_PREFIX}{int(income_year)}"


def _location_rule(args: argparse.Namespace) -> str:
    """The requested location rule; namespaces without the flag are legacy."""

    return getattr(args, "location_rule", US_LOCATION_RULE_LEGACY)


def _is_block_location(args: argparse.Namespace) -> bool:
    return _location_rule(args) == US_LOCATION_RULE_BLOCK_V1


def _year_keyed_arguments(
    values: Sequence[str] | None,
    *,
    option: str,
) -> dict[int, str]:
    """Parse repeated ``INCOME_YEAR=VALUE`` options into a year-keyed map."""

    parsed: dict[int, str] = {}
    for raw in values or ():
        year_text, separator, value = str(raw).partition("=")
        if not separator or not year_text.strip().isdigit() or not value:
            raise ValueError(f"{option} expects INCOME_YEAR=VALUE, got {raw!r}.")
        year = int(year_text)
        if year in parsed:
            raise ValueError(f"{option} repeats income year {year}.")
        parsed[year] = value
    return parsed


def _cps_asec_h5_arguments(
    args: argparse.Namespace,
) -> tuple[dict[int, Path], dict[int, str]]:
    """The block_v1 CPS ASEC household-geography H5s and their pins."""

    paths = {
        year: Path(value)
        for year, value in _year_keyed_arguments(
            getattr(args, "cps_asec_h5", None), option="--cps-asec-h5"
        ).items()
    }
    pins = _year_keyed_arguments(
        getattr(args, "cps_asec_h5_sha256", None), option="--cps-asec-h5-sha256"
    )
    for year, value in pins.items():
        if not _LOWERCASE_SHA256.fullmatch(value):
            raise ValueError(
                f"--cps-asec-h5-sha256 {year}= must be exactly 64 lowercase "
                "hexadecimal characters."
            )
    return paths, pins


def _stacked_location_contract_for_args(
    args: argparse.Namespace,
) -> dict[str, object]:
    """The geography contract a configured run binds (legacy by default)."""

    if not _is_block_location(args):
        return _stacked_geography_assignment_contract()
    _require_stacked_block_location_arguments(args)
    _paths, cps_pins = _cps_asec_h5_arguments(args)
    return _stacked_block_location_contract(
        args.location_seed,
        args.location_clones,
        args.block_ladder_sha256,
        cps_asec_sha256=cps_pins,
        crosswalk_sha256=args.congressional_district_vintage_crosswalk_sha256,
    )


def _stacked_operator_order_for_contract(
    contract: Mapping[str, object],
) -> tuple[str, ...]:
    algorithm = contract.get("algorithm")
    if isinstance(algorithm, Mapping) and algorithm.get("id") == (
        US_BLOCK_LOCATION_RULE_ID
    ):
        return US_STACKED_POOL_BLOCK_LOCATION_OPERATOR_ORDER
    return US_STACKED_POOL_OPERATOR_ORDER


def _require_location_rule_arguments(args: argparse.Namespace) -> None:
    """Refuse location options that the requested rule does not use."""

    rule = _location_rule(args)
    seed = getattr(args, "location_seed", 0)
    clones = getattr(args, "location_clones", 1)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("--location-seed must be a non-negative integer.")
    if isinstance(clones, bool) or not isinstance(clones, int) or clones < 1:
        raise ValueError("--location-clones must be a positive integer.")
    block_options = {
        "--block-ladder": getattr(args, "block_ladder", None),
        "--block-ladder-sha256": getattr(args, "block_ladder_sha256", None),
        "--cps-asec-h5": getattr(args, "cps_asec_h5", None) or None,
        "--cps-asec-h5-sha256": getattr(args, "cps_asec_h5_sha256", None) or None,
    }
    if rule == US_LOCATION_RULE_LEGACY:
        if seed != 0 or clones != 1:
            raise ValueError(
                "--location-seed and --location-clones apply only to "
                "--location-rule block_v1; the legacy rule draws with the "
                "pinned model seed and one location per household."
            )
        given = [option for option, value in block_options.items() if value]
        if given:
            raise ValueError(
                f"{', '.join(given)} apply only to --location-rule block_v1."
            )
        return
    if rule != US_LOCATION_RULE_BLOCK_V1:
        raise ValueError(f"Unknown --location-rule {rule!r}.")
    if getattr(args, "legacy_two_spine", False):
        raise ValueError(
            "--location-rule block_v1 is a stacked-pipeline rule; "
            "--legacy-two-spine assigns no household geography."
        )
    if getattr(args, "config_authority", "constants") != "constants":
        raise ValueError(
            "--location-rule block_v1 cannot run under --config-authority "
            "constants_adapter: that authority equality-attests the packaged "
            "spec bundle, which certifies only the legacy geography contract."
        )
    if clones != 1:
        raise ValueError(
            "--location-rule block_v1 on the stacked pool admits exactly one "
            f"location per household (got --location-clones {clones}); these "
            "downstream checks fix one household row per source record: "
            + "; ".join(_STACKED_LOCATION_CLONE_BLOCKERS)
            + "."
        )
    _require_stacked_block_location_arguments(args)


def _require_stacked_block_location_arguments(args: argparse.Namespace) -> None:
    """Require the block_v1 authorities and refuse the unused PUMA ladder."""

    unused = [
        option
        for option, value in {
            "--puma-ladder": getattr(args, "puma_ladder", None),
            "--puma-ladder-sha256": getattr(args, "puma_ladder_sha256", None),
        }.items()
        if value is not None
    ]
    if unused:
        raise ValueError(
            f"{', '.join(unused)} are legacy-rule inputs; --location-rule "
            "block_v1 draws every household from --block-ladder."
        )
    required = {
        "--block-ladder": getattr(args, "block_ladder", None),
        "--block-ladder-sha256": getattr(args, "block_ladder_sha256", None),
        "--congressional-district-vintage-crosswalk": getattr(
            args, "congressional_district_vintage_crosswalk", None
        ),
        "--congressional-district-vintage-crosswalk-sha256": getattr(
            args, "congressional_district_vintage_crosswalk_sha256", None
        ),
    }
    missing = [option for option, value in required.items() if value is None]
    if missing:
        raise ValueError(
            "--location-rule block_v1 requires pinned household-location "
            f"authorities; missing {', '.join(missing)}."
        )
    if required["--congressional-district-vintage-crosswalk-sha256"] != (
        _STACKED_CD_CROSSWALK_SHA256
    ):
        raise ValueError(
            "--congressional-district-vintage-crosswalk-sha256 differs from the "
            "canonical US authority pin: got "
            f"{required['--congressional-district-vintage-crosswalk-sha256']}, "
            f"expected {_STACKED_CD_CROSSWALK_SHA256}."
        )
    paths, pins = _cps_asec_h5_arguments(args)
    if not paths:
        raise ValueError(
            "--location-rule block_v1 requires --cps-asec-h5 INCOME_YEAR=PATH "
            "for every ASEC source year (census_cps_{year}.h5): ASEC households "
            "draw within their CPS source county or state remainder."
        )
    if set(paths) != set(pins):
        raise ValueError(
            "--cps-asec-h5 and --cps-asec-h5-sha256 must name the same income "
            f"years; got {sorted(paths)} and {sorted(pins)}."
        )


def _require_stacked_geography_arguments(args: argparse.Namespace) -> None:
    """Require both authenticated geography authorities on the stacked route."""

    if _is_block_location(args):
        _require_location_rule_arguments(args)
        return
    required = {
        "--puma-ladder": getattr(args, "puma_ladder", None),
        "--puma-ladder-sha256": getattr(args, "puma_ladder_sha256", None),
        "--congressional-district-vintage-crosswalk": getattr(
            args, "congressional_district_vintage_crosswalk", None
        ),
        "--congressional-district-vintage-crosswalk-sha256": getattr(
            args, "congressional_district_vintage_crosswalk_sha256", None
        ),
    }
    missing = [option for option, value in required.items() if value is None]
    if missing:
        raise ValueError(
            "The stacked pipeline requires pinned household-geography "
            f"authorities; missing {', '.join(missing)}."
        )
    canonical_pins = {
        "--puma-ladder-sha256": _STACKED_PUMA_LADDER_SHA256,
        "--congressional-district-vintage-crosswalk-sha256": (
            _STACKED_CD_CROSSWALK_SHA256
        ),
    }
    for option, expected in canonical_pins.items():
        value = required[option]
        if value != expected:
            raise ValueError(
                f"{option} differs from the canonical US authority pin: "
                f"got {value}, expected {expected}."
            )


def _verify_inputs(
    args: argparse.Namespace,
    outputs: PoolBuildOutputs,
) -> tuple[dict[str, _VerifiedInput], AcsSourceManifest]:
    if not args.legacy_two_spine:
        _require_stacked_geography_arguments(args)
    source_paths = _configured_source_paths(args)
    _validate_checkpoint_path_layout(outputs, source_paths=source_paths)

    output_paths = {
        outputs.pool_h5.resolve(),
        outputs.manifest.resolve(),
        outputs.agreement_diagnostics.resolve(),
    }
    collisions = sorted(str(path) for path in source_paths if path in output_paths)
    if collisions:
        raise ValueError(f"Pool outputs must not overwrite inputs: {collisions}.")

    acs_source_manifest = load_acs_source_manifest()
    if args.acs_rent_h5_sha256 != ACS_2022_RENT_ARTIFACT_SHA256:
        raise ValueError(
            "ACS rent donor CLI pin differs from the canonical archived pin: "
            f"got {args.acs_rent_h5_sha256}, expected "
            f"{ACS_2022_RENT_ARTIFACT_SHA256}."
        )
    verified = {
        "asec_raw_stage": _verify_file(
            "ASEC raw-stage checkpoint",
            args.asec_raw_stage_h5,
            args.asec_raw_stage_h5_sha256,
        ),
        "acs_household": _verify_acs_file(
            "ACS household archive",
            args.acs_household_zip,
            args.acs_household_zip_sha256,
            acs_source_manifest.artifact("household"),
        ),
        "acs_person": _verify_acs_file(
            "ACS person archive",
            args.acs_person_zip,
            args.acs_person_zip_sha256,
            acs_source_manifest.artifact("person"),
        ),
        "acs_rent_donor": _verify_file(
            "ACS rent donor",
            args.acs_rent_h5,
            args.acs_rent_h5_sha256,
        ),
        "processed_puf": _verify_file(
            "processed PUF H5",
            args.puf_h5,
            args.puf_h5_sha256,
        ),
        "puf_source_year": _verify_file(
            "source-year PUF CSV",
            args.puf_source_year_csv,
            args.puf_source_year_csv_sha256,
        ),
        "ledger_facts": _verify_file(
            "Ledger consumer facts",
            args.ledger_facts,
            args.ledger_facts_sha256,
        ),
    }
    if not args.legacy_two_spine and _is_block_location(args):
        verified.update(_verify_block_location_inputs(args))
    elif not args.legacy_two_spine:
        verified.update(
            {
                _STACKED_PUMA_LADDER_INPUT_ROLE: _verify_file(
                    "US PUMA ladder",
                    args.puma_ladder,
                    args.puma_ladder_sha256,
                ),
                _STACKED_CD_CROSSWALK_INPUT_ROLE: _verify_file(
                    "congressional-district vintage crosswalk",
                    args.congressional_district_vintage_crosswalk,
                    args.congressional_district_vintage_crosswalk_sha256,
                ),
            }
        )
    return verified, acs_source_manifest


def _verify_block_location_inputs(
    args: argparse.Namespace,
) -> dict[str, _VerifiedInput]:
    """Authenticate the block_v1 location authorities against their pins."""

    cps_paths, cps_pins = _cps_asec_h5_arguments(args)
    verified = {
        _STACKED_BLOCK_LADDER_INPUT_ROLE: _verify_file(
            "US block location ladder",
            args.block_ladder,
            args.block_ladder_sha256,
        ),
        _STACKED_CD_CROSSWALK_INPUT_ROLE: _verify_file(
            "congressional-district vintage crosswalk",
            args.congressional_district_vintage_crosswalk,
            args.congressional_district_vintage_crosswalk_sha256,
        ),
    }
    for year in sorted(cps_paths):
        verified[_stacked_cps_asec_input_role(year)] = _verify_file(
            f"CPS ASEC {year} household geography H5",
            cps_paths[year],
            cps_pins[year],
        )
    return verified


def _block_location_source_paths(args: argparse.Namespace) -> set[Path]:
    cps_paths, _cps_pins = _cps_asec_h5_arguments(args)
    return {
        Path(args.block_ladder).resolve(),
        Path(args.congressional_district_vintage_crosswalk).resolve(),
        *(Path(path).resolve() for path in cps_paths.values()),
    }


def _configured_source_paths(args: argparse.Namespace) -> set[Path]:
    """Resolve immutable input locations without opening them."""

    paths = {
        Path(args.asec_raw_stage_h5).resolve(),
        Path(args.acs_household_zip).resolve(),
        Path(args.acs_person_zip).resolve(),
        Path(args.acs_rent_h5).resolve(),
        Path(args.puf_h5).resolve(),
        Path(args.puf_source_year_csv).resolve(),
        Path(args.ledger_facts).resolve(),
    }
    if not args.legacy_two_spine and _is_block_location(args):
        _require_stacked_geography_arguments(args)
        paths.update(_block_location_source_paths(args))
    elif not args.legacy_two_spine:
        _require_stacked_geography_arguments(args)
        paths.update(
            {
                Path(args.puma_ladder).resolve(),
                Path(args.congressional_district_vintage_crosswalk).resolve(),
            }
        )
    return paths


def _validate_checkpoint_path_layout(
    outputs: PoolBuildOutputs,
    *,
    source_paths: set[Path],
) -> None:
    """Reject only paths the checkpoint store can actually overwrite."""

    checkpoint_root = outputs.checkpoint_root.resolve()
    primary_qrf_root = (checkpoint_root / "primary-qrf").resolve()
    acs_transfer_root = (checkpoint_root / "acs-transfer").resolve()
    stage_files = {
        (checkpoint_root / filename).resolve()
        for filename in _POOL_STAGE_CHECKPOINT_FILENAMES.values()
    }
    stage_files.update(
        path.with_suffix(".manifest.json") for path in tuple(stage_files)
    )
    publication_paths = {
        outputs.pool_h5.resolve(),
        outputs.manifest.resolve(),
        outputs.agreement_diagnostics.resolve(),
    }

    def conflicts_with_checkpoint_store(path: Path) -> bool:
        if path == checkpoint_root or checkpoint_root.is_relative_to(path):
            return True
        if path == primary_qrf_root or path.is_relative_to(primary_qrf_root):
            return True
        if path == acs_transfer_root or path.is_relative_to(acs_transfer_root):
            return True
        return any(
            path == target or path.is_relative_to(target) for target in stage_files
        )

    publication_collisions = sorted(
        str(path) for path in publication_paths if conflicts_with_checkpoint_store(path)
    )
    if publication_collisions:
        raise ValueError(
            "Pool checkpoint paths collide with publication files: "
            f"{publication_collisions}."
        )
    source_collisions = sorted(
        str(path) for path in source_paths if conflicts_with_checkpoint_store(path)
    )
    if source_collisions:
        raise ValueError(
            f"Pool checkpoint paths must not overwrite inputs: {source_collisions}."
        )


def _load_mapped_acs(
    args: argparse.Namespace,
    *,
    acs_source_manifest: AcsSourceManifest,
) -> tuple[AcsNativeInputResult, dict[str, object]]:
    """Load the full verified ACS source, shared by fresh and resumed donors."""
    acs_source = AcsPumsSource(
        household_zip=args.acs_household_zip,
        person_zip=args.acs_person_zip,
        vintage=acs_source_manifest.vintage,
    )
    acs_frame, acs_build = build_acs_pums_unit_frame(acs_source)
    mapped_acs = map_acs_native_inputs(acs_frame)
    return mapped_acs, acs_build


def _load_acs_bedroom_donor(
    args: argparse.Namespace,
    *,
    acs_source_manifest: AcsSourceManifest,
) -> pd.DataFrame:
    """Rebuild the full donor on assembled resume, never from sampled rows."""
    mapped_acs, _acs_build = _load_mapped_acs(
        args, acs_source_manifest=acs_source_manifest
    )
    return prepare_acs_bedroom_donor(
        mapped_acs.frame, vintage=acs_source_manifest.vintage
    )


def _load_inputs(
    args: argparse.Namespace,
    *,
    acs_source_manifest: AcsSourceManifest,
) -> _LoadedInputs:
    puf_donor, donor_build = _load_puf_donor(args)
    asec, asec_raw_stage_checkpoint = load_asec_raw_stage_checkpoint(
        args.asec_raw_stage_h5
    )
    mapped_acs, acs_build = _load_mapped_acs(
        args, acs_source_manifest=acs_source_manifest
    )
    acs_bedroom_donor = prepare_acs_bedroom_donor(
        mapped_acs.frame, vintage=acs_source_manifest.vintage
    )
    acs_rent_donor = load_acs_2022_rent_donor(args.acs_rent_h5)
    return _LoadedInputs(
        asec=asec,
        acs=mapped_acs.frame,
        acs_rent_donor=acs_rent_donor,
        acs_bedroom_donor=acs_bedroom_donor,
        puf_donor=puf_donor,
        asec_raw_stage_checkpoint=asec_raw_stage_checkpoint,
        acs_build=acs_build,
        acs_native_inputs=mapped_acs.native_inputs,
        puf_donor_build=donor_build,
    )


def _load_puf_donor(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, object]]:
    donor_build: dict[str, object] = {}
    donor = load_puf_tax_unit_donor(
        args.puf_h5,
        args.puf_source_year_csv,
        donor_build_summary=donor_build,
        facts=load_ledger_consumer_artifact(args.ledger_facts).facts,
        build_year=POOL_TIME_PERIOD,
    )
    donor_build["tail_preflight"] = preflight_puf_capital_gains_tail(donor)[1]
    return donor, donor_build


def _loaded_input_receipts(loaded: _LoadedInputs) -> dict[str, object]:
    return {
        "asec_raw_stage_checkpoint": loaded.asec_raw_stage_checkpoint,
        "acs_pums_build": loaded.acs_build,
        "acs_native_inputs": loaded.acs_native_inputs,
        "puf_donor": {
            "rows": int(len(loaded.puf_donor)),
            "columns": sorted(str(column) for column in loaded.puf_donor.columns),
            "build_receipt": loaded.puf_donor_build,
        },
    }


def _validate_resumed_puf_donor(
    donor: pd.DataFrame,
    input_receipts: Mapping[str, object],
) -> None:
    receipt = input_receipts.get("puf_donor")
    if not isinstance(receipt, Mapping):
        raise ValueError("Resumed pool checkpoint has no PUF donor receipt.")
    observed = {
        "rows": int(len(donor)),
        "columns": sorted(str(column) for column in donor.columns),
    }
    expected = {
        "rows": receipt.get("rows"),
        "columns": receipt.get("columns"),
    }
    if observed != expected:
        raise ValueError(
            "Resumed pool PUF donor schema changed despite matching input pins: "
            f"got {observed}, expected {expected}."
        )


def _primary_qrf_manifest_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / PRIMARY_QRF_MANIFEST_FILENAME


def _primary_qrf_input_binding_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / _PRIMARY_QRF_INPUT_BINDING_FILENAME


def _checkpoint_input_binding(
    verified_inputs: Mapping[str, _VerifiedInput],
) -> dict[str, object]:
    return {
        "artifact_kind": "populace_us_multispine_primary_qrf_input_binding",
        "schema_version": _PRIMARY_QRF_INPUT_BINDING_SCHEMA_VERSION,
        "period": POOL_TIME_PERIOD,
        "seed": POOL_RANDOM_SEED,
        "n_estimators": _PRIMARY_QRF_N_ESTIMATORS,
        "inputs": {
            role: {
                "sha256": pin.actual_sha256,
                "size_bytes": pin.size_bytes,
            }
            for role, pin in verified_inputs.items()
        },
    }


def _policyengine_us_version() -> str:
    try:
        return version("policyengine-us")
    except PackageNotFoundError:
        return "not-installed"


def _pool_checkpoint_base_identity(
    verified_inputs: Mapping[str, _VerifiedInput],
    *,
    policyengine_us_version: str | None = None,
    materializer_version: int | None = None,
) -> dict[str, object]:
    """Return every input and semantic surface that determines cached stages."""

    resolved_materializer_version = (
        POOL_STAGE_CHECKPOINT_MATERIALIZER_VERSION
        if materializer_version is None
        else materializer_version
    )

    return {
        "artifact_kind": "populace_us_multispine_pool_checkpoint_identity",
        "schema_version": POOL_STAGE_CHECKPOINT_SCHEMA_VERSION,
        "materializer_version": resolved_materializer_version,
        "period": POOL_TIME_PERIOD,
        "seed": POOL_RANDOM_SEED,
        "policyengine_us_version": (
            policyengine_us_version
            if policyengine_us_version is not None
            else _policyengine_us_version()
        ),
        "inputs": {
            role: {
                "sha256": pin.actual_sha256,
                "size_bytes": pin.size_bytes,
            }
            for role, pin in sorted(verified_inputs.items())
        },
        "pool_code": {
            "spine_integer_contract": _SPINE_INTEGER_CONTRACT,
            "acs_bedroom_contract": acs_bedroom_contract_identity(),
            "operator_order": list(POOL_OPERATOR_ORDER),
            "household_mass_shares": dict(POOL_HOUSEHOLD_MASS_SHARES),
            "pre_clone_source_operator_order": list(
                POOL_PRE_CLONE_SOURCE_OPERATOR_ORDER
            ),
            "post_clone_source_operator_order": list(
                POOL_POST_CLONE_SOURCE_OPERATOR_ORDER
            ),
            "late_producer_schedule": _json_ready(us_late_producer_schedule_receipt()),
            "derive_operator_order": list(POOL_DERIVE_OPERATOR_ORDER),
            "primary_qrf_target_order": list(PRIMARY_QRF_TARGET_ORDER),
            "transfer_target_families": _json_ready(pool_transfer_target_families()),
            "take_up_contract": take_up_contract_identity(),
            "puf_capital_gains_tail_manifest_schema_version": (
                PUF_CAPITAL_GAINS_TAIL_MANIFEST_SCHEMA_VERSION
            ),
            "puf_capital_gains_tail_support_contract": (
                puf_capital_gains_tail_support_contract_identity()
            ),
            "primary_qrf_n_estimators": _PRIMARY_QRF_N_ESTIMATORS,
            "acs_transfer_n_estimators": _ACS_TRANSFER_N_ESTIMATORS,
            "acs_transfer_max_targets_per_fit": (
                DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT
            ),
            "simulation_household_batch_size": (POOL_SIMULATION_HOUSEHOLD_BATCH_SIZE),
        },
    }


def _legacy_pool_checkpoint_base_identity(
    verified_inputs: Mapping[str, _VerifiedInput],
    *,
    policyengine_us_version: str | None = None,
) -> dict[str, object]:
    """Return the retiring pipeline identity without stacked-only DAG state."""

    identity = _pool_checkpoint_base_identity(
        verified_inputs,
        policyengine_us_version=policyengine_us_version,
        materializer_version=US_LEGACY_MULTISPINE_POOL_CHECKPOINT_MATERIALIZER_VERSION,
    )
    pool_code = dict(identity["pool_code"])
    del pool_code["late_producer_schedule"]
    return {**identity, "pool_code": pool_code}


def _stacked_rung(sample_fraction: float) -> str:
    try:
        return _STACKED_SAMPLE_RUNG_TOKENS[float(sample_fraction)]
    except KeyError as exc:
        raise ValueError(
            "Stacked sample_fraction must be one standard rung: "
            "0.01, 0.04, 0.10, 0.25, or 1.0."
        ) from exc


def _verified_input_pins_payload(
    verified_inputs: Mapping[str, _VerifiedInput],
) -> dict[str, dict[str, object]]:
    return {
        role: {
            "sha256": pin.actual_sha256,
            "size_bytes": pin.size_bytes,
        }
        for role, pin in sorted(verified_inputs.items())
    }


def _input_pins_digest(
    verified_inputs: Mapping[str, _VerifiedInput],
) -> str:
    return hashlib.sha256(
        _canonical_json_bytes(_verified_input_pins_payload(verified_inputs))
    ).hexdigest()


def _configured_input_pins_digest(args: argparse.Namespace) -> str:
    payload = {
        "acs_household": args.acs_household_zip_sha256,
        "acs_person": args.acs_person_zip_sha256,
        "acs_rent_donor": args.acs_rent_h5_sha256,
        "asec_raw_stage": args.asec_raw_stage_h5_sha256,
        "processed_puf": args.puf_h5_sha256,
        "puf_source_year": args.puf_source_year_csv_sha256,
        "ledger_facts": args.ledger_facts_sha256,
    }
    if not args.legacy_two_spine and _is_block_location(args):
        _require_stacked_geography_arguments(args)
        _cps_paths, cps_pins = _cps_asec_h5_arguments(args)
        payload.update(
            {
                _STACKED_BLOCK_LADDER_INPUT_ROLE: args.block_ladder_sha256,
                _STACKED_CD_CROSSWALK_INPUT_ROLE: (
                    args.congressional_district_vintage_crosswalk_sha256
                ),
                **{
                    _stacked_cps_asec_input_role(year): sha256
                    for year, sha256 in sorted(cps_pins.items())
                },
            }
        )
    elif not args.legacy_two_spine:
        _require_stacked_geography_arguments(args)
        payload.update(
            {
                _STACKED_PUMA_LADDER_INPUT_ROLE: args.puma_ladder_sha256,
                _STACKED_CD_CROSSWALK_INPUT_ROLE: (
                    args.congressional_district_vintage_crosswalk_sha256
                ),
            }
        )
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _assert_stacked_geography_verified_inputs(
    verified_inputs: Mapping[str, _VerifiedInput],
    *,
    geography_contract: Mapping[str, object] | None = None,
) -> None:
    if geography_contract is not None and _is_block_location_contract(
        geography_contract
    ):
        _assert_block_location_verified_inputs(verified_inputs, geography_contract)
        return
    expected = {
        _STACKED_PUMA_LADDER_INPUT_ROLE: _STACKED_PUMA_LADDER_SHA256,
        _STACKED_CD_CROSSWALK_INPUT_ROLE: _STACKED_CD_CROSSWALK_SHA256,
    }
    for role, canonical_sha256 in expected.items():
        pin = verified_inputs.get(role)
        if pin is None:
            raise ValueError(
                f"Stacked checkpoint identity requires verified input role {role!r}."
            )
        if (
            pin.expected_sha256 != canonical_sha256
            or pin.actual_sha256 != canonical_sha256
        ):
            raise ValueError(
                f"Stacked verified input {role!r} differs from its canonical "
                f"SHA-256 {canonical_sha256}."
            )


def _is_block_location_contract(contract: Mapping[str, object]) -> bool:
    algorithm = contract.get("algorithm")
    return isinstance(algorithm, Mapping) and (
        algorithm.get("id") == US_BLOCK_LOCATION_RULE_ID
    )


def _assert_block_location_verified_inputs(
    verified_inputs: Mapping[str, _VerifiedInput],
    contract: Mapping[str, object],
) -> None:
    """Every block_v1 authority must be a verified input with its pinned bytes."""

    authorities = contract.get("authorities")
    if not isinstance(authorities, Mapping) or not authorities:
        raise ValueError("Block-location contract has no authorities.")
    if verified_inputs.get(_STACKED_PUMA_LADDER_INPUT_ROLE) is not None:
        raise ValueError(
            "A block-location identity must not also bind the legacy PUMA ladder."
        )
    for role, authority in sorted(authorities.items()):
        pin = verified_inputs.get(role)
        if pin is None:
            raise ValueError(
                f"Stacked checkpoint identity requires verified input role {role!r}."
            )
        sha256 = authority.get("sha256") if isinstance(authority, Mapping) else None
        if pin.expected_sha256 != sha256 or pin.actual_sha256 != sha256:
            raise ValueError(
                f"Stacked verified input {role!r} differs from its "
                f"block-location authority SHA-256 {sha256}."
            )
    crosswalk = verified_inputs[_STACKED_CD_CROSSWALK_INPUT_ROLE]
    if crosswalk.actual_sha256 != _STACKED_CD_CROSSWALK_SHA256:
        raise ValueError(
            f"Stacked verified input {_STACKED_CD_CROSSWALK_INPUT_ROLE!r} differs "
            f"from its canonical SHA-256 {_STACKED_CD_CROSSWALK_SHA256}."
        )


def _stacked_checkpoint_base_identity(
    verified_inputs: Mapping[str, _VerifiedInput],
    *,
    stack_receipt: Mapping[str, object],
    sample_fraction: float,
    sample_seed: int,
    clone_attachment_fraction: float,
    clone_attachment_seed: int,
    policyengine_us_version: str | None = None,
    geography_contract: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Bind #599/#608 caches to the live stack and both scale controls.

    ``geography_contract`` defaults to the legacy geography contract; a
    ``block_v1`` run passes its block-location contract, which also selects
    the block-location operator order.
    """

    geography = (
        _stacked_geography_assignment_contract()
        if geography_contract is None
        else _json_ready(dict(geography_contract))
    )
    # The empty mapping is reserved for the pure static-component oracle.
    # Every configured/runtime identity carries verified inputs.
    if verified_inputs:
        _assert_stacked_geography_verified_inputs(
            verified_inputs,
            geography_contract=geography_contract,
        )
    fraction_token = _stacked_rung(sample_fraction)
    if isinstance(sample_seed, bool) or sample_seed < 0:
        raise ValueError("sample_seed must be a non-negative integer.")
    if isinstance(clone_attachment_seed, bool) or clone_attachment_seed < 0:
        raise ValueError("clone_attachment_seed must be a non-negative integer.")
    stack = _json_ready(stack_receipt)
    if not isinstance(stack, dict):  # pragma: no cover - fixed mapping
        raise TypeError("Stack receipt must normalize to an object.")
    if stack.get("sample_fraction") != float(sample_fraction):
        raise ValueError("Live stack receipt does not match sample_fraction.")
    if stack.get("sample_seed") != sample_seed:
        raise ValueError("Live stack receipt does not match sample_seed.")
    return {
        **stacked_checkpoint_artifact_protocol_identity(),
        "period": POOL_TIME_PERIOD,
        "model_seed": POOL_RANDOM_SEED,
        "policyengine_us_version": (
            policyengine_us_version
            if policyengine_us_version is not None
            else _policyengine_us_version()
        ),
        "inputs": _verified_input_pins_payload(verified_inputs),
        "sampling": {
            "sample_fraction": float(sample_fraction),
            "fraction_token": fraction_token,
            "sample_seed": sample_seed,
            "stack_manifest_sha256": hashlib.sha256(
                _canonical_json_bytes(stack)
            ).hexdigest(),
            "stack_manifest": stack,
        },
        "clone_attachment": {
            "fraction": float(clone_attachment_fraction),
            "seed": clone_attachment_seed,
        },
        "geography_assignment": geography,
        "stacked_authority": stacked_spine_authority_receipt(),
        "pool_code": {
            "acs_bedroom_contract": acs_bedroom_contract_identity(),
            "operator_order": list(_stacked_operator_order_for_contract(geography)),
            "pre_clone_source_operator_order": list(
                POOL_PRE_CLONE_SOURCE_OPERATOR_ORDER
            ),
            "gap_fill_producer_schedule": (
                stacked_gap_fill_producer_schedule_receipt()
            ),
            "post_clone_source_operator_order": list(
                POOL_POST_CLONE_SOURCE_OPERATOR_ORDER
            ),
            "late_producer_schedule": _json_ready(us_late_producer_schedule_receipt()),
            "late_producer_resource_semantics": (
                stacked_late_producer_resource_semantics_receipt(
                    clone_attachment_fraction=clone_attachment_fraction,
                    clone_attachment_seed=clone_attachment_seed,
                    primary_seed=POOL_RANDOM_SEED,
                    primary_n_estimators=_PRIMARY_QRF_N_ESTIMATORS,
                    transfer_seed=POOL_RANDOM_SEED,
                    transfer_n_estimators=_ACS_TRANSFER_N_ESTIMATORS,
                    transfer_max_targets_per_fit=(
                        DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT
                    ),
                )
            ),
            "derive_operator_order": list(POOL_DERIVE_OPERATOR_ORDER),
            "remaining_stage_input_manifest": (
                pool_remaining_stage_input_manifest_receipt()
            ),
            "primary_qrf_target_order": list(PRIMARY_QRF_TARGET_ORDER),
            "primary_qrf_checkpoint_schema_version": (
                PRIMARY_QRF_CHECKPOINT_SCHEMA_VERSION
            ),
            "acs_pums_earnings_universe_contract": (
                acs_pums_earnings_universe_contract_identity()
            ),
            "us_qbi_reconciliation_contract": (
                us_qbi_reconciliation_contract_identity()
            ),
            "take_up_contract": take_up_contract_identity(),
            "puf_capital_gains_tail_manifest_schema_version": (
                PUF_CAPITAL_GAINS_TAIL_MANIFEST_SCHEMA_VERSION
            ),
            "puf_capital_gains_tail_support_contract": (
                puf_capital_gains_tail_support_contract_identity()
            ),
            "primary_qrf_n_estimators": _PRIMARY_QRF_N_ESTIMATORS,
            "acs_transfer_n_estimators": _ACS_TRANSFER_N_ESTIMATORS,
            "acs_transfer_max_targets_per_fit": (
                DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT
            ),
            "simulation_household_batch_size": (POOL_SIMULATION_HOUSEHOLD_BATCH_SIZE),
        },
    }


def _configured_stacked_identity(args: argparse.Namespace) -> dict[str, object]:
    """Identity available before input verification for terminal error rows."""

    fraction_token = _stacked_rung(args.sample_fraction)
    return {
        "artifact_kind": "populace_us_stacked_pool_configured_identity",
        "schema_version": 1,
        "pipeline": _STACKED_PIPELINE,
        "period": POOL_TIME_PERIOD,
        "expected_input_pins_digest": _configured_input_pins_digest(args),
        "sample_fraction": float(args.sample_fraction),
        "fraction_token": fraction_token,
        "sample_seed": args.sample_seed,
        "clone_attachment_fraction": float(args.clone_attachment_fraction),
        "clone_attachment_seed": args.clone_attachment_seed,
        "geography_assignment": _stacked_location_contract_for_args(args),
        "stacked_authority": stacked_spine_authority_receipt(),
    }


def _stacked_checkpoint_root(
    outputs: PoolBuildOutputs,
    configured_identity: Mapping[str, object],
) -> Path:
    """Route one configured build to its non-mixing discovery namespace."""

    configured_digest = hashlib.sha256(
        _canonical_json_bytes(configured_identity)
    ).hexdigest()
    return outputs.checkpoint_root / "stacked" / configured_digest


def _discover_stacked_checkpoint_identity(
    checkpoint_root: Path,
    *,
    verified_inputs: Mapping[str, _VerifiedInput],
    sample_fraction: float,
    sample_seed: int,
    clone_attachment_fraction: float,
    clone_attachment_seed: int,
    geography_contract: Mapping[str, object] | None = None,
) -> dict[str, object] | None:
    """Recover a current live-stack identity before loading survey sources.

    The configured namespace binds all pins and scale controls available before
    assembly.  A stage manifest inside it supplies the realized stack receipt;
    this function recomputes the complete identity from that receipt and accepts
    it only when every current code, input, authority, and sampling field agrees.
    The regular checkpoint loader subsequently authenticates the sidecar, H5,
    frame metadata, and receipt bytes before any stage is resumed.
    """

    root = Path(checkpoint_root)
    for stage in reversed(POOL_CHECKPOINT_STAGE_ORDER):
        checkpoint_path = root / _POOL_STAGE_CHECKPOINT_FILENAMES[stage]
        manifest_path = checkpoint_path.with_suffix(".manifest.json")
        if not manifest_path.is_file():
            continue
        try:
            manifest = _read_json_object(manifest_path)
            if (
                manifest.get("artifact_kind")
                != _POOL_STAGE_CHECKPOINT_MANIFEST_ARTIFACT_KIND
                or manifest.get("schema_version")
                != POOL_STAGE_CHECKPOINT_SCHEMA_VERSION
                or manifest.get("materializer_version")
                != POOL_STAGE_CHECKPOINT_MATERIALIZER_VERSION
                or manifest.get("stage") != stage
            ):
                raise ValueError("unsupported checkpoint manifest binding")
            stage_identity = manifest.get("identity")
            if not isinstance(stage_identity, Mapping):
                raise ValueError("checkpoint manifest identity is not an object")
            if stage_identity.get("stage") != stage or stage_identity.get(
                "stage_index"
            ) != POOL_CHECKPOINT_STAGE_ORDER.index(stage):
                raise ValueError("checkpoint manifest stage identity changed")
            sampling = stage_identity.get("sampling")
            if not isinstance(sampling, Mapping):
                raise ValueError("checkpoint identity has no sampling object")
            stack_manifest = sampling.get("stack_manifest")
            if not isinstance(stack_manifest, Mapping):
                raise ValueError("checkpoint identity has no stack manifest")
            expected = _stacked_checkpoint_base_identity(
                verified_inputs,
                stack_receipt=stack_manifest,
                sample_fraction=sample_fraction,
                sample_seed=sample_seed,
                clone_attachment_fraction=clone_attachment_fraction,
                clone_attachment_seed=clone_attachment_seed,
                geography_contract=geography_contract,
            )
            if stage_identity != _pool_checkpoint_stage_identity(expected, stage):
                raise ValueError("checkpoint base identity is stale")
            return expected
        except Exception as error:
            print(
                f"Ignored stacked checkpoint discovery manifest {manifest_path}: "
                f"{type(error).__name__}: {error}."
            )
    return None


def _crosswalk_target_congressional_districts(
    crosswalk: pd.DataFrame,
) -> tuple[int, ...]:
    """Return the authenticated crosswalk's sorted 119th-Congress universe."""

    column = "target_geography_id"
    if column not in crosswalk:
        raise ValueError(
            "Congressional-district vintage crosswalk has no target_geography_id."
        )
    target = crosswalk[column].astype(str)
    prefix = CURRENT_CONGRESSIONAL_DISTRICT_PREFIX
    if not target.str.startswith(prefix, na=False).all():
        raise ValueError(
            "Congressional-district vintage crosswalk contains a non-current "
            "target geography prefix."
        )
    suffix = target.str.removeprefix(prefix)
    if not suffix.str.fullmatch(r"[0-9]{4}").all():
        raise ValueError(
            "Congressional-district vintage crosswalk target geoids must have "
            "four-digit state-plus-district suffixes."
        )
    districts = tuple(sorted(int(value) for value in suffix.unique()))
    if not districts or districts[0] <= 0:
        raise ValueError(
            "Congressional-district vintage crosswalk has no positive targets."
        )
    return districts


def _target_congressional_district_universe_receipt(
    districts: tuple[int, ...],
) -> dict[str, object]:
    return {
        "district_count": len(districts),
        "geoids_sha256": hashlib.sha256(
            _canonical_json_bytes(list(districts))
        ).hexdigest(),
    }


def _ordered_household_id_receipt(household: pd.DataFrame) -> dict[str, object]:
    column = "household_id"
    if column not in household:
        raise ValueError(
            "Stacked geography assignment requires ordered household_id values."
        )
    numeric = pd.to_numeric(household[column], errors="coerce").to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )
    valid = np.isfinite(numeric) & (numeric == np.floor(numeric))
    if not valid.all():
        raise ValueError(
            "Stacked geography assignment household_id values must be integral."
        )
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


def _ordered_household_geography_receipt(
    household: pd.DataFrame,
) -> dict[str, object]:
    """Digest ordered native IDs and every assigned launch-geography value."""

    id_column = "household_id"
    columns = (
        id_column,
        "puma",
        CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
        "county_fips",
    )
    missing = [column for column in columns if column not in household]
    if missing:
        raise ValueError(
            "Stacked geography output digest is missing household column(s): "
            f"{missing}."
        )

    household_ids = pd.to_numeric(household[id_column], errors="coerce").to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )
    valid_ids = np.isfinite(household_ids) & (household_ids == np.floor(household_ids))
    if not valid_ids.all():
        raise ValueError("Stacked geography output household IDs must be integral.")

    def fixed_width_values(column: str, width: int) -> np.ndarray:
        text = household[column].astype(str)
        if not text.str.fullmatch(rf"[0-9]{{{width}}}").all():
            raise ValueError(
                f"Stacked geography output {column!r} must contain exactly "
                f"{width}-digit codes."
            )
        return text.astype(np.int64).to_numpy(dtype="<i8", copy=False)

    arrays = (
        household_ids.astype("<i8", copy=False),
        fixed_width_values("puma", 7),
        _assigned_congressional_district_values(
            household,
            boundary="stacked geography output digest",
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


def _assigned_congressional_district_values(
    household: pd.DataFrame,
    *,
    boundary: str,
) -> np.ndarray:
    if CONGRESSIONAL_DISTRICT_GEOID_COLUMN not in household:
        raise ValueError(
            f"{boundary}: household table has no "
            f"{CONGRESSIONAL_DISTRICT_GEOID_COLUMN!r}."
        )
    numeric = pd.to_numeric(
        household[CONGRESSIONAL_DISTRICT_GEOID_COLUMN],
        errors="coerce",
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    valid = np.isfinite(numeric) & (numeric > 0) & (numeric == np.floor(numeric))
    if not valid.all():
        raise ValueError(
            f"{boundary}: every household must carry a positive integral "
            f"{CONGRESSIONAL_DISTRICT_GEOID_COLUMN}."
        )
    return numeric.astype(np.int64)


def _validate_stacked_geography_assignment_receipt(
    frame: Frame,
    receipt: Mapping[str, object],
    *,
    target_districts: tuple[int, ...],
    boundary: str,
    require_exact_assembled_rows: bool,
    configured_contract: Mapping[str, object] | None = None,
    location_ladder: UsLocationLadder | None = None,
) -> None:
    """Bind a live assembled-or-later Frame to its assignment receipt.

    The expected contract is selected by the receipt's algorithm id (legacy
    by default).  A ``block_v1`` receipt is accepted only when the run's
    ``configured_contract`` is that same block-location contract, and a
    block-location configured run refuses a legacy receipt.
    """

    if (
        receipt.get("artifact_kind")
        != ("populace_us_stacked_household_geography_assignment")
        or receipt.get("schema_version") != 1
    ):
        raise ValueError(f"{boundary}: geography assignment receipt is unsupported.")
    receipt_contract = receipt.get("contract")
    block_receipt = isinstance(
        receipt_contract, Mapping
    ) and _is_block_location_contract(receipt_contract)
    block_configured = isinstance(
        configured_contract, Mapping
    ) and _is_block_location_contract(configured_contract)
    if block_receipt or block_configured:
        if not (
            block_receipt
            and block_configured
            and _json_ready(receipt_contract) == _json_ready(configured_contract)
        ):
            raise ValueError(
                f"{boundary}: geography assignment contract differs from the "
                "configured location rule."
            )
        _validate_stacked_block_location_receipt(
            frame,
            receipt,
            target_districts=target_districts,
            boundary=boundary,
            require_exact_assembled_rows=require_exact_assembled_rows,
            location_ladder=location_ladder,
        )
        return
    expected_contract = _stacked_geography_assignment_contract()
    if _json_ready(receipt.get("contract")) != _json_ready(expected_contract):
        raise ValueError(f"{boundary}: geography assignment contract changed.")
    expected_universe = _target_congressional_district_universe_receipt(
        target_districts
    )
    if receipt.get("target_universe") != expected_universe:
        raise ValueError(f"{boundary}: congressional-district target universe changed.")
    output = receipt.get("output")
    if not isinstance(output, Mapping):
        raise ValueError(f"{boundary}: geography assignment output is missing.")
    assigned_rows = output.get("household_rows")
    if (
        isinstance(assigned_rows, bool)
        or not isinstance(assigned_rows, int)
        or assigned_rows < 1
    ):
        raise ValueError(
            f"{boundary}: geography assignment household row count is invalid."
        )

    household = frame.table("household")
    if len(household) < assigned_rows or (
        require_exact_assembled_rows and len(household) != assigned_rows
    ):
        raise ValueError(
            f"{boundary}: live household rows do not match the assembled "
            "geography assignment."
        )
    native_household = household
    clone_column = support_clone_index_column("household")
    if clone_column in household:
        clone_index = pd.to_numeric(household[clone_column], errors="coerce")
        native_household = household.loc[clone_index.eq(0)]
    expected_order = receipt.get("pre_assignment_household_order")
    if len(
        native_household
    ) != assigned_rows or expected_order != _ordered_household_id_receipt(
        native_household
    ):
        raise ValueError(
            f"{boundary}: ordered native household IDs differ from the seeded "
            "geography assignment receipt."
        )
    if receipt.get("assigned_household_geography") != (
        _ordered_household_geography_receipt(native_household)
    ):
        raise ValueError(
            f"{boundary}: ordered native household geography differs from the "
            "assignment output receipt."
        )
    values = _assigned_congressional_district_values(
        household,
        boundary=boundary,
    )
    target = np.asarray(target_districts, dtype=np.int64)
    outside = ~np.isin(values, target)
    if outside.any():
        raise ValueError(
            f"{boundary}: household congressional-district values fall outside "
            f"the authenticated 119th-Congress crosswalk target universe: "
            f"{sorted(set(values[outside].tolist()))[:5]}."
        )
    if require_exact_assembled_rows:
        expected_output = {
            "household_rows": len(household),
            "positive_congressional_district_rows": len(values),
            "unique_congressional_district_values": int(len(np.unique(values))),
        }
        if output != expected_output:
            raise ValueError(
                f"{boundary}: assembled geography assignment counts changed."
            )

    summary = receipt.get("summary")
    if (
        not isinstance(summary, Mapping)
        or summary.get("applied") is not True
        or summary.get("household_rows") != assigned_rows
    ):
        raise ValueError(f"{boundary}: geography assignment summary is invalid.")
    gate_receipt = receipt.get("gate")
    gates = gate_receipt.get("gates") if isinstance(gate_receipt, Mapping) else None
    puma_gate = gates.get("us_puma_ladder") if isinstance(gates, Mapping) else None
    if (
        not isinstance(gate_receipt, Mapping)
        or not isinstance(puma_gate, Mapping)
        or not _location_verdicts_admitted(
            gate_receipt.get("passed"), (puma_gate.get("passed"),)
        )
    ):
        raise ValueError(f"{boundary}: PUMA-ladder gate receipt did not pass.")
    if require_exact_assembled_rows:
        live_gate = GateReport(
            (
                us_puma_ladder_gate(
                    household,
                    frame.weights_for("household").values,
                    assign_tract=False,
                ),
            )
        ).to_manifest()
        if gate_receipt != live_gate:
            raise ValueError(
                f"{boundary}: PUMA-ladder gate receipt changed from live output."
            )

    provenance_columns = (
        support_source_id_column("household"),
        support_clone_index_column("household"),
    )
    geography_columns = (
        "puma",
        CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
        "county_fips",
    )
    if all(column in household for column in (*provenance_columns, *geography_columns)):
        source_column, _clone_column = provenance_columns
        grouped = household.groupby(
            source_column,
            sort=False,
            dropna=False,
        )
        for column in geography_columns:
            incoherent = grouped[column].nunique(dropna=False) > 1
            if bool(incoherent.any()):
                raise ValueError(
                    f"{boundary}: cloned household support rows disagree on "
                    f"assigned geography column {column!r}."
                )


def _assign_stacked_household_geography(
    frame: Frame,
    *,
    ladder: UsPumaLadder,
    crosswalk: pd.DataFrame,
) -> tuple[Frame, dict[str, object], tuple[int, ...]]:
    """Apply the pinned geography operator after legal source assembly."""

    target_districts = _crosswalk_target_congressional_districts(crosswalk)
    ladder_districts = tuple(
        sorted(int(value) for value in np.unique(ladder.cd_overlap_cd).tolist())
    )
    if ladder_districts != target_districts:
        raise ValueError(
            "US PUMA ladder congressional-district universe differs from the "
            "authenticated vintage-crosswalk target universe."
        )
    pre_assignment_order = _ordered_household_id_receipt(frame.table("household"))
    assigned = with_household_us_puma_ladder(
        frame,
        ladder,
        seed=POOL_RANDOM_SEED,
        assign_tract=False,
        expected_congressional_district_vintage=(
            CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
        ),
    )
    household = assigned.table("household")
    values = _assigned_congressional_district_values(
        household,
        boundary="stacked post-assembly geography assignment",
    )
    # The pool's location stage (microcosm#1585 item 11): a failure stops the
    # build here.
    gate = pool_check_verdicts(
        run_stage(
            "pool.location",
            household=household,
            household_weights=assigned.weights_for("household").values,
        )
    )["us_pool_puma_ladder"]
    receipt = {
        "artifact_kind": "populace_us_stacked_household_geography_assignment",
        "schema_version": 1,
        "contract": _stacked_geography_assignment_contract(),
        "pre_assignment_household_order": pre_assignment_order,
        "assigned_household_geography": _ordered_household_geography_receipt(household),
        "target_universe": _target_congressional_district_universe_receipt(
            target_districts
        ),
        "output": {
            "household_rows": len(household),
            "positive_congressional_district_rows": len(values),
            "unique_congressional_district_values": int(len(np.unique(values))),
        },
        "summary": us_puma_ladder_assignment_summary(
            household,
            ladder,
            weight_values=assigned.weights_for("household").values,
            assign_tract=False,
        ),
        "gate": GateReport((gate,)).to_manifest(),
    }
    _validate_stacked_geography_assignment_receipt(
        assigned,
        receipt,
        target_districts=target_districts,
        boundary="stacked post-assembly geography assignment",
        require_exact_assembled_rows=True,
    )
    return assigned, receipt, target_districts


def _expected_block_location_contract_from(
    contract: Mapping[str, object],
) -> dict[str, object]:
    """Rebuild the canonical block_v1 contract from a receipt's variable fields."""

    seed = contract.get("seed")
    algorithm = contract.get("algorithm")
    authorities = contract.get("authorities")
    if (
        not isinstance(seed, Mapping)
        or not isinstance(algorithm, Mapping)
        or not isinstance(authorities, Mapping)
    ):
        raise ValueError("block-location contract is malformed.")
    block = authorities.get(_STACKED_BLOCK_LADDER_INPUT_ROLE)
    crosswalk = authorities.get(_STACKED_CD_CROSSWALK_INPUT_ROLE)
    if not isinstance(block, Mapping) or not isinstance(crosswalk, Mapping):
        raise ValueError("block-location contract authorities are incomplete.")
    cps_asec_sha256: dict[int, str] = {}
    for role, authority in authorities.items():
        if not str(role).startswith(_STACKED_CPS_ASEC_INPUT_ROLE_PREFIX):
            continue
        year = authority.get("income_year") if isinstance(authority, Mapping) else None
        if (
            isinstance(year, bool)
            or not isinstance(year, int)
            or role != _stacked_cps_asec_input_role(year)
        ):
            raise ValueError(
                f"block-location CPS ASEC authority {role!r} is malformed."
            )
        cps_asec_sha256[year] = str(authority.get("sha256"))
    value = seed.get("value")
    clones = algorithm.get("clones")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("block-location seed must be a non-negative integer.")
    if isinstance(clones, bool) or clones != 1:
        raise ValueError(
            f"block-location contract binds {clones!r} location clones; the "
            "stacked pool admits exactly one."
        )
    return _stacked_block_location_contract(
        value,
        clones,
        str(block.get("sha256")),
        cps_asec_sha256=cps_asec_sha256,
        crosswalk_sha256=str(crosswalk.get("sha256")),
    )


def _block_location_summary(
    household: pd.DataFrame,
    record: Mapping[str, object],
) -> dict[str, object]:
    return {
        "applied": True,
        "location_rule": US_LOCATION_RULE_BLOCK_V1,
        "household_rows": len(household),
        "source_geography_households": _json_ready(
            record.get("source_geography_households")
        ),
        "unique_values": {
            column: int(household[column].astype(str).nunique(dropna=False))
            for column in (
                "block_geoid",
                "tract_geoid",
                "county_fips",
                "puma",
                CONGRESSIONAL_DISTRICT_GEOID_COLUMN,
            )
        },
    }


def _block_location_gate_report(
    household: pd.DataFrame,
    weights: np.ndarray,
    ladder: UsLocationLadder,
) -> GateReport:
    """The block draw's location stage: its block check, then the PUMA
    ladder's on the located households. A failure stops the build here."""

    verdicts = pool_check_verdicts(
        run_stage(
            "pool.location",
            household=household,
            location_ladder=ladder,
            household_weights=weights,
        )
    )
    return GateReport(
        (verdicts["us_pool_block_location"], verdicts["us_pool_puma_ladder"])
    )


def _validate_stacked_block_location_receipt(
    frame: Frame,
    receipt: Mapping[str, object],
    *,
    target_districts: tuple[int, ...],
    boundary: str,
    require_exact_assembled_rows: bool,
    location_ladder: UsLocationLadder | None,
) -> None:
    """Bind a live Frame to its ``block_v1`` household-location receipt."""

    contract = receipt.get("contract")
    if not isinstance(contract, Mapping):
        raise ValueError(f"{boundary}: geography assignment contract changed.")
    try:
        expected_contract = _expected_block_location_contract_from(contract)
    except ValueError as error:
        raise ValueError(f"{boundary}: {error}") from error
    if _json_ready(contract) != _json_ready(expected_contract):
        raise ValueError(f"{boundary}: geography assignment contract changed.")
    if receipt.get("target_universe") != (
        _target_congressional_district_universe_receipt(target_districts)
    ):
        raise ValueError(f"{boundary}: congressional-district target universe changed.")
    output = receipt.get("output")
    if not isinstance(output, Mapping):
        raise ValueError(f"{boundary}: geography assignment output is missing.")
    assigned_rows = output.get("household_rows")
    if (
        isinstance(assigned_rows, bool)
        or not isinstance(assigned_rows, int)
        or assigned_rows < 1
    ):
        raise ValueError(
            f"{boundary}: geography assignment household row count is invalid."
        )
    household = frame.table("household")
    if len(household) < assigned_rows or (
        require_exact_assembled_rows and len(household) != assigned_rows
    ):
        raise ValueError(
            f"{boundary}: live household rows do not match the assembled "
            "geography assignment."
        )
    native_household = household
    clone_column = support_clone_index_column("household")
    if clone_column in household:
        clone_index = pd.to_numeric(household[clone_column], errors="coerce")
        native_household = household.loc[clone_index.eq(0)]
    if len(native_household) != assigned_rows or receipt.get(
        "pre_assignment_household_order"
    ) != _ordered_household_id_receipt(native_household):
        raise ValueError(
            f"{boundary}: ordered native household IDs differ from the seeded "
            "geography assignment receipt."
        )
    if receipt.get("assigned_household_geography") != (
        ordered_household_block_location_receipt(native_household, boundary=boundary)
    ):
        raise ValueError(
            f"{boundary}: ordered native household block location differs from "
            "the assignment output receipt."
        )
    values = _assigned_congressional_district_values(household, boundary=boundary)
    outside = ~np.isin(values, np.asarray(target_districts, dtype=np.int64))
    if outside.any():
        raise ValueError(
            f"{boundary}: household congressional-district values fall outside "
            f"the authenticated 119th-Congress crosswalk target universe: "
            f"{sorted(set(values[outside].tolist()))[:5]}."
        )
    if require_exact_assembled_rows:
        expected_output = {
            "household_rows": len(household),
            "positive_congressional_district_rows": len(values),
            "unique_congressional_district_values": int(len(np.unique(values))),
        }
        if output != expected_output:
            raise ValueError(
                f"{boundary}: assembled geography assignment counts changed."
            )
    summary = receipt.get("summary")
    if (
        not isinstance(summary, Mapping)
        or summary.get("applied") is not True
        or summary.get("household_rows") != assigned_rows
    ):
        raise ValueError(f"{boundary}: geography assignment summary is invalid.")
    location = receipt.get("household_location")
    authorities = contract.get("authorities")
    block_sha256 = (
        authorities[_STACKED_BLOCK_LADDER_INPUT_ROLE].get("sha256")  # type: ignore[index,union-attr]
        if isinstance(authorities, Mapping)
        else None
    )
    ladder_record = (
        location.get("block_ladder") if isinstance(location, Mapping) else None
    )
    if (
        not isinstance(location, Mapping)
        or location.get("rule") != US_BLOCK_LOCATION_RULE_ID
        or location.get("location_rule") != US_LOCATION_RULE_BLOCK_V1
        or location.get("seed") != contract["seed"]["value"]  # type: ignore[index]
        or location.get("clones") != 1
        or location.get("households") != assigned_rows
        or location.get("rows") != assigned_rows
        or not isinstance(ladder_record, Mapping)
        or ladder_record.get("sha256") != block_sha256
    ):
        raise ValueError(
            f"{boundary}: household_location record differs from its "
            "block-location contract."
        )
    gate_receipt = receipt.get("gate")
    gates = gate_receipt.get("gates") if isinstance(gate_receipt, Mapping) else None
    if (
        not isinstance(gate_receipt, Mapping)
        or not isinstance(gates, Mapping)
        or set(gates) != {"us_block_location", "us_puma_ladder"}
        or any(not isinstance(gates[name], Mapping) for name in gates)
        or not _location_verdicts_admitted(
            gate_receipt.get("passed"),
            [gates[name].get("passed") for name in gates],
        )
    ):
        raise ValueError(
            f"{boundary}: block-location and PUMA-ladder gate receipts did not pass."
        )
    if require_exact_assembled_rows:
        live_puma = GateReport(
            (
                us_puma_ladder_gate(
                    household,
                    frame.weights_for("household").values,
                    assign_tract=False,
                ),
            )
        ).to_manifest()["gates"]["us_puma_ladder"]
        if gates["us_puma_ladder"] != live_puma:
            raise ValueError(
                f"{boundary}: PUMA-ladder gate receipt changed from live output."
            )
        if location_ladder is not None:
            live_block = GateReport(
                (us_block_location_gate(household, location_ladder),)
            ).to_manifest()["gates"]["us_block_location"]
            if gates["us_block_location"] != live_block:
                raise ValueError(
                    f"{boundary}: block-location gate receipt changed from live output."
                )

    source_column = support_source_id_column("household")
    if source_column in household and clone_column in household:
        grouped = household.groupby(source_column, sort=False, dropna=False)
        for column in _STACKED_BLOCK_LOCATION_DERIVED_COLUMNS:
            if column not in household:
                raise ValueError(
                    f"{boundary}: household table lost block-location column "
                    f"{column!r}."
                )
            incoherent = grouped[column].nunique(dropna=False) > 1
            if bool(incoherent.any()):
                raise ValueError(
                    f"{boundary}: cloned household support rows disagree on "
                    f"assigned geography column {column!r}."
                )


def _require_cps_asec_pins_match_raw_stage(
    raw_stage_metadata: Mapping[str, object],
    cps_asec_sha256: Mapping[int, str],
) -> None:
    """The CPS H5s the ASEC draw reads must be the ones the ASEC rows came from.

    The ASEC raw-stage checkpoint's ``source_receipt`` records each pooled
    source year's ``census_cps_{year}.h5`` digest; the block_v1 pins must name
    exactly those years with exactly those digests.
    """

    receipt = raw_stage_metadata.get("source_receipt")
    sources = receipt.get("sources") if isinstance(receipt, Mapping) else None
    if not isinstance(sources, list) or not sources:
        raise ValueError(
            "block_v1 cannot bind its CPS ASEC pins: the ASEC raw-stage "
            "checkpoint records no source_receipt.sources."
        )
    recorded: dict[int, str] = {}
    for source in sources:
        year = source.get("year") if isinstance(source, Mapping) else None
        sha256 = source.get("sha256") if isinstance(source, Mapping) else None
        if (
            isinstance(year, bool)
            or not isinstance(year, int)
            or not isinstance(sha256, str)
            or year in recorded
        ):
            raise ValueError(
                "block_v1 cannot bind its CPS ASEC pins: a raw-stage source "
                f"entry is malformed: {source!r}."
            )
        recorded[year] = sha256
    pinned = {int(year): sha256 for year, sha256 in cps_asec_sha256.items()}
    if pinned != recorded:
        raise ValueError(
            "block_v1 CPS ASEC pins differ from the ASEC raw-stage sources: "
            f"pinned {dict(sorted(pinned.items()))}, raw stage "
            f"{dict(sorted(recorded.items()))}."
        )


def _stacked_asec_source_keys(
    frame: Frame,
    asec_household_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(source_year, source_household_id)`` of each ASEC household, in order.

    Same contract as ``cps_source_geography.household_source_keys`` restricted
    to ASEC-channel households (ACS persons carry no CPS source key): every
    member of a household must carry one complete integral pair.
    """

    person = frame.table("person")
    missing = [
        column
        for column in ("person_household_id", "source_year", "source_household_id")
        if column not in person
    ]
    if missing:
        raise ValueError(
            "block_v1 ASEC households need a CPS source key; the stacked person "
            f"table lacks {missing}."
        )
    ids = np.asarray(asec_household_ids, dtype=np.int64)
    members = person.loc[
        person["person_household_id"].isin(ids),
        ["person_household_id", "source_year", "source_household_id"],
    ]
    numeric = members[["source_year", "source_household_id"]].apply(
        pd.to_numeric, errors="coerce"
    )
    complete = numeric.notna().all(axis=1) & (numeric == np.floor(numeric)).all(axis=1)
    if not bool(complete.all()):
        raise ValueError(
            f"block_v1: {int((~complete).sum())} ASEC person row(s) carry no "
            "complete integral (source_year, source_household_id) key."
        )
    keyed = pd.DataFrame(
        {
            "person_household_id": members["person_household_id"].to_numpy(np.int64),
            "source_year": numeric["source_year"].to_numpy(np.int64),
            "source_household_id": numeric["source_household_id"].to_numpy(np.int64),
        }
    ).drop_duplicates()
    if keyed["person_household_id"].duplicated().any():
        raise ValueError(
            "block_v1: an ASEC household's members disagree on their CPS source key."
        )
    aligned = keyed.set_index("person_household_id").reindex(ids)
    if aligned.isna().any().any():
        raise ValueError(
            "block_v1: some ASEC households have no member carrying a CPS source key."
        )
    return (
        aligned["source_year"].to_numpy(np.int64),
        aligned["source_household_id"].to_numpy(np.int64),
    )


def _assign_stacked_household_block_location(
    frame: Frame,
    *,
    ladder: UsLocationLadder,
    crosswalk: pd.DataFrame,
    cps_household_geography: pd.DataFrame,
    contract: Mapping[str, object],
) -> tuple[Frame, dict[str, object], tuple[int, ...]]:
    """Apply the ``block_v1`` household-location rule after source assembly.

    Every household draws one 2020 block in proportion to block population
    within its finest source geography: an ACS household within its observed
    PUMA; an ASEC household within its CPS county (``GTCO != 0``) or its state
    minus the counties its ASEC vintage identifies (``GTCO = 0``), per
    ``cps_source_geography``.  Every other geography is the block's ladder
    lookup.  PUF support clones are created later and inherit it.
    """

    if not _is_block_location_contract(contract):
        raise ValueError("block-location assignment requires a block_v1 contract.")
    seed_block = contract["seed"]
    algorithm = contract["algorithm"]
    seed = int(seed_block["value"])  # type: ignore[index]
    clones = int(algorithm["clones"])  # type: ignore[index]
    if clones != 1:
        raise ValueError(
            "The stacked pool admits exactly one location per household; "
            + "; ".join(_STACKED_LOCATION_CLONE_BLOCKERS)
            + "."
        )
    authorities = contract["authorities"]
    expected_ladder_sha256 = authorities[_STACKED_BLOCK_LADDER_INPUT_ROLE]["sha256"]  # type: ignore[index]
    if ladder.sha256 != expected_ladder_sha256:
        raise ValueError(
            "US block location ladder bytes differ from the contract's pinned "
            f"SHA-256: got {ladder.sha256}, expected {expected_ladder_sha256}."
        )
    if ladder.puma is None:
        raise ValueError(
            "block_v1 needs a block ladder carrying the per-block 'puma' array: "
            "ACS households draw within their observed PUMA."
        )
    if ladder.primary_congressional_district_plan != (
        CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
    ):
        raise ValueError(
            "US block location ladder primary congressional-district plan is "
            f"{ladder.primary_congressional_district_plan!r}, expected "
            f"{CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE!r}."
        )
    target_districts = _crosswalk_target_congressional_districts(crosswalk)
    ladder_districts = tuple(
        sorted(
            int(value)
            for value in np.unique(ladder.blocks.congressional_district_geoid).tolist()
        )
    )
    if ladder_districts != target_districts:
        raise ValueError(
            "US block location ladder congressional-district universe differs "
            "from the authenticated vintage-crosswalk target universe."
        )

    # Source-spine blind, like the legacy PUMA ladder: a household that
    # carries an observed 7-digit PUMA (an ACS record) draws within it, and
    # every other household resolves its finest geography from its CPS ASEC
    # source row. The support channel is never read (test_us_spine_blindness).
    household = frame.table("household")
    for column in ("state_fips", "puma"):
        if column not in household:
            raise ValueError(f"block_v1 assignment needs household column {column!r}.")
    n = len(household)
    observed = household["puma"].astype("string")
    has_puma = observed.str.fullmatch(r"[0-9]{7}").fillna(False).to_numpy(bool)
    malformed = (observed.fillna("").str.len() > 0).to_numpy(bool) & ~has_puma
    if malformed.any():
        raise ValueError(
            f"block_v1: {int(malformed.sum())} household(s) carry a puma that is "
            "not a 7-digit 2020 PUMA geoid; the rule never widens such a draw."
        )
    # An ACS PUMS record also carries its PUMA as the ``puma_geoid`` alias and
    # the raw five-digit ``PUMA``; an ASEC record carries neither. A household
    # with either field but no valid matching ``puma`` is malformed, so it
    # can never fall through to a CPS source-key join (ACS source keys share
    # the CPS 2024 key space).
    for alias in ("puma_geoid", "PUMA"):
        if alias not in household:
            continue
        carried = household[alias].astype("string").fillna("").str.len() > 0
        carried = carried.to_numpy(bool)
        orphaned = carried & ~has_puma
        if orphaned.any():
            raise ValueError(
                f"block_v1: {int(orphaned.sum())} household(s) carry an ACS "
                f"{alias!r} but no valid 7-digit puma; refusing to resolve them "
                "through CPS source keys."
            )
    if "puma_geoid" in household:
        alias_values = household["puma_geoid"].astype("string").fillna("")
        disagree = has_puma & (alias_values != observed.fillna("")).to_numpy(bool)
        if disagree.any():
            raise ValueError(
                f"block_v1: {int(disagree.sum())} household(s) carry a puma that "
                "disagrees with their puma_geoid alias."
            )
    puma = np.zeros(n, dtype=np.int64)
    if has_puma.any():
        puma[has_puma] = observed[has_puma].astype(np.int64).to_numpy()
    needs_source = ~has_puma
    state_fips = pd.to_numeric(household["state_fips"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(state_fips).all():
        raise ValueError("block_v1 needs a state_fips on every household.")
    county_fips = np.zeros(n, dtype=np.int64)
    identification_group = np.full(n, -1, dtype=np.int64)
    cbsa_code = np.zeros(n, dtype=np.int64)
    identified_counties: dict[int, frozenset[int]] = {}
    unidentified_county_share = None
    candidate_set_rule: dict[str, object] = {
        "observed_puma": "blocks_within_observed_puma",
        "no_observed_puma": "cps_asec_source_geography",
    }
    cbsa_applied = False
    if needs_source.any():
        asec_ids = household.loc[needs_source, "household_id"].to_numpy(np.int64)
        source_year, source_household_id = _stacked_asec_source_keys(frame, asec_ids)
        pinned_years = {
            int(authority["income_year"])  # type: ignore[index]
            for role, authority in authorities.items()  # type: ignore[union-attr]
            if str(role).startswith(_STACKED_CPS_ASEC_INPUT_ROLE_PREFIX)
        }
        loaded_years = {
            int(year)
            for year in np.unique(
                cps_household_geography["source_year"].to_numpy(np.int64)
            ).tolist()
        }
        missing_years = sorted(set(np.unique(source_year).tolist()) - pinned_years)
        if missing_years or loaded_years != pinned_years:
            raise ValueError(
                "block_v1 ASEC source years need exactly their pinned CPS ASEC "
                f"household H5s: frame years missing a pin {missing_years}; "
                f"pinned {sorted(pinned_years)}; loaded {sorted(loaded_years)}."
            )
        cps = cps_source_geography(
            ladder,
            cps_household_geography,
            source_year=source_year,
            source_household_id=source_household_id,
            state_fips=state_fips[needs_source].astype(np.int64),
        )
        county_fips[needs_source] = cps.county_fips
        identification_group[needs_source] = cps.identification_group
        if cps.cbsa_code is not None:
            cbsa_applied = True
            cbsa_code[needs_source] = cps.cbsa_code
        identified_counties = dict(cps.identified_counties)
        unidentified_county_share = cps.unidentified_county_share
        candidate_set_rule["cps_asec"] = _json_ready(cps.record)

    pre_assignment_order = _ordered_household_id_receipt(household)
    assigned, table = with_household_us_block_location(
        frame,
        ladder,
        seed=seed,
        clones=clones,
        puma=puma,
        county_fips=county_fips,
        identification_group=identification_group,
        identified_counties=identified_counties,
        cbsa_code=cbsa_code if cbsa_applied else None,
        unidentified_county_share=unidentified_county_share,
    )
    located = assigned.table("household")
    acs_located = located.loc[has_puma, "puma"].astype(str).to_numpy()
    acs_observed = household.loc[has_puma, "puma"].astype(str).to_numpy()
    if not np.array_equal(acs_located, acs_observed):
        raise AssertionError("block_v1 moved a household out of its observed PUMA.")
    record = _json_ready(
        us_block_location_manifest(
            table,
            ladder,
            seed=seed,
            clones=clones,
            candidate_set_rule=candidate_set_rule,
        )
    )
    values = _assigned_congressional_district_values(
        located,
        boundary="stacked post-assembly block location",
    )
    gate_report = _block_location_gate_report(
        located, assigned.weights_for("household").values, ladder
    )
    receipt = {
        "artifact_kind": "populace_us_stacked_household_geography_assignment",
        "schema_version": 1,
        "contract": _json_ready(dict(contract)),
        "pre_assignment_household_order": pre_assignment_order,
        "assigned_household_geography": ordered_household_block_location_receipt(
            located,
            boundary="stacked post-assembly block location",
        ),
        "target_universe": _target_congressional_district_universe_receipt(
            target_districts
        ),
        "output": {
            "household_rows": len(located),
            "positive_congressional_district_rows": len(values),
            "unique_congressional_district_values": int(len(np.unique(values))),
        },
        "summary": _block_location_summary(located, record),
        "household_location": record,
        "gate": gate_report.to_manifest(),
    }
    _validate_stacked_geography_assignment_receipt(
        assigned,
        receipt,
        target_districts=target_districts,
        boundary="stacked post-assembly block location",
        require_exact_assembled_rows=True,
        configured_contract=contract,
        location_ladder=ladder,
    )
    return assigned, receipt, target_districts


def _stacked_realized_counts(
    stack_receipt: Mapping[str, object],
) -> tuple[int, int]:
    samples = stack_receipt.get("survey_samples")
    if not isinstance(samples, Mapping):
        raise ValueError("Production stack receipt has no survey_samples object.")

    def realized(channel: str) -> int:
        sample = samples.get(channel)
        if not isinstance(sample, Mapping):
            raise ValueError(f"Production stack receipt has no {channel!r} sample.")
        value = sample.get("realized_household_count")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"Production stack receipt has invalid {channel!r} realized count."
            )
        return value

    return realized("asec"), realized("acs")


def _new_stacked_release_id(
    *,
    sample_fraction: float,
    sample_seed: int,
    realized_asec_households: int,
    realized_acs_households: int,
    timestamp: datetime | None = None,
    nonce: str | None = None,
) -> str:
    fraction_token = _stacked_rung(sample_fraction)
    instant = datetime.now(UTC) if timestamp is None else timestamp.astimezone(UTC)
    suffix = uuid.uuid4().hex[:8] if nonce is None else nonce
    if not re.fullmatch(r"[0-9a-f]{8}", suffix):
        raise ValueError("Stacked release nonce must be eight lowercase hex digits.")
    release_id = (
        f"{_STACKED_LEGACY_RELEASE_LINE}-stacked-{fraction_token}-s{sample_seed}-"
        f"asec{realized_asec_households}-acs{realized_acs_households}-"
        f"{instant.strftime('%Y%m%dT%H%M%SZ')}-{suffix}"
    )
    if not _STACKED_RELEASE_ID_PATTERN.fullmatch(release_id):  # pragma: no cover
        raise AssertionError(f"Generated invalid stacked release ID {release_id!r}.")
    return release_id


def _pool_checkpoint_stage_identity(
    base_identity: Mapping[str, object],
    stage: str,
) -> dict[str, object]:
    if stage not in POOL_CHECKPOINT_STAGE_ORDER:
        raise ValueError(f"Unknown pool checkpoint stage {stage!r}.")
    # Stacked checkpoints share a static base contract with the spec compiler.
    # Bind the serialized column types to the stage that writes the frame.
    identity = {
        **base_identity,
        "stage": stage,
        "stage_index": POOL_CHECKPOINT_STAGE_ORDER.index(stage),
    }
    if base_identity.get("artifact_kind") == _STACKED_CHECKPOINT_IDENTITY_ARTIFACT_KIND:
        identity["spine_integer_contract"] = _SPINE_INTEGER_CONTRACT
    return identity


def _pool_checkpoint_identity_sha256(identity: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_json_bytes(identity)).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        _json_ready(value),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


class _PoolStageCheckpointStore:
    """Identity-guarded durable storage for the three pool cut points."""

    def __init__(
        self,
        root: Path,
        *,
        base_identity: Mapping[str, object],
        materializer_version: int | None = None,
    ) -> None:
        self.root = Path(root)
        if self.root.exists() and not self.root.is_dir():
            raise ValueError(
                f"Pool checkpoint root exists but is not a directory: {self.root}."
            )
        normalized_identity = _json_ready(base_identity)
        if not isinstance(normalized_identity, dict):  # pragma: no cover
            raise TypeError("Pool checkpoint base identity must be an object.")
        resolved_materializer_version = (
            POOL_STAGE_CHECKPOINT_MATERIALIZER_VERSION
            if materializer_version is None
            else materializer_version
        )
        if (
            isinstance(resolved_materializer_version, bool)
            or not isinstance(resolved_materializer_version, int)
            or resolved_materializer_version < 1
        ):
            raise ValueError(
                "Pool checkpoint materializer_version must be a positive integer."
            )
        self._base_identity = normalized_identity
        self._materializer_version = resolved_materializer_version
        self._input_receipts: dict[str, object] | None = None
        self._resumed_from: str | None = None
        self._attempts: dict[str, dict[str, object]] = {
            stage: {"load_status": "not_attempted"}
            for stage in POOL_CHECKPOINT_STAGE_ORDER
        }
        self._writes: dict[str, dict[str, object]] = {}

    @property
    def base_identity_sha256(self) -> str:
        return _pool_checkpoint_identity_sha256(self._base_identity)

    @property
    def base_identity(self) -> dict[str, object]:
        return dict(self._base_identity)

    @property
    def input_receipts(self) -> dict[str, object]:
        if self._input_receipts is None:
            raise RuntimeError("Pool checkpoint input receipts are not bound.")
        return dict(self._input_receipts)

    def bind_input_receipts(self, receipts: Mapping[str, object]) -> None:
        normalized = _json_ready(receipts)
        if not isinstance(normalized, dict):  # pragma: no cover
            raise TypeError("Pool input receipts must normalize to an object.")
        if self._input_receipts is not None and self._input_receipts != normalized:
            raise ValueError(
                "Pool checkpoint input receipts disagree across stage artifacts."
            )
        self._input_receipts = normalized

    def checkpoint_path(self, stage: str) -> Path:
        try:
            filename = _POOL_STAGE_CHECKPOINT_FILENAMES[stage]
        except KeyError as exc:
            raise ValueError(f"Unknown pool checkpoint stage {stage!r}.") from exc
        return self.root / filename

    def checkpoint_manifest_path(self, stage: str) -> Path:
        path = self.checkpoint_path(stage)
        return path.with_suffix(".manifest.json")

    def checkpoint_receipts_path(self, stage: str) -> Path:
        """Return the non-identity-bearing operational-receipts sidecar path."""

        path = self.checkpoint_path(stage)
        return path.with_suffix(".receipts.json")

    def load_deepest(self) -> MultispinePoolCheckpoint | None:
        """Load the deepest valid checkpoint, ignoring stale or corrupt files."""

        for stage in reversed(POOL_CHECKPOINT_STAGE_ORDER):
            checkpoint = self._load(stage)
            if checkpoint is None:
                continue
            self._resumed_from = stage
            covered = POOL_CHECKPOINT_STAGE_ORDER[
                : POOL_CHECKPOINT_STAGE_ORDER.index(stage) + 1
            ]
            print(
                f"Resumed pool checkpoint {stage!r} from "
                f"{self.checkpoint_path(stage)}; cached stages: "
                f"{', '.join(covered)}."
            )
            return checkpoint
        print(
            "No valid pool stage checkpoint found; rebuilding assembly, "
            "transfer, and simulation."
        )
        return None

    def write(self, checkpoint: MultispinePoolCheckpoint) -> None:
        """Atomically write one completed cut point and its content sidecar."""

        stage = checkpoint.stage
        if stage not in POOL_CHECKPOINT_STAGE_ORDER:
            raise ValueError(f"Unknown pool checkpoint stage {stage!r}.")
        if self._input_receipts is None:
            raise RuntimeError(
                "Pool checkpoint input receipts must be bound before writing."
            )
        persistent_frame = canonicalize_frame_string_dtypes(
            checkpoint.frame,
            boundary=f"pool {stage} checkpoint write",
        )
        qbi_route = _checkpoint_qbi_route(self._base_identity)
        if stage in {"transferred", "simulated"} and qbi_route == "stacked":
            _validate_stacked_post_puf_stage_receipt(
                persistent_frame,
                checkpoint.stage_receipts,
                boundary=f"pool {stage} durable checkpoint write",
                transition_authority_sha256=(
                    checkpoint.late_producer_transition_authority_sha256
                ),
                require_live_output=stage == "transferred",
            )
        if stage == "simulated" and qbi_route is not None:
            _validate_qbi_stage_receipt(
                persistent_frame,
                checkpoint.stage_receipts,
                route=qbi_route,
                boundary=f"pool {stage} durable checkpoint write",
                transition_authority_sha256=(
                    checkpoint.qbi_transition_authority_sha256
                ),
            )
        stored_frame = persistent_frame
        if stage == "simulated":
            if checkpoint.simulation_frame is None:
                raise ValueError(
                    "The simulated pool checkpoint requires an evaluation frame."
                )
            simulation_frame = canonicalize_frame_string_dtypes(
                checkpoint.simulation_frame,
                boundary="pool simulated evaluation checkpoint write",
            )
            _assert_simulation_checkpoint_pair(
                persistent_frame,
                simulation_frame,
            )
            stored_frame = simulation_frame
        elif checkpoint.simulation_frame is not None:
            raise ValueError(
                f"Pool checkpoint stage {stage!r} cannot carry a simulation frame."
            )

        validate_assembly_provenance(
            stored_frame,
            boundary=f"pool {stage} checkpoint write",
        )
        canonical_stage_receipts, operational_stage_receipts = (
            _split_checkpoint_stage_receipts(checkpoint.stage_receipts)
        )
        receipts_path = self.checkpoint_receipts_path(stage)
        try:
            receipts_path.unlink()
        except FileNotFoundError:
            pass
        else:
            _fsync_parent_directory(receipts_path)
        identity = _pool_checkpoint_stage_identity(self._base_identity, stage)
        identity_sha256 = _pool_checkpoint_identity_sha256(identity)
        metadata = {
            "artifact_kind": _POOL_STAGE_CHECKPOINT_ARTIFACT_KIND,
            "schema_version": POOL_STAGE_CHECKPOINT_SCHEMA_VERSION,
            "materializer_version": self._materializer_version,
            "stage": stage,
            "identity": identity,
            "identity_sha256": identity_sha256,
            "row_counts": _frame_row_counts(stored_frame),
            "frame_schema": _frame_schema_payload(stored_frame),
            "frame_metadata": _json_ready(stored_frame.metadata),
            "assembly_receipt": _json_ready(checkpoint.assembly_receipt),
            "stage_receipts": canonical_stage_receipts,
            "input_receipts": self._input_receipts,
            "simulation_output": (
                {
                    "column": _POOL_SIMULATION_OUTPUT_COLUMN,
                    "entity": "person",
                    "persisted_to_pool": False,
                }
                if stage == "simulated"
                else None
            ),
        }
        if checkpoint.qbi_transition_authority_sha256 is not None:
            metadata["qbi_transition_authority_sha256"] = (
                checkpoint.qbi_transition_authority_sha256
            )
        if checkpoint.late_producer_transition_authority_sha256 is not None:
            metadata["late_producer_transition_authority_sha256"] = (
                checkpoint.late_producer_transition_authority_sha256
            )
        path = self.checkpoint_path(stage)
        started_at = time.perf_counter()
        write_frame_checkpoint(path, stored_frame, metadata=metadata)
        checkpoint_sha256 = _file_sha256(path)
        size_bytes = path.stat().st_size
        manifest_path = self.checkpoint_manifest_path(stage)
        _atomic_write_json(
            manifest_path,
            {
                "artifact_kind": _POOL_STAGE_CHECKPOINT_MANIFEST_ARTIFACT_KIND,
                "schema_version": POOL_STAGE_CHECKPOINT_SCHEMA_VERSION,
                "materializer_version": self._materializer_version,
                "stage": stage,
                "identity": identity,
                "identity_sha256": identity_sha256,
                "checkpoint": {
                    "filename": path.name,
                    "sha256": checkpoint_sha256,
                    "size_bytes": size_bytes,
                },
                "row_counts": _frame_row_counts(stored_frame),
                "frame_schema": _frame_schema_payload(stored_frame),
                "frame_metadata": metadata["frame_metadata"],
                **(
                    {
                        "qbi_transition_authority_sha256": metadata[
                            "qbi_transition_authority_sha256"
                        ]
                    }
                    if "qbi_transition_authority_sha256" in metadata
                    else {}
                ),
                **(
                    {
                        "late_producer_transition_authority_sha256": metadata[
                            "late_producer_transition_authority_sha256"
                        ]
                    }
                    if "late_producer_transition_authority_sha256" in metadata
                    else {}
                ),
            },
        )
        receipts_record: dict[str, object] = {
            "path": str(receipts_path.resolve()),
            "write_status": "not_applicable",
        }
        if operational_stage_receipts:
            _atomic_write_json(
                receipts_path,
                {
                    "artifact_kind": _POOL_STAGE_CHECKPOINT_RECEIPTS_ARTIFACT_KIND,
                    "schema_version": POOL_STAGE_CHECKPOINT_SCHEMA_VERSION,
                    "materializer_version": self._materializer_version,
                    "stage": stage,
                    "identity_sha256": identity_sha256,
                    "checkpoint": {
                        "filename": path.name,
                        "sha256": checkpoint_sha256,
                        "size_bytes": size_bytes,
                    },
                    "operational_stage_receipts": operational_stage_receipts,
                },
            )
            receipts_record = {
                "path": str(receipts_path.resolve()),
                "write_status": "written",
                "sha256": _file_sha256(receipts_path),
                "size_bytes": receipts_path.stat().st_size,
            }
        write_seconds = time.perf_counter() - started_at
        self._writes[stage] = {
            "checkpoint_sha256": checkpoint_sha256,
            "size_bytes": size_bytes,
            "write_seconds": write_seconds,
            "receipts_sidecar": receipts_record,
        }
        print(
            f"Rebuilt pool stage {stage!r}; wrote checkpoint {path} "
            f"({size_bytes} bytes, identity {identity_sha256})."
        )

    def provenance(
        self,
        *,
        primary_qrf_checkpoint_dir: Path,
        acs_transfer_checkpoint_dir: Path | None = None,
    ) -> dict[str, object]:
        """Return final-manifest evidence for every cached or rebuilt stage."""

        resumed_index = (
            None
            if self._resumed_from is None
            else POOL_CHECKPOINT_STAGE_ORDER.index(self._resumed_from)
        )
        stages: dict[str, dict[str, object]] = {}
        for stage_index, stage in enumerate(POOL_CHECKPOINT_STAGE_ORDER):
            identity = _pool_checkpoint_stage_identity(self._base_identity, stage)
            source = (
                "checkpoint"
                if resumed_index is not None and stage_index <= resumed_index
                else "rebuilt"
            )
            covered_by_deeper = source == "checkpoint" and stage != self._resumed_from
            artifact_stage = self._resumed_from if covered_by_deeper else stage
            if artifact_stage is None:  # pragma: no cover - source proves non-null
                raise AssertionError("Covered checkpoint stage has no source stage.")
            record: dict[str, object] = {
                "source": source,
                "resume_kind": (
                    "direct"
                    if stage == self._resumed_from
                    else (
                        "covered_by_deeper_checkpoint"
                        if source == "checkpoint"
                        else None
                    )
                ),
                "identity_sha256": _pool_checkpoint_identity_sha256(identity),
                "schema_version": POOL_STAGE_CHECKPOINT_SCHEMA_VERSION,
                "materializer_version": self._materializer_version,
                "path": str(self.checkpoint_path(artifact_stage).resolve()),
                "manifest_path": str(
                    self.checkpoint_manifest_path(artifact_stage).resolve()
                ),
                **self._attempts[stage],
            }
            if stage in self._writes:
                record.update(self._writes[stage])
            elif stage == self._resumed_from:
                record.update(
                    {
                        key: value
                        for key, value in self._attempts[stage].items()
                        if key in {"checkpoint_sha256", "size_bytes"}
                    }
                )
            if covered_by_deeper:
                record["source_checkpoint_stage"] = self._resumed_from
                record["source_checkpoint_identity_sha256"] = (
                    _pool_checkpoint_identity_sha256(
                        _pool_checkpoint_stage_identity(
                            self._base_identity,
                            artifact_stage,
                        )
                    )
                )
                record["nominal_stage_path"] = str(
                    self.checkpoint_path(stage).resolve()
                )
                record["nominal_stage_manifest_path"] = str(
                    self.checkpoint_manifest_path(stage).resolve()
                )
            stages[stage] = record
        return {
            "artifact_kind": "populace_us_multispine_pool_checkpoint_provenance",
            "schema_version": POOL_STAGE_CHECKPOINT_SCHEMA_VERSION,
            "materializer_version": self._materializer_version,
            "root": str(self.root.resolve()),
            "base_identity_sha256": self.base_identity_sha256,
            "deepest_resumed_stage": self._resumed_from,
            "stages": stages,
            "primary_qrf": {
                "path": str(Path(primary_qrf_checkpoint_dir).resolve()),
                "base_identity_sha256": self.base_identity_sha256,
            },
            "acs_transfer": {
                "path": str(
                    Path(
                        acs_transfer_checkpoint_dir
                        if acs_transfer_checkpoint_dir is not None
                        else self.root / "acs-transfer" / self.base_identity_sha256
                    ).resolve()
                ),
                "base_identity_sha256": self.base_identity_sha256,
                "boundary_stage": "transferred",
            },
            "agreement": {
                "source": "always_fresh",
                "cached": False,
                "terminal_verdict_persisted": False,
            },
        }

    def _load(self, stage: str) -> MultispinePoolCheckpoint | None:
        path = self.checkpoint_path(stage)
        manifest_path = self.checkpoint_manifest_path(stage)
        if not path.exists() and not manifest_path.exists():
            self._attempts[stage] = {"load_status": "missing"}
            return None
        if not path.is_file() or not manifest_path.is_file():
            return self._invalid(
                stage,
                reason="incomplete_checkpoint",
                error=ValueError(
                    "checkpoint H5 and manifest sidecar must both be regular files"
                ),
            )

        expected_identity = _pool_checkpoint_stage_identity(
            self._base_identity,
            stage,
        )
        expected_identity_sha256 = _pool_checkpoint_identity_sha256(expected_identity)
        try:
            manifest = _read_json_object(manifest_path)
            if (
                manifest.get("artifact_kind")
                != _POOL_STAGE_CHECKPOINT_MANIFEST_ARTIFACT_KIND
                or manifest.get("schema_version")
                != POOL_STAGE_CHECKPOINT_SCHEMA_VERSION
                or manifest.get("materializer_version") != self._materializer_version
                or manifest.get("stage") != stage
            ):
                raise ValueError(
                    f"{stage} checkpoint manifest has an unsupported binding"
                )
            observed_identity = manifest.get("identity")
            if observed_identity != expected_identity:
                observed_digest = (
                    _pool_checkpoint_identity_sha256(observed_identity)
                    if isinstance(observed_identity, Mapping)
                    else None
                )
                self._attempts[stage] = {
                    "load_status": "identity_mismatch",
                    "ignored_checkpoint": {
                        "expected_identity_sha256": expected_identity_sha256,
                        "observed_identity_sha256": observed_digest,
                    },
                }
                print(
                    f"Ignored stale pool checkpoint {stage!r} at {path}: "
                    f"identity {observed_digest!r} != "
                    f"{expected_identity_sha256}."
                )
                return None
            missing_outputs = _checkpoint_missing_person_outputs(manifest, stage=stage)
            if missing_outputs:
                # The retiring pipeline's identity is byte-stable and does not
                # bind the source-stage outputs, so a checkpoint written before
                # an output existed still matches it. Reusing it would skip the
                # stage that adds the column (microcosm#884); recompute instead.
                self._attempts[stage] = {
                    "load_status": "missing_person_outputs",
                    "ignored_checkpoint": {"missing_person_columns": missing_outputs},
                }
                print(
                    f"Ignored stale pool checkpoint {stage!r} at {path}: "
                    f"person columns {missing_outputs} are missing."
                )
                return None
            if manifest.get("identity_sha256") != expected_identity_sha256:
                raise ValueError(f"{stage} checkpoint manifest identity digest changed")
            checkpoint_receipt = manifest.get("checkpoint")
            if not isinstance(checkpoint_receipt, Mapping):
                raise ValueError(
                    f"{stage} checkpoint manifest has no checkpoint receipt"
                )
            if checkpoint_receipt.get("filename") != path.name:
                raise ValueError(
                    f"{stage} checkpoint manifest names a different H5 file"
                )
            expected_file_sha256 = checkpoint_receipt.get("sha256")
            if not isinstance(expected_file_sha256, str) or not (
                _LOWERCASE_SHA256.fullmatch(expected_file_sha256)
            ):
                raise ValueError(
                    f"{stage} checkpoint manifest has an invalid H5 digest"
                )
            actual_file_sha256 = _file_sha256(path)
            if actual_file_sha256 != expected_file_sha256:
                raise ValueError(
                    f"{stage} checkpoint H5 SHA-256 mismatch: got "
                    f"{actual_file_sha256}, expected {expected_file_sha256}"
                )
            expected_size = checkpoint_receipt.get("size_bytes")
            if expected_size != path.stat().st_size:
                raise ValueError(
                    f"{stage} checkpoint H5 size changed: got "
                    f"{path.stat().st_size}, expected {expected_size!r}"
                )

            sidecar_frame_metadata = manifest.get("frame_metadata")
            if not isinstance(sidecar_frame_metadata, Mapping):
                raise ValueError(
                    f"{stage} checkpoint frame_metadata sidecar must be an object"
                )
            loaded = load_frame_checkpoint(
                path,
                frame_metadata=sidecar_frame_metadata,
            )
            metadata = loaded.metadata
            _validate_checkpoint_metadata(
                metadata,
                stage=stage,
                expected_identity=expected_identity,
                expected_identity_sha256=expected_identity_sha256,
                expected_materializer_version=self._materializer_version,
            )
            for key in (
                "row_counts",
                "frame_schema",
                "frame_metadata",
                "qbi_transition_authority_sha256",
                "late_producer_transition_authority_sha256",
            ):
                if metadata.get(key) != manifest.get(key):
                    raise ValueError(
                        f"{stage} checkpoint {key} differs from its sidecar"
                    )
            frame_metadata = metadata.get("frame_metadata")
            if not isinstance(frame_metadata, Mapping):
                raise ValueError(f"{stage} checkpoint frame_metadata must be an object")
            frame = loaded.frame
            _validate_checkpoint_frame(
                frame,
                stage=stage,
                row_counts=metadata.get("row_counts"),
                frame_schema=metadata.get("frame_schema"),
            )
            # Authenticate legacy bytes and their literal sidecar schema before
            # applying the current in-memory serialization-boundary policy.
            frame = canonicalize_frame_string_dtypes(
                frame,
                boundary=f"pool {stage} checkpoint load",
                in_place=True,
            )
            assembly_receipt = metadata.get("assembly_receipt")
            stage_receipts = metadata.get("stage_receipts")
            qbi_transition_authority_sha256 = metadata.get(
                "qbi_transition_authority_sha256"
            )
            late_producer_transition_authority_sha256 = metadata.get(
                "late_producer_transition_authority_sha256"
            )
            input_receipts = metadata.get("input_receipts")
            if not isinstance(assembly_receipt, Mapping):
                raise ValueError(
                    f"{stage} checkpoint assembly_receipt must be an object"
                )
            if _json_ready(
                frame.metadata.get(SPINE_ASSEMBLY_MANIFEST_KEY)
            ) != _json_ready(assembly_receipt):
                raise ValueError(
                    f"{stage} checkpoint assembly receipt differs from Frame metadata"
                )
            if not isinstance(stage_receipts, Mapping):
                raise ValueError(f"{stage} checkpoint stage_receipts must be an object")
            if not isinstance(input_receipts, Mapping):
                raise ValueError(f"{stage} checkpoint input_receipts must be an object")
            _validate_checkpoint_receipt_prefix(
                stage,
                stage_receipts,
                stacked=_checkpoint_qbi_route(self._base_identity) == "stacked",
            )
            restored_stage_receipts, receipts_record = (
                self._load_operational_stage_receipts(
                    stage,
                    canonical_stage_receipts=stage_receipts,
                    expected_identity_sha256=expected_identity_sha256,
                    checkpoint_sha256=actual_file_sha256,
                    checkpoint_size=path.stat().st_size,
                )
            )
            persistent_frame = frame
            simulation_frame: Frame | None = None
            if stage == "simulated":
                simulation_output = metadata.get("simulation_output")
                if simulation_output != {
                    "column": _POOL_SIMULATION_OUTPUT_COLUMN,
                    "entity": "person",
                    "persisted_to_pool": False,
                }:
                    raise ValueError(
                        "simulated checkpoint has an invalid SSI output binding"
                    )
                simulation_frame = frame
                persistent_frame = _without_simulation_output(frame)

            qbi_route = _checkpoint_qbi_route(self._base_identity)
            if stage in {"transferred", "simulated"} and qbi_route == "stacked":
                _validate_stacked_post_puf_stage_receipt(
                    persistent_frame,
                    restored_stage_receipts,
                    boundary=f"pool {stage} durable checkpoint load",
                    transition_authority_sha256=(
                        late_producer_transition_authority_sha256
                    ),
                    require_live_output=stage == "transferred",
                )
            if stage == "simulated" and qbi_route is not None:
                _validate_qbi_stage_receipt(
                    persistent_frame,
                    restored_stage_receipts,
                    route=qbi_route,
                    boundary="pool simulated durable checkpoint load",
                    transition_authority_sha256=(qbi_transition_authority_sha256),
                )

            checkpoint = MultispinePoolCheckpoint(
                stage=stage,
                frame=persistent_frame,
                assembly_receipt=dict(assembly_receipt),
                stage_receipts=restored_stage_receipts,
                simulation_frame=simulation_frame,
                qbi_transition_authority_sha256=(qbi_transition_authority_sha256),
                late_producer_transition_authority_sha256=(
                    late_producer_transition_authority_sha256
                ),
            )
            self.bind_input_receipts(input_receipts)
            self._attempts[stage] = {
                "load_status": "resumed",
                "checkpoint_sha256": actual_file_sha256,
                "size_bytes": path.stat().st_size,
                "receipts_sidecar": receipts_record,
            }
            return checkpoint
        except Exception as error:  # corrupted local artifacts are rebuildable
            return self._invalid(
                stage,
                reason="checkpoint_validation_failed",
                error=error,
            )

    def _load_operational_stage_receipts(
        self,
        stage: str,
        *,
        canonical_stage_receipts: Mapping[str, object],
        expected_identity_sha256: str,
        checkpoint_sha256: str,
        checkpoint_size: int,
    ) -> tuple[dict[str, object], dict[str, object]]:
        """Restore optional observability without affecting checkpoint validity."""

        receipts_path = self.checkpoint_receipts_path(stage)
        base_record: dict[str, object] = {"path": str(receipts_path.resolve())}
        if not receipts_path.exists():
            return dict(canonical_stage_receipts), {
                **base_record,
                "load_status": "missing",
            }
        if not receipts_path.is_file():
            error = ValueError("operational receipts sidecar must be a regular file")
            return dict(canonical_stage_receipts), self._invalid_receipts_record(
                stage,
                receipts_path,
                error,
            )
        try:
            payload = _read_json_object(receipts_path)
            expected_keys = {
                "artifact_kind",
                "schema_version",
                "materializer_version",
                "stage",
                "identity_sha256",
                "checkpoint",
                "operational_stage_receipts",
            }
            if set(payload) != expected_keys:
                raise ValueError("operational receipts sidecar keys changed")
            if (
                payload.get("artifact_kind")
                != _POOL_STAGE_CHECKPOINT_RECEIPTS_ARTIFACT_KIND
                or payload.get("schema_version") != POOL_STAGE_CHECKPOINT_SCHEMA_VERSION
                or payload.get("materializer_version") != self._materializer_version
                or payload.get("stage") != stage
                or payload.get("identity_sha256") != expected_identity_sha256
            ):
                raise ValueError(
                    "operational receipts sidecar has an unsupported binding"
                )
            checkpoint = payload.get("checkpoint")
            if checkpoint != {
                "filename": self.checkpoint_path(stage).name,
                "sha256": checkpoint_sha256,
                "size_bytes": checkpoint_size,
            }:
                raise ValueError(
                    "operational receipts sidecar checkpoint binding changed"
                )
            operational = payload.get("operational_stage_receipts")
            if not isinstance(operational, Mapping):
                raise ValueError("operational_stage_receipts must be an object")
            restored = _attach_checkpoint_operational_receipts(
                canonical_stage_receipts,
                operational,
            )
            return restored, {
                **base_record,
                "load_status": "loaded",
                "sha256": _file_sha256(receipts_path),
                "size_bytes": receipts_path.stat().st_size,
            }
        except Exception as error:
            return dict(canonical_stage_receipts), self._invalid_receipts_record(
                stage,
                receipts_path,
                error,
            )

    @staticmethod
    def _invalid_receipts_record(
        stage: str,
        receipts_path: Path,
        error: Exception,
    ) -> dict[str, object]:
        failure = {
            "reason": "operational_receipts_validation_failed",
            "error_type": f"{type(error).__module__}.{type(error).__qualname__}",
            "message": str(error),
            "path": str(receipts_path.resolve()),
        }
        print(
            f"Ignored invalid pool checkpoint operational receipts for {stage!r} "
            f"at {receipts_path}: {type(error).__name__}: {error}."
        )
        return {
            "path": str(receipts_path.resolve()),
            "load_status": "invalid_ignored",
            "invalid_sidecar": failure,
        }

    def _invalid(
        self,
        stage: str,
        *,
        reason: str,
        error: Exception,
    ) -> None:
        failure = {
            "reason": reason,
            "error_type": f"{type(error).__module__}.{type(error).__qualname__}",
            "message": str(error),
            "path": str(self.checkpoint_path(stage).resolve()),
        }
        self._attempts[stage] = {
            "load_status": "invalid_rebuild",
            "invalid_checkpoint": failure,
        }
        print(
            f"Ignored corrupt pool checkpoint {stage!r} at "
            f"{self.checkpoint_path(stage)}: {type(error).__name__}: {error}; "
            "rebuilding."
        )
        return None


def _validate_checkpoint_metadata(
    metadata: Mapping[str, object],
    *,
    stage: str,
    expected_identity: Mapping[str, object],
    expected_identity_sha256: str,
    expected_materializer_version: int,
) -> None:
    if (
        metadata.get("artifact_kind") != _POOL_STAGE_CHECKPOINT_ARTIFACT_KIND
        or metadata.get("schema_version") != POOL_STAGE_CHECKPOINT_SCHEMA_VERSION
        or metadata.get("materializer_version") != expected_materializer_version
        or metadata.get("stage") != stage
    ):
        raise ValueError(f"{stage} checkpoint metadata has an unsupported binding")
    if metadata.get("identity") != expected_identity:
        raise ValueError(f"{stage} checkpoint embedded identity changed")
    if metadata.get("identity_sha256") != expected_identity_sha256:
        raise ValueError(f"{stage} checkpoint embedded identity digest changed")


def _validate_checkpoint_receipt_prefix(
    stage: str,
    stage_receipts: Mapping[str, object],
    *,
    stacked: bool,
) -> None:
    geography = frozenset({"geography_assignment"}) if stacked else frozenset()
    expected = {
        "assembled": geography,
        "transferred": geography | {"impute"},
        "simulated": geography | {"impute", "derive", "seed", "simulate"},
    }[stage]
    observed = frozenset(stage_receipts)
    allowed = expected | ({"clone"} if stage != "assembled" else set())
    if not expected <= observed or not observed <= allowed:
        raise ValueError(
            f"{stage} checkpoint receipt stages are {sorted(observed)}, "
            f"expected {sorted(expected)} with an optional clone receipt"
        )


def _split_checkpoint_stage_receipts(
    stage_receipts: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    """Separate operational bank evidence from canonical stage receipts."""

    normalized = _json_ready(stage_receipts)
    if not isinstance(normalized, dict):  # pragma: no cover - mapping normalization
        raise TypeError("Pool checkpoint stage receipts must normalize to an object.")
    impute = normalized.get("impute")
    if not isinstance(impute, dict):
        return normalized, {}
    operational_impute: dict[str, object] = {}
    primary_qrf = impute.get("primary_puf_qrf")
    if isinstance(primary_qrf, dict):
        operational_primary: dict[str, object] = {}
        if "resume_status" in primary_qrf:
            resume_status = primary_qrf.pop("resume_status")
            if not isinstance(resume_status, str) or not resume_status:
                raise ValueError(
                    "Primary QRF resume status must be a non-empty string."
                )
            operational_primary["resume_status"] = resume_status
        if "identity_routing" in primary_qrf:
            identity_routing = primary_qrf.pop("identity_routing")
            if not isinstance(identity_routing, Mapping):
                raise ValueError("Primary QRF identity routing must be an object.")
            operational_primary["identity_routing"] = dict(identity_routing)
        if "checkpoint_manifest_path" in primary_qrf:
            checkpoint_manifest_path = primary_qrf.pop("checkpoint_manifest_path")
            if (
                not isinstance(checkpoint_manifest_path, str)
                or not checkpoint_manifest_path
            ):
                raise ValueError(
                    "Primary QRF checkpoint manifest path must be a non-empty string."
                )
            operational_primary["checkpoint_manifest_path"] = checkpoint_manifest_path
        if operational_primary:
            operational_impute["primary_puf_qrf"] = operational_primary
    acs_transfer = impute.get("acs_qrf_transfer")
    if isinstance(acs_transfer, dict) and "target_bank" in acs_transfer:
        target_bank = acs_transfer.pop("target_bank")
        if not isinstance(target_bank, Mapping):
            raise ValueError("ACS transfer target-bank receipt must be an object.")
        operational_impute["acs_qrf_transfer"] = {
            "target_bank": dict(target_bank),
        }
    if not operational_impute:
        return normalized, {}
    return normalized, {"impute": operational_impute}


def _attach_checkpoint_operational_receipts(
    canonical_stage_receipts: Mapping[str, object],
    operational_stage_receipts: Mapping[str, object],
) -> dict[str, object]:
    """Reattach non-canonical bank evidence for runtime observability."""

    canonical, existing_operational = _split_checkpoint_stage_receipts(
        canonical_stage_receipts
    )
    if existing_operational:
        raise ValueError("canonical stage receipts already contain bank provenance")
    operational = _json_ready(operational_stage_receipts)
    if not isinstance(operational, dict):  # pragma: no cover - mapping normalization
        raise TypeError("Operational stage receipts must normalize to an object.")
    if set(operational) != {"impute"}:
        raise ValueError("operational stage receipts must contain only impute")
    operational_impute = operational.get("impute")
    if not isinstance(operational_impute, dict) or not operational_impute:
        raise ValueError("operational impute receipt shape changed")
    canonical_impute = canonical.get("impute")
    if not isinstance(canonical_impute, dict):
        raise ValueError("canonical stage receipts have no impute object")
    allowed_fields = {
        "primary_puf_qrf": frozenset(
            {
                "resume_status",
                "identity_routing",
                "checkpoint_manifest_path",
            }
        ),
        "acs_qrf_transfer": frozenset({"target_bank"}),
    }
    for section, operational_section in operational_impute.items():
        if section not in allowed_fields or not isinstance(operational_section, dict):
            raise ValueError("operational impute receipt shape changed")
        if (
            not operational_section
            or not set(operational_section) <= allowed_fields[section]
        ):
            raise ValueError(f"operational {section} receipt shape changed")
        canonical_section = canonical_impute.get(section)
        if not isinstance(canonical_section, dict):
            raise ValueError(f"canonical impute receipt has no {section} object")
        if set(canonical_section) & set(operational_section):
            raise ValueError(
                f"canonical {section} receipt already contains bank provenance"
            )
        canonical_section.update(operational_section)
    return canonical


def _frame_row_counts(frame: Frame) -> dict[str, int]:
    return {entity: int(frame.n(entity)) for entity in frame.entities}


def _frame_schema_payload(frame: Frame) -> dict[str, object]:
    return {
        "entities": {
            entity: [
                {"name": str(column), "dtype": str(frame.table(entity)[column].dtype)}
                for column in frame.table(entity).columns
            ]
            for entity in frame.entities
        },
        "links": {
            link: [
                {"name": str(column), "dtype": str(frame.link(link)[column].dtype)}
                for column in frame.link(link).columns
            ]
            for link in frame.links
        },
        "weighted_entities": {
            entity: frame.weights_for(entity).kind.value
            for entity in frame.weighted_entities
        },
    }


#: Checkpoint stages written after the pre-clone source operators ran, whose
#: person table must therefore carry every eligibility output.
_POST_SOURCE_OPERATOR_CHECKPOINT_STAGES = frozenset({"transferred", "simulated"})
_RELATIONSHIP_OPERATOR_CHECKPOINT_STAGES = frozenset(
    {"assembled", "transferred", "simulated"}
)


def _checkpoint_missing_person_outputs(
    manifest: Mapping[str, object], *, stage: str
) -> list[str]:
    """Outputs a pre-#884 or pre-#38 checkpoint lacks.

    A checkpoint written before microcosm#884 carries the other eligibility
    outputs but not the parent ids; resuming from it would build without
    them where a fresh run would build with them. Similarly, microcosm#38
    added ``is_unmarried_partner_of_household_head`` to ``relationship_inputs``
    at assembly time, so any assembled/transferred/simulated checkpoint that
    already carries ``is_household_head`` without the partner flag is stale.
    """

    if stage not in _RELATIONSHIP_OPERATOR_CHECKPOINT_STAGES:
        return []
    schema = manifest.get("frame_schema")
    entities = schema.get("entities") if isinstance(schema, Mapping) else None
    person = entities.get("person") if isinstance(entities, Mapping) else None
    if not isinstance(person, list):
        return []
    present = {
        str(column.get("name")) for column in person if isinstance(column, Mapping)
    }
    missing: list[str] = []
    if "is_household_head" in present and US_UNMARRIED_PARTNER_FLAG not in present:
        missing.append(US_UNMARRIED_PARTNER_FLAG)
    if stage in _POST_SOURCE_OPERATOR_CHECKPOINT_STAGES:
        legacy = [
            column
            for column in US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS
            if column not in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS
        ]
        if all(column in present for column in legacy):
            missing.extend(
                column
                for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS
                if column not in present
            )
    return missing


def _validate_checkpoint_frame(
    frame: Frame,
    *,
    stage: str,
    row_counts: object,
    frame_schema: object,
) -> None:
    if frame.schema != US_SCHEMA:
        raise ValueError(f"{stage} checkpoint does not carry the US entity schema")
    if row_counts != _frame_row_counts(frame):
        raise ValueError(
            f"{stage} checkpoint row counts changed: got {_frame_row_counts(frame)}, "
            f"expected {row_counts!r}"
        )
    if frame_schema != _frame_schema_payload(frame):
        raise ValueError(f"{stage} checkpoint table schema changed")
    validate_assembly_provenance(
        frame,
        boundary=f"pool {stage} checkpoint load",
    )


def _without_simulation_output(frame: Frame) -> Frame:
    person = frame.table("person")
    if _POOL_SIMULATION_OUTPUT_COLUMN not in person:
        raise ValueError("simulated checkpoint is missing ephemeral person.ssi output")
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = person.drop(columns=[_POOL_SIMULATION_OUTPUT_COLUMN])
    tables.update({link: frame.link(link) for link in frame.links})
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _assert_simulation_checkpoint_pair(
    persistent: Frame,
    evaluation: Frame,
) -> None:
    """Prove the evaluation checkpoint is exactly pool inputs plus SSI."""

    if persistent.schema != evaluation.schema:
        raise ValueError("Simulation checkpoint changed the pool entity schema.")
    if (
        persistent.entities != evaluation.entities
        or persistent.links != evaluation.links
    ):
        raise ValueError("Simulation checkpoint changed pool table membership.")
    for entity in persistent.entities:
        expected = persistent.table(entity)
        observed = evaluation.table(entity)
        if entity == "person":
            if _POOL_SIMULATION_OUTPUT_COLUMN not in observed:
                raise ValueError(
                    "Simulation checkpoint evaluation is missing person.ssi."
                )
            observed = observed.drop(columns=[_POOL_SIMULATION_OUTPUT_COLUMN])
        pd.testing.assert_frame_equal(
            observed,
            expected,
            check_dtype=True,
            check_exact=True,
        )
    for link in persistent.links:
        pd.testing.assert_frame_equal(
            evaluation.link(link),
            persistent.link(link),
            check_dtype=True,
            check_exact=True,
        )
    if persistent.weighted_entities != evaluation.weighted_entities:
        raise ValueError("Simulation checkpoint changed weighted entities.")
    for entity in persistent.weighted_entities:
        before = persistent.weights_for(entity)
        after = evaluation.weights_for(entity)
        if before.kind != after.kind or not np.array_equal(before.values, after.values):
            raise ValueError(f"Simulation checkpoint changed {entity!r} weights.")
    pd.testing.assert_series_equal(
        evaluation.strata,
        persistent.strata,
        check_dtype=True,
        check_exact=True,
    )
    if evaluation.mass_log != persistent.mass_log:
        raise ValueError("Simulation checkpoint changed the pool mass log.")
    if _json_ready(evaluation.metadata) != _json_ready(persistent.metadata):
        raise ValueError("Simulation checkpoint changed the assembly metadata.")


def _initialize_or_resume_primary_qrf(
    frame: Frame,
    donor: pd.DataFrame,
    checkpoint_dir: Path,
    *,
    input_binding: Mapping[str, object],
) -> str:
    manifest_path = _primary_qrf_manifest_path(checkpoint_dir)
    binding_path = _primary_qrf_input_binding_path(checkpoint_dir)
    expected_binding = _json_ready(input_binding)
    if manifest_path.is_file():
        if not binding_path.is_file():
            raise ValueError(
                "Primary QRF checkpoint has no pool-input provenance binding: "
                f"{binding_path}."
            )
        observed_binding = _read_json_object(binding_path)
        if observed_binding != expected_binding:
            raise ValueError(
                "Primary QRF checkpoint input binding differs from the verified "
                "pool inputs; refusing to reuse stale predictions."
            )
        return "resumed"
    if checkpoint_dir.exists():
        if not checkpoint_dir.is_dir():
            raise ValueError(
                "Primary QRF checkpoint path exists but is not a directory: "
                f"{checkpoint_dir}."
            )
        if any(checkpoint_dir.iterdir()):
            raise ValueError(
                "Primary QRF checkpoint directory is nonempty but has no bound "
                f"manifest: {checkpoint_dir}."
            )
    initialize_primary_puf_qrf_chain(
        frame,
        donor,
        checkpoint_dir,
        seed=POOL_RANDOM_SEED,
        n_estimators=_PRIMARY_QRF_N_ESTIMATORS,
    )
    _atomic_write_json(binding_path, input_binding)
    return "initialized"


def _impute_pool(
    frame: Frame,
    *,
    puf_donor: pd.DataFrame,
    primary_qrf_checkpoint_dir: Path,
    acs_transfer_checkpoint_dir: Path,
    checkpoint_identity: Mapping[str, object],
    checkpoint_input_binding: Mapping[str, object],
) -> PoolStageOutput:
    current_base_identity_sha256 = _pool_checkpoint_identity_sha256(checkpoint_identity)
    primary_qrf_identity_routing = _identity_routed_bank_open_receipt(
        primary_qrf_checkpoint_dir,
        current_base_identity_sha256=current_base_identity_sha256,
    )
    qrf_resume_status = _initialize_or_resume_primary_qrf(
        frame,
        puf_donor,
        primary_qrf_checkpoint_dir,
        input_binding=checkpoint_input_binding,
    )
    run_primary_puf_qrf_chain(primary_qrf_checkpoint_dir)

    tail_bound_diagnostics: list[dict[str, object]] = []
    with_primary_detail, primary_weight_kind = finalize_primary_puf_qrf_chain(
        frame,
        primary_qrf_checkpoint_dir,
        tail_bound_diagnostics=tail_bound_diagnostics,
    )
    with_tail, tail_receipt = transfer_puf_capital_gains_tail(
        with_primary_detail,
        puf_donor,
        seed=POOL_RANDOM_SEED,
    )
    validate_puf_capital_gains_tail_manifest(tail_receipt)
    tail_ceiling = tail_receipt["tail_distribution_receipts"]["frame_after_stage"]
    if not tail_ceiling["positive_mass_five_x_target_exceeded"]:
        raise ValueError(
            "PUF capital-gains tail transfer did not clear its declared "
            "five-times positive-mass target: "
            f"{tail_ceiling['positive_mass_five_x_ceiling']} <= "
            f"{tail_ceiling['positive_mass_five_x_target']}."
        )
    source_completion = complete_multispine_source_inputs(with_tail)
    transfer_families = pool_transfer_target_families()
    acs_transfer_identity_routing = _identity_routed_bank_open_receipt(
        acs_transfer_checkpoint_dir,
        current_base_identity_sha256=current_base_identity_sha256,
    )
    target_bank = AcsTransferTargetBankStore(
        acs_transfer_checkpoint_dir,
        identity=_pool_checkpoint_stage_identity(
            checkpoint_identity,
            "transferred",
        ),
    )
    transferred = transfer_acs_inputs(
        source_completion.frame,
        source_completion.frame,
        target_families=transfer_families,
        donor_channel=ACS_DONOR_CHANNEL_AUTO,
        seed=POOL_RANDOM_SEED,
        n_estimators=_ACS_TRANSFER_N_ESTIMATORS,
        max_targets_per_fit=DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
        target_bank=target_bank,
    )

    finalized, removals = finalize_pool_retirement_transfers(
        source_completion.frame, transferred.frame
    )
    fit_records = (
        FitWeightRecord(US_PUF_SUPPORT_FIT_NAME, primary_weight_kind),
        *transferred.fit_records,
    )
    # The pool's weights-audit stage, which the legacy two-spine path runs
    # too: a failure stops the build here.
    weights_audit = pool_check_verdicts(
        run_stage("pool.weights_audit", fit_weight_records=list(fit_records))
    )["us_pool_weights_audit"]

    qrf_manifest_path = _primary_qrf_manifest_path(primary_qrf_checkpoint_dir)
    qrf_binding_path = _primary_qrf_input_binding_path(primary_qrf_checkpoint_dir)
    target_bank_receipt = target_bank.receipt()
    if "identity_routing" in target_bank_receipt:
        raise ValueError(
            "ACS transfer target-bank receipt already has identity routing."
        )
    target_bank_receipt["identity_routing"] = acs_transfer_identity_routing
    return PoolStageOutput(
        finalized,
        {
            "source_operator_chain": {
                "post_primary_completion": dict(source_completion.receipt),
            },
            "primary_puf_qrf": {
                "resume_status": qrf_resume_status,
                "identity_routing": primary_qrf_identity_routing,
                "checkpoint_manifest": _read_json_object(qrf_manifest_path),
                "checkpoint_manifest_sha256": _file_sha256(qrf_manifest_path),
                "input_binding": _read_json_object(qrf_binding_path),
                "input_binding_sha256": _file_sha256(qrf_binding_path),
                "n_estimators": _PRIMARY_QRF_N_ESTIMATORS,
                "tail_bound_diagnostics": tail_bound_diagnostics,
            },
            "puf_capital_gains_tail_transfer": tail_receipt,
            "acs_qrf_transfer": {
                "acs_retirement_removals": removals,
                "target_families": transfer_families,
                "n_estimators": _ACS_TRANSFER_N_ESTIMATORS,
                "max_targets_per_fit": DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
                "resolved_donor_channel": transferred.resolved_donor_channel,
                "imputed_inputs": list(transferred.imputed_inputs),
                "fit_records": list(transferred.fit_records),
                "deferred_inputs": list(transferred.deferred_inputs),
                "target_bank": target_bank_receipt,
            },
            "weights_audit": GateReport((weights_audit,)).to_manifest(),
        },
    )


def _pool_hours_worked_check(frame: Frame) -> GateResult:
    """The pool's hours-worked stage, on the frame the pre-clone preparation's
    hours-worked operator produced. A failure stops the build here.

    ``prepare_multispine_source_inputs_for_clone`` takes it as an argument:
    its module is in the shared checks' binding digest, which the check
    runner's imports would grow.
    """

    return pool_check_verdicts(run_stage("pool.hours_worked", frame))[
        "us_pool_hours_worked"
    ]


def _prepare_pool_clone_inputs(
    frame: Frame,
    *,
    acs_rent_donor: pd.DataFrame,
    acs_bedroom_donor: pd.DataFrame | None,
) -> PoolStageOutput:
    """The pre-clone preparation with the pool's hours-worked stage. A
    failed hours-worked check stops it only when the pool's check run
    enforces (``--checks enforce``)."""

    return prepare_multispine_source_inputs_for_clone(
        frame,
        acs_rent_donor=acs_rent_donor,
        hours_worked_check=_pool_hours_worked_check,
        enforcing=_pool_run_enforces(),
        **(
            {"acs_bedroom_donor": acs_bedroom_donor}
            if acs_bedroom_donor is not None
            else {}
        ),
    )


def _pool_run_enforces() -> bool:
    """Whether the pool's open check run enforces its checks (``--checks
    enforce``), as a build with none open does."""

    try:
        run = current_check_run(US_POOL_PART)
    except RuntimeError:
        return True
    return run.mode == "enforce"


def _location_verdicts_admitted(passed: object, gates_passed: Sequence[object]) -> bool:
    """Whether a location receipt's verdicts may stand: every one passed, or,
    on a run that doesn't enforce (``--checks report``), which goes on past a
    failed location check, failed verdicts the receipt records consistently,
    its own ``passed`` being whether every one of its gates passed."""

    verdicts = (passed, *gates_passed)
    if not all(isinstance(verdict, bool) for verdict in verdicts):
        return False
    if all(verdicts):
        return True
    return passed == all(gates_passed) and not _pool_run_enforces()


def _report_run_failed_verdicts(
    run: CheckRun, *, held: Iterable[GateResult]
) -> tuple[GateResult, ...]:
    """The failed verdicts a finished ``--checks report`` run went on past.

    They are the verdicts of the outcomes that would have stopped an
    enforcing run (:meth:`CheckRun.report_block`), carried stages included,
    under the pool's record names, other than those ``held`` holds: the
    pool's own end verdicts, which decide whether it is ready. Empty on an
    enforcing run, which stops at such a stage, and on a ``report`` run where
    none failed.
    """

    stop = run.report_block()
    if stop is None:
        return ()
    held_names = {verdict.name for verdict in held}
    failed: dict[str, GateResult] = {}
    for stage in stop.results:
        verdicts = pool_check_verdicts(stage)
        for entry_id in stage.blocking:
            verdict = verdicts[entry_id]
            if verdict.name not in held_names:
                failed.setdefault(verdict.name, verdict)
    return tuple(failed.values())


def _with_report_failures[PoolResult: (StackedPoolBuildResult, MultispinePoolResult)](
    result: PoolResult, failed: Sequence[GateResult]
) -> PoolResult:
    """``result`` with the failed verdicts a ``--checks report`` run went on
    past (:func:`_report_run_failed_verdicts`) beside its end verdicts, so
    the pool is not ready and its manifest's ``agreement_gate`` lists them.
    ``result`` itself when there are none."""

    if not failed:
        return result
    if isinstance(result, StackedPoolBuildResult):
        return replace(result, terminal_gates=(*result.terminal_gates, *failed))
    return replace(result, report_failures=(*result.report_failures, *failed))


def _print_report_failures(run: CheckRun) -> None:
    """Under ``--checks report``, name the failed checks the pool went on
    past, as the stop an enforcing run would have raised."""

    stop = run.report_block()
    if stop is not None:
        print(f"--checks report recorded failed checks and went on: {stop}")


def _pool_legacy_spine_agreement(frame: Frame) -> GateResult:
    """The legacy two-spine path's end stage, its spine agreement on the
    simulated frame, which ``run_multispine_pool_path`` takes as an argument.
    A failure marks the pool not ready."""

    try:
        end: StageResult | StageBlockedError = run_stage(
            "pool.end", frame, spine_agreement_registry=POOL_SPINE_AGREEMENT_REGISTRY
        )
    except StageBlockedError as blocked:
        end = blocked
    return pool_end_verdicts(end)["us_pool_legacy_spine_agreement"]


def build_multispine_pool(
    asec: Frame | None,
    acs: Frame | None,
    *,
    puf_donor: pd.DataFrame | None,
    acs_rent_donor: pd.DataFrame | None = None,
    acs_bedroom_donor: pd.DataFrame | None = None,
    primary_qrf_checkpoint_dir: Path,
    acs_transfer_checkpoint_dir: Path | None = None,
    checkpoint_identity: Mapping[str, object] | None = None,
    checkpoint_input_binding: Mapping[str, object] | None = None,
    source_native_inputs: Mapping[
        str,
        Mapping[str, Mapping[str, Any]],
    ]
    | None = None,
    prepare_clone: PoolOperator | None = None,
    impute: PoolOperator | None = None,
    derive: PoolOperator = derive_multispine_pool_inputs,
    seed: PoolOperator = seed_multispine_pool_inputs,
    simulate: PoolOperator = materialize_multispine_agreement_outputs,
    checkpoint: Callable[[MultispinePoolCheckpoint], None] | None = None,
    resume: MultispinePoolCheckpoint | None = None,
) -> MultispinePoolResult:
    """Run the production pool path, with injectable operators for fixtures.

    Production callers omit all operator overrides. The terminal agreement
    gate is intentionally not injectable here, so this wiring can never alter
    its registry or fixed tolerances.
    """

    if resume is None:
        if not isinstance(asec, Frame) or not isinstance(acs, Frame):
            raise TypeError("Fresh pool builds require ASEC and ACS Frames.")
        native_inputs = source_native_inputs or {}
        assert_operator_free_source_frame(
            asec,
            label="ASEC raw-stage pool input",
            native_inputs=native_inputs.get("asec"),
        )
        assert_operator_free_source_frame(
            acs,
            label="ACS native-mapped pool input",
            native_inputs=native_inputs.get("acs"),
        )
    if impute is None:
        impute_will_run = resume is None or resume.stage == "assembled"
        clone_preparation_will_run = impute_will_run
        if impute_will_run and checkpoint_input_binding is None:
            raise ValueError(
                "Production pool imputation requires a verified checkpoint "
                "input binding."
            )
        if impute_will_run and (
            acs_transfer_checkpoint_dir is None or checkpoint_identity is None
        ):
            raise ValueError(
                "Production pool imputation requires an identity-bound ACS "
                "transfer checkpoint directory."
            )
        if impute_will_run and puf_donor is None:
            raise ValueError("Production pool imputation requires the PUF donor.")
        if clone_preparation_will_run and acs_rent_donor is None:
            raise ValueError(
                "Production pool imputation requires the canonical ACS rent donor."
            )

        # Direct callers can supply a donor without running the CLI loader.
        if impute_will_run:
            preflight_puf_capital_gains_tail(puf_donor)

        def impute_operator(frame: Frame) -> PoolStageOutput:
            if (
                puf_donor is None
                or acs_transfer_checkpoint_dir is None
                or checkpoint_identity is None
                or checkpoint_input_binding is None
            ):
                raise AssertionError("Pool imputation dependencies were not loaded.")
            return _impute_pool(
                frame,
                puf_donor=puf_donor,
                primary_qrf_checkpoint_dir=primary_qrf_checkpoint_dir,
                acs_transfer_checkpoint_dir=acs_transfer_checkpoint_dir,
                checkpoint_identity=checkpoint_identity,
                checkpoint_input_binding=checkpoint_input_binding,
            )

        if prepare_clone is not None:
            prepare_clone_operator = prepare_clone
        elif clone_preparation_will_run:
            if acs_rent_donor is None:  # pragma: no cover - validated above
                raise AssertionError("ACS rent donor was not loaded.")

            def prepare_clone_operator(frame: Frame) -> PoolStageOutput:
                return _prepare_pool_clone_inputs(
                    frame,
                    acs_rent_donor=acs_rent_donor,
                    acs_bedroom_donor=acs_bedroom_donor,
                )

        else:
            prepare_clone_operator = None

    else:
        impute_operator = impute
        prepare_clone_operator = prepare_clone
    return run_multispine_pool_path(
        asec,
        acs,
        prepare_clone=prepare_clone_operator,
        impute=impute_operator,
        derive=derive,
        seed=seed,
        simulate=simulate,
        agreement_gate=_pool_legacy_spine_agreement,
        checkpoint=checkpoint,
        resume=resume,
    )


def _stacked_direction_bank_identity(
    checkpoint_identity: Mapping[str, object],
    *,
    direction_name: str,
) -> dict[str, object]:
    return {
        **_pool_checkpoint_stage_identity(checkpoint_identity, "transferred"),
        "stacked_gap_fill_direction": direction_name,
    }


def _stacked_late_producer_bank_identity(
    checkpoint_identity: Mapping[str, object],
    *,
    producer_name: str,
    entity: str,
    family: str,
    ordered_targets: tuple[str, ...],
) -> dict[str, object]:
    schedule = us_late_producer_schedule_receipt()
    return {
        **_pool_checkpoint_stage_identity(checkpoint_identity, "transferred"),
        "stacked_transfer_stage": "late_producer_dag",
        "late_producer_dag_sha256": schedule["schedule_sha256"],
        "late_producer_schedule_sha256": schedule["payload_sha256"],
        "late_producer": {
            "name": producer_name,
            "entity": entity,
            "family": family,
            "ordered_targets": list(ordered_targets),
        },
    }


def _stacked_tail_manifest(
    stage_receipts: Mapping[str, Mapping[str, object]],
) -> Mapping[str, object]:
    impute = stage_receipts.get("impute")
    if not isinstance(impute, Mapping):
        raise ValueError("Stacked transferred receipts have no impute object.")
    manifest = impute.get("puf_capital_gains_tail_transfer")
    if not isinstance(manifest, Mapping):
        raise ValueError(
            "Stacked transferred receipts have no capital-gains-tail manifest."
        )
    validate_puf_capital_gains_tail_manifest(manifest)
    return manifest


def _validate_stacked_post_puf_stage_receipt(
    frame: Frame,
    stage_receipts: Mapping[str, Mapping[str, object]],
    *,
    boundary: str,
    transition_authority_sha256: str | None,
    require_live_output: bool,
) -> None:
    """Require the complete DAG proof and both exact compatibility aliases."""

    impute = stage_receipts.get("impute")
    if not isinstance(impute, Mapping):
        raise ValueError(
            f"{boundary}: stacked transferred receipts have no impute object."
        )
    dag_receipt = impute.get("stacked_late_producer_dag")
    if not isinstance(dag_receipt, Mapping):
        raise ValueError(
            f"{boundary}: stacked transferred receipts have no late-producer "
            "DAG object."
        )
    # Authenticate the canonical execution proof before consulting the
    # independently propagated live-frame anchor. This keeps malformed DAGs
    # attributable to their receipt defect even when their authority carrier
    # is also absent or corrupt.
    validate_stacked_late_producer_receipt(dag_receipt, boundary=boundary)
    if not isinstance(transition_authority_sha256, str):
        raise ValueError(
            f"{boundary}: independently carried late-producer transition "
            "authority is absent."
        )
    if require_live_output:
        validate_stacked_late_producer_receipt(
            dag_receipt,
            boundary=boundary,
            frame=frame,
            expected_transition_authority_sha256=(transition_authority_sha256),
        )
    else:
        validate_stacked_late_producer_transition_authority(
            frame,
            dag_receipt,
            boundary=boundary,
            expected_transition_authority_sha256=(transition_authority_sha256),
        )
    transfer_receipt = impute.get("stacked_post_puf_transfer")
    if not isinstance(transfer_receipt, Mapping):
        raise ValueError(
            f"{boundary}: stacked transferred receipts have no post-PUF "
            "transfer object."
        )
    if _json_ready(transfer_receipt) != _json_ready(
        dag_receipt.get("post_puf_transfer")
    ):
        raise ValueError(
            f"{boundary}: stacked post-PUF transfer alias differs from the "
            "late-producer DAG proof."
        )
    source_chain = impute.get("source_operator_chain")
    source_alias = (
        source_chain.get("late_dag_completion")
        if isinstance(source_chain, Mapping)
        else None
    )
    if _json_ready(source_alias) != _json_ready(dag_receipt.get("source_completion")):
        raise ValueError(
            f"{boundary}: stacked source-completion alias differs from the "
            "late-producer DAG proof."
        )


def _qbi_receipt_from_stage_receipts(
    stage_receipts: Mapping[str, Mapping[str, object]],
    *,
    route: str,
    boundary: str,
) -> Mapping[str, object]:
    """Resolve the exact legacy or stacked QBI receipt path without fallback."""

    derive = stage_receipts.get("derive")
    if not isinstance(derive, Mapping):
        raise ValueError(f"{boundary}: stage receipts have no derive object.")
    if route == "legacy":
        if "pool_derivation" in derive:
            raise ValueError(
                f"{boundary}: legacy QBI receipt used the stacked derive route."
            )
        receipt = derive.get("qbi_input_reconciliation")
    elif route == "stacked":
        pool_derivation = derive.get("pool_derivation")
        if not isinstance(pool_derivation, Mapping):
            raise ValueError(
                f"{boundary}: stacked derive receipts have no pool_derivation object."
            )
        if "qbi_input_reconciliation" in derive:
            raise ValueError(
                f"{boundary}: stacked QBI receipt also appears at the legacy route."
            )
        receipt = pool_derivation.get("qbi_input_reconciliation")
    else:  # pragma: no cover - internal callers pass a literal
        raise ValueError(f"{boundary}: unknown QBI receipt route {route!r}.")
    if not isinstance(receipt, Mapping):
        raise ValueError(
            f"{boundary}: stage receipts have no QBI reconciliation object."
        )
    return receipt


def _validate_qbi_stage_receipt(
    frame: Frame,
    stage_receipts: Mapping[str, Mapping[str, object]],
    *,
    route: str,
    boundary: str,
    transition_authority_sha256: str | None,
) -> None:
    receipt = _qbi_receipt_from_stage_receipts(
        stage_receipts,
        route=route,
        boundary=boundary,
    )
    validate_us_qbi_reconciliation_live_output(
        frame,
        receipt,
        boundary=boundary,
        expected_transition_authority_sha256=transition_authority_sha256,
        allowed_post_reconciliation_person_columns=(
            us_qbi_post_reconciliation_person_columns(stage_receipts.get("seed"))
        ),
    )


def _checkpoint_qbi_route(base_identity: Mapping[str, object]) -> str | None:
    artifact_kind = base_identity.get("artifact_kind")
    if artifact_kind == "populace_us_multispine_pool_checkpoint_identity":
        return "legacy"
    if artifact_kind == "populace_us_stacked_pool_checkpoint_identity":
        return "stacked"
    return None


def _emit_stacked_checkpoint(
    callback: Callable[[MultispinePoolCheckpoint], None] | None,
    *,
    stage: str,
    frame: Frame,
    assembly_receipt: Mapping[str, object],
    stage_receipts: Mapping[str, Mapping[str, object]],
    simulation_frame: Frame | None = None,
    qbi_transition_authority_sha256: str | None = None,
    late_producer_transition_authority_sha256: str | None = None,
) -> None:
    _validate_checkpoint_receipt_prefix(
        stage,
        stage_receipts,
        stacked=True,
    )
    if stage in {"transferred", "simulated"}:
        _validate_stacked_post_puf_stage_receipt(
            frame,
            stage_receipts,
            boundary=f"stacked {stage} checkpoint emission",
            transition_authority_sha256=(late_producer_transition_authority_sha256),
            require_live_output=stage == "transferred",
        )
    if stage == "simulated":
        _validate_qbi_stage_receipt(
            frame,
            stage_receipts,
            route="stacked",
            boundary="stacked simulated checkpoint emission",
            transition_authority_sha256=qbi_transition_authority_sha256,
        )
    if callback is None:
        return
    callback(
        MultispinePoolCheckpoint(
            stage=stage,
            frame=frame,
            assembly_receipt=dict(assembly_receipt),
            stage_receipts={
                name: dict(receipt) for name, receipt in stage_receipts.items()
            },
            simulation_frame=simulation_frame,
            qbi_transition_authority_sha256=(qbi_transition_authority_sha256),
            late_producer_transition_authority_sha256=(
                late_producer_transition_authority_sha256
            ),
        )
    )


def build_stacked_pool(
    assembled: Frame,
    *,
    expected_stack_receipt: Mapping[str, object],
    geography_assignment_receipt: Mapping[str, object] | None,
    geography_target_districts: tuple[int, ...],
    release_id: str,
    puf_donor: pd.DataFrame | None,
    acs_rent_donor: pd.DataFrame | None,
    acs_bedroom_donor: pd.DataFrame | None = None,
    primary_qrf_checkpoint_dir: Path,
    acs_transfer_checkpoint_dir: Path,
    checkpoint_identity: Mapping[str, object],
    clone_attachment_fraction: float,
    clone_attachment_seed: int,
    checkpoint: Callable[[MultispinePoolCheckpoint], None] | None = None,
    resume: MultispinePoolCheckpoint | None = None,
    phase_reached: Callable[[str], None] | None = None,
) -> StackedPoolBuildResult:
    """Run the fixed stacked production pipeline across #599 boundaries."""

    if not _STACKED_RELEASE_ID_PATTERN.fullmatch(release_id):
        raise ValueError(f"Invalid stacked release ID {release_id!r}.")

    def mark_phase(name: str) -> None:
        if phase_reached is not None:
            phase_reached(name)

    current_stack_receipt = validate_stacked_spine_frame(
        assembled,
        boundary="stacked pool fresh assembly",
    )
    if _json_ready(current_stack_receipt) != _json_ready(expected_stack_receipt):
        raise ValueError("Fresh stacked assembly receipt changed before execution.")
    # The checkpoint identity binds the run's geography contract; a block_v1
    # identity admits only its own block-location receipt (legacy identities,
    # and the empty identity some callers pass, keep the legacy checks).
    identity_geography = checkpoint_identity.get("geography_assignment")
    configured_geography_contract = (
        identity_geography if isinstance(identity_geography, Mapping) else None
    )

    if resume is None:
        if not isinstance(geography_assignment_receipt, Mapping):
            raise ValueError(
                "A cold stacked build requires its live geography assignment receipt."
            )
        _validate_stacked_geography_assignment_receipt(
            assembled,
            geography_assignment_receipt,
            target_districts=geography_target_districts,
            boundary="stacked pool fresh assembly",
            require_exact_assembled_rows=True,
            configured_contract=configured_geography_contract,
        )
        current = canonicalize_frame_string_dtypes(
            assembled,
            boundary="stacked pool assembled checkpoint",
            in_place=True,
        )
        assembly_receipt = current.metadata[SPINE_ASSEMBLY_MANIFEST_KEY]
        receipts: dict[str, Mapping[str, object]] = {
            "geography_assignment": dict(geography_assignment_receipt)
        }
        qbi_transition_authority_sha256: str | None = None
        late_producer_transition_authority_sha256: str | None = None
        resume_stage: str | None = None
        _emit_stacked_checkpoint(
            checkpoint,
            stage="assembled",
            frame=current,
            assembly_receipt=assembly_receipt,
            stage_receipts=receipts,
        )
        mark_phase("assembled")
    else:
        if geography_assignment_receipt is not None:
            raise ValueError(
                "A resumed stacked build must use its checkpointed geography "
                "assignment receipt rather than redraw geography."
            )
        current = canonicalize_frame_string_dtypes(
            resume.frame,
            boundary=f"stacked pool {resume.stage} resume",
        )
        live_stack_receipt = validate_stacked_spine_frame(
            current,
            boundary=f"stacked pool {resume.stage} resume",
        )
        if _json_ready(live_stack_receipt) != _json_ready(expected_stack_receipt):
            raise ValueError(
                f"Stacked {resume.stage!r} checkpoint manifest differs from the "
                "freshly reconstructed stack identity."
            )
        assembly_receipt = current.metadata[SPINE_ASSEMBLY_MANIFEST_KEY]
        if _json_ready(assembly_receipt) != _json_ready(resume.assembly_receipt):
            raise ValueError(
                f"Stacked {resume.stage!r} checkpoint assembly receipt changed."
            )
        receipts = {
            name: dict(receipt) for name, receipt in resume.stage_receipts.items()
        }
        resumed_geography_receipt = receipts.get("geography_assignment")
        if not isinstance(resumed_geography_receipt, Mapping):
            raise ValueError(
                f"Stacked {resume.stage!r} checkpoint has no geography "
                "assignment receipt."
            )
        _validate_stacked_geography_assignment_receipt(
            current,
            resumed_geography_receipt,
            target_districts=geography_target_districts,
            boundary=f"stacked pool {resume.stage} resume",
            require_exact_assembled_rows=resume.stage == "assembled",
            configured_contract=configured_geography_contract,
        )
        qbi_transition_authority_sha256 = resume.qbi_transition_authority_sha256
        late_producer_transition_authority_sha256 = (
            resume.late_producer_transition_authority_sha256
        )
        resume_stage = resume.stage
        if resume_stage in {"transferred", "simulated"}:
            _validate_stacked_post_puf_stage_receipt(
                current,
                receipts,
                boundary=f"stacked {resume_stage} checkpoint resume",
                transition_authority_sha256=(late_producer_transition_authority_sha256),
                require_live_output=resume_stage == "transferred",
            )
        if resume_stage == "simulated":
            _validate_qbi_stage_receipt(
                current,
                receipts,
                route="stacked",
                boundary="stacked simulated checkpoint resume",
                transition_authority_sha256=(qbi_transition_authority_sha256),
            )
        for completed_phase in (
            "assembled",
            *(
                ("source_prepared", "gap_filled", "puf_passed", "transferred")
                if resume.stage in {"transferred", "simulated"}
                else ()
            ),
            *(
                ("derived", "seeded", "simulated")
                if resume.stage == "simulated"
                else ()
            ),
        ):
            mark_phase(completed_phase)

    if resume_stage in {None, "assembled"}:
        if not isinstance(puf_donor, pd.DataFrame):
            raise TypeError(
                "A cold or assembled-resume stacked build requires the full "
                "PUF donor DataFrame."
            )
        if not isinstance(acs_rent_donor, pd.DataFrame):
            raise TypeError(
                "A cold or assembled-resume stacked build requires the canonical "
                "ACS rent donor."
            )
        # Gap filling fits models before the primary PUF callback runs.
        preflight_puf_capital_gains_tail(puf_donor)
        prepared = _prepare_pool_clone_inputs(
            current,
            acs_rent_donor=acs_rent_donor,
            acs_bedroom_donor=acs_bedroom_donor,
        )
        validate_stacked_spine_frame(
            prepared.frame,
            boundary="stacked pool source preparation output",
        )
        mark_phase("source_prepared")

        current_base_identity_sha256 = _pool_checkpoint_identity_sha256(
            checkpoint_identity
        )
        gap_fill_identity_routing = _identity_routed_bank_open_receipt(
            acs_transfer_checkpoint_dir,
            current_base_identity_sha256=current_base_identity_sha256,
        )
        target_banks: dict[str, AcsTransferTargetBankStore] = {}
        for direction in stacked_gap_fill_plan():
            target_banks[direction.name] = AcsTransferTargetBankStore(
                acs_transfer_checkpoint_dir / direction.name,
                identity=_stacked_direction_bank_identity(
                    checkpoint_identity,
                    direction_name=direction.name,
                ),
            )
        gap_filled = gap_fill_stacked_spine(
            prepared.frame,
            seed=POOL_RANDOM_SEED,
            n_estimators=_ACS_TRANSFER_N_ESTIMATORS,
            max_targets_per_fit=DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
            target_banks=target_banks,
        )
        mark_phase("gap_filled")

        fit_records: list[FitWeightRecord] = []
        for transfer in gap_filled.transfer_results.values():
            fit_records.extend(transfer.fit_records)
        tail_bound_diagnostics: list[dict[str, object]] = []
        primary_qrf_identity_routing = _identity_routed_bank_open_receipt(
            primary_qrf_checkpoint_dir,
            current_base_identity_sha256=current_base_identity_sha256,
        )
        late_target_banks = {
            group.name: AcsTransferTargetBankStore(
                acs_transfer_checkpoint_dir
                / "late_producer_dag"
                / group.entity
                / group.family,
                identity=_stacked_late_producer_bank_identity(
                    checkpoint_identity,
                    producer_name=group.name,
                    entity=group.entity,
                    family=group.family,
                    ordered_targets=group.targets,
                ),
            )
            for group in CANONICAL_US_LATE_TRANSFER_GROUPS
        }

        def primary_puf_producer(primary_input: Frame):
            produced = run_stacked_puf_pass(
                primary_input,
                puf_donor,
                clone_attachment_fraction=clone_attachment_fraction,
                clone_attachment_seed=clone_attachment_seed,
                seed=POOL_RANDOM_SEED,
                n_estimators=_PRIMARY_QRF_N_ESTIMATORS,
                fit_records=fit_records,
                tail_bound_diagnostics=tail_bound_diagnostics,
                primary_qrf_checkpoint_dir=primary_qrf_checkpoint_dir,
                primary_qrf_input_binding=primary_qrf_input_binding,
            )
            produced_tail = produced.receipt.get("puf_capital_gains_tail_transfer")
            if not isinstance(produced_tail, Mapping):
                raise ValueError("Stacked PUF pass emitted no tail manifest.")
            validate_puf_capital_gains_tail_manifest(produced_tail)
            if not isinstance(produced.receipt.get("primary_puf_qrf"), Mapping):
                raise ValueError("Stacked PUF pass emitted no primary-QRF receipt.")
            mark_phase("puf_passed")
            return produced

        primary_resource_receipts = stacked_late_primary_resource_receipts(
            puf_donor,
            primary_qrf_checkpoint_identity_sha256=(current_base_identity_sha256),
            clone_attachment_fraction=clone_attachment_fraction,
            clone_attachment_seed=clone_attachment_seed,
            seed=POOL_RANDOM_SEED,
            n_estimators=_PRIMARY_QRF_N_ESTIMATORS,
            fit_records_enabled=True,
            tail_bound_diagnostics_enabled=True,
        )
        primary_qrf_input_binding = stacked_late_primary_checkpoint_input_binding(
            primary_resource_receipts
        )
        late_stage = run_stacked_late_producer_dag(
            gap_filled.frame,
            primary_puf_producer=primary_puf_producer,
            primary_resource_receipts=primary_resource_receipts,
            seed=POOL_RANDOM_SEED,
            n_estimators=_ACS_TRANSFER_N_ESTIMATORS,
            max_targets_per_fit=DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
            target_banks=late_target_banks,
        )
        late_producer_transition_authority_sha256 = (
            late_stage.transition_authority_sha256
        )
        validate_stacked_late_producer_receipt(
            late_stage.receipt,
            boundary="stacked cold-build late-producer DAG",
            frame=late_stage.frame,
            expected_transition_authority_sha256=(
                late_producer_transition_authority_sha256
            ),
        )
        puf_result = late_stage.primary_puf_result
        puf_receipt = dict(puf_result.receipt)
        primary_qrf_receipt = puf_receipt.pop("primary_puf_qrf")
        if not isinstance(primary_qrf_receipt, Mapping):
            raise ValueError("Stacked PUF pass emitted no primary-QRF receipt.")
        primary_qrf_receipt = dict(primary_qrf_receipt)
        primary_qrf_receipt["identity_routing"] = primary_qrf_identity_routing
        qrf_manifest_path = _primary_qrf_manifest_path(primary_qrf_checkpoint_dir)
        reported_manifest_path = primary_qrf_receipt.pop(
            "checkpoint_manifest",
            None,
        )
        if (
            reported_manifest_path is not None
            and Path(reported_manifest_path).resolve() != qrf_manifest_path.resolve()
        ):
            raise ValueError(
                "Stacked PUF pass reported a different primary-QRF manifest path."
            )
        primary_qrf_receipt.update(
            {
                "checkpoint_manifest_path": str(qrf_manifest_path.resolve()),
                "checkpoint_manifest_receipt": _read_json_object(qrf_manifest_path),
                "checkpoint_manifest_sha256": _file_sha256(qrf_manifest_path),
                "n_estimators": _PRIMARY_QRF_N_ESTIMATORS,
                "tail_bound_diagnostics": tail_bound_diagnostics,
            }
        )
        tail_manifest = puf_receipt.pop("puf_capital_gains_tail_transfer")
        if not isinstance(tail_manifest, Mapping):
            raise ValueError("Stacked PUF pass emitted no tail manifest.")
        validate_puf_capital_gains_tail_manifest(tail_manifest)
        post_puf_transfer_receipt = late_stage.receipt.get("post_puf_transfer")
        if not isinstance(post_puf_transfer_receipt, Mapping):
            raise ValueError(
                "Stacked late-producer DAG emitted no post-PUF transfer receipt."
            )
        fit_records.extend(late_stage.transfer_result.fit_records)
        # The pool's weights-audit stage: a failure stops the build here.
        weights_audit = pool_check_verdicts(
            run_stage("pool.weights_audit", fit_weight_records=list(fit_records))
        )["us_pool_weights_audit"]
        late_stage_preservation = assert_stacked_tail_cells_preserved(
            late_stage.frame,
            tail_manifest,
        )
        current = canonicalize_frame_string_dtypes(
            late_stage.frame,
            boundary="stacked pool transferred checkpoint",
            in_place=True,
        )
        validate_stacked_spine_frame(
            current,
            boundary="stacked pool transferred checkpoint",
        )
        receipts["impute"] = {
            "source_operator_chain": {
                "pre_gap_fill_preparation": dict(prepared.receipt),
                "late_dag_completion": dict(late_stage.source_completion_receipt),
            },
            "stacked_gap_fill": dict(gap_filled.receipt),
            "stacked_late_producer_dag": dict(late_stage.receipt),
            "stacked_post_puf_transfer": dict(post_puf_transfer_receipt),
            "primary_puf_qrf": primary_qrf_receipt,
            "puf_capital_gains_tail_transfer": dict(tail_manifest),
            "stacked_puf_pass": puf_receipt,
            "tail_preservation_after_late_producer_dag": late_stage_preservation,
            "acs_qrf_transfer": {
                "target_families": {
                    "early_gap_fill": _json_ready(CANONICAL_STACKED_GAP_FILL_SURFACE),
                    "post_puf_transfer": _json_ready(
                        CANONICAL_STACKED_POST_PUF_TRANSFER_SURFACE
                    ),
                },
                "n_estimators": _ACS_TRANSFER_N_ESTIMATORS,
                "max_targets_per_fit": DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
                "target_bank": {
                    "identity_routing": gap_fill_identity_routing,
                    "directions": {
                        name: bank.receipt()
                        for name, bank in sorted(target_banks.items())
                    },
                    "late_producer_groups": {
                        name: bank.receipt()
                        for name, bank in sorted(late_target_banks.items())
                    },
                },
            },
            "weights_audit": GateReport((weights_audit,)).to_manifest(),
        }
        _emit_stacked_checkpoint(
            checkpoint,
            stage="transferred",
            frame=current,
            assembly_receipt=assembly_receipt,
            stage_receipts=receipts,
            late_producer_transition_authority_sha256=(
                late_producer_transition_authority_sha256
            ),
        )
        mark_phase("transferred")
    else:
        validate_stacked_spine_frame(
            current,
            boundary=f"stacked pool {resume_stage} persistent resume",
        )

    tail_manifest = _stacked_tail_manifest(receipts)
    if resume_stage != "simulated":
        derivation_input, tail_derivation_receipt = prepare_stacked_tail_derivation(
            current
        )
        derived = derive_multispine_pool_inputs(derivation_input)
        qbi_transition_authority_sha256 = derived.qbi_transition_authority_sha256
        current = canonicalize_frame_string_dtypes(
            derived.frame,
            boundary="stacked pool derive output",
            in_place=True,
        )
        validate_stacked_spine_frame(current, boundary="stacked pool derive output")
        receipts["derive"] = {
            "tail_derivation_preparation": tail_derivation_receipt,
            "pool_derivation": dict(derived.receipt),
            "tail_preservation": assert_stacked_tail_cells_preserved(
                current,
                tail_manifest,
            ),
        }
        mark_phase("derived")

        seeded = seed_multispine_pool_inputs(current)
        current = canonicalize_frame_string_dtypes(
            seeded.frame,
            boundary="stacked pool seed output",
            in_place=True,
        )
        validate_stacked_spine_frame(current, boundary="stacked pool seed output")
        receipts["seed"] = {
            **dict(seeded.receipt),
            "tail_preservation": assert_stacked_tail_cells_preserved(
                current,
                tail_manifest,
            ),
        }
        mark_phase("seeded")

        simulated = materialize_multispine_agreement_outputs(current)
        simulation_frame = canonicalize_frame_string_dtypes(
            simulated.frame,
            boundary="stacked pool simulated checkpoint",
            in_place=True,
        )
        validate_stacked_spine_frame(
            simulation_frame,
            boundary="stacked pool simulation output",
        )
        receipts["simulate"] = {
            **dict(simulated.receipt),
            "tail_preservation": assert_stacked_tail_cells_preserved(
                simulation_frame,
                tail_manifest,
            ),
        }
        _emit_stacked_checkpoint(
            checkpoint,
            stage="simulated",
            frame=current,
            assembly_receipt=assembly_receipt,
            stage_receipts=receipts,
            simulation_frame=simulation_frame,
            qbi_transition_authority_sha256=(qbi_transition_authority_sha256),
            late_producer_transition_authority_sha256=(
                late_producer_transition_authority_sha256
            ),
        )
        mark_phase("simulated")
    else:
        if resume is None or resume.simulation_frame is None:
            raise ValueError("Simulated stacked resume has no evaluation frame.")
        simulation_frame = canonicalize_frame_string_dtypes(
            resume.simulation_frame,
            boundary="stacked pool simulated evaluation resume",
        )
        validate_stacked_spine_frame(
            simulation_frame,
            boundary="stacked pool simulated evaluation resume",
        )
        assert_no_model_simulated_take_up_columns(
            current,
            boundary="stacked pool simulated persistent resume",
        )
        assert_no_model_simulated_take_up_columns(
            simulation_frame,
            boundary="stacked pool simulated evaluation resume",
        )
        assert_stacked_tail_cells_preserved(simulation_frame, tail_manifest)

    # The pool's end stages: immigration composition on the persistent frame,
    # which the end stage decides with completeness and the by-origin
    # comparison on the simulated frame. A failure marks the pool not ready.
    run_stage(
        "pool.immigration",
        current,
        decide_at="pool.end",
        time_period=POOL_TIME_PERIOD,
    )
    try:
        end: StageResult | StageBlockedError = run_stage(
            "pool.end", simulation_frame, tail_manifest=tail_manifest
        )
    except StageBlockedError as blocked:
        end = blocked
    terminal = pool_end_verdicts(end)
    raise_sealed_end_check_errors(terminal)
    completeness = terminal["us_pool_stacked_completeness"]
    battery = terminal["us_pool_by_origin_battery"]
    immigration = terminal["us_pool_immigration_composition"]
    # Manifest conversion is itself the final canonical-authority check and
    # deliberately happens before publication or readiness is asserted.
    GateReport((completeness, battery, immigration)).to_manifest()
    mark_phase("terminal_gates")
    counts = spine_provenance_counts(
        current,
        boundary="stacked pool terminal input-only output",
    )
    terminal_geography_receipt = receipts.get("geography_assignment")
    if not isinstance(terminal_geography_receipt, Mapping):  # pragma: no cover
        raise AssertionError("Stacked terminal output lost geography provenance.")
    _validate_stacked_geography_assignment_receipt(
        current,
        terminal_geography_receipt,
        target_districts=geography_target_districts,
        boundary="stacked pool terminal input-only output",
        require_exact_assembled_rows=False,
        configured_contract=configured_geography_contract,
    )
    return StackedPoolBuildResult(
        frame=current,
        stack_receipt=dict(expected_stack_receipt),
        assembly_receipt=dict(assembly_receipt),
        provenance_counts=counts,
        stage_receipts=receipts,
        terminal_gates=(completeness, battery, immigration),
        release_id=release_id,
        qbi_transition_authority_sha256=qbi_transition_authority_sha256,
        late_producer_transition_authority_sha256=(
            late_producer_transition_authority_sha256
        ),
    )


def _agreement_payload(result: MultispinePoolResult) -> dict[str, object]:
    return GateReport((result.agreement_gate, *result.report_failures)).to_manifest()


def _manifest_payload(
    *,
    result: MultispinePoolResult,
    outputs: PoolBuildOutputs,
    verified_inputs: Mapping[str, _VerifiedInput],
    acs_source_manifest: AcsSourceManifest,
    input_receipts: Mapping[str, object],
    checkpoint_provenance: Mapping[str, object],
    publication_run_id: str,
) -> dict[str, object]:
    _validate_qbi_stage_receipt(
        result.frame,
        result.stage_receipts,
        route="legacy",
        boundary="legacy production manifest",
        transition_authority_sha256=(result.qbi_transition_authority_sha256),
    )
    status = "simulation_ready" if result.simulation_ready else "agreement_failed"
    puf_donor_receipt = input_receipts.get("puf_donor")
    if not isinstance(puf_donor_receipt, Mapping):
        raise ValueError("Pool input receipts have no PUF donor object.")
    return {
        "artifact_kind": "populace_us_multispine_pool_manifest",
        "schema_version": _LEGACY_POOL_MANIFEST_SCHEMA_VERSION,
        "status": status,
        "simulation_ready": result.simulation_ready,
        "publication_run_id": publication_run_id,
        "calibration_applied": False,
        "operator_order": list(POOL_OPERATOR_ORDER),
        "period": POOL_TIME_PERIOD,
        "random_seed": POOL_RANDOM_SEED,
        "provenance_pins": {
            role: pin.to_manifest() for role, pin in verified_inputs.items()
        },
        "asec_raw_stage_checkpoint": input_receipts.get("asec_raw_stage_checkpoint"),
        "acs_source_manifest": asdict(acs_source_manifest),
        "acs_pums_build": input_receipts.get("acs_pums_build"),
        "acs_native_inputs": input_receipts.get("acs_native_inputs"),
        "puf_donor": dict(puf_donor_receipt),
        "assembly_receipt": result.assembly_receipt,
        "assembly_contract": {
            "household_mass_shares": dict(POOL_HOUSEHOLD_MASS_SHARES),
            "clone_safe_source_id_upper_bound": (PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID),
            "output_household_weight_kind": result.frame.weights_for(
                "household"
            ).kind.value,
            "output_household_weight_total": result.frame.weights_for(
                "household"
            ).total,
            "mass_log": list(result.frame.mass_log),
        },
        "provenance_counts": result.provenance_counts,
        "stage_receipts": result.stage_receipts,
        "stage_checkpoints": checkpoint_provenance,
        "agreement_gate": _agreement_payload(result),
        "pool_h5": {
            "path": str(outputs.pool_h5.resolve()),
            "sha256": _file_sha256(outputs.pool_h5),
            "size_bytes": outputs.pool_h5.stat().st_size,
            "artifact_kind": POOL_H5_ARTIFACT_KIND,
            "publication_run_id": publication_run_id,
            "nullable": True,
            "input_only": True,
            "formula_outputs_persisted": False,
        },
        "agreement_diagnostics": {
            "path": str(outputs.agreement_diagnostics.resolve()),
            "sha256": _file_sha256(outputs.agreement_diagnostics),
            "size_bytes": outputs.agreement_diagnostics.stat().st_size,
            "publication_run_id": publication_run_id,
        },
        "primary_qrf_checkpoint_dir": str(outputs.primary_qrf_checkpoint_dir.resolve()),
        "acs_transfer_checkpoint_dir": str(
            outputs.acs_transfer_checkpoint_dir.resolve()
        ),
        "calibration": {
            "applied": False,
            "position": "downstream",
            "consumer": "k-ladder",
            "requires_manifest_simulation_ready": True,
        },
    }


def _stacked_gate_payload(result: StackedPoolBuildResult) -> dict[str, object]:
    return GateReport(result.terminal_gates).to_manifest()


def _stacked_run_config_receipt(
    run_config: Mapping[str, object] | None,
) -> dict[str, object]:
    normalized = _json_ready(
        {"config_authority": "constants"} if run_config is None else run_config
    )
    if not isinstance(normalized, dict):  # pragma: no cover - typed internal call
        raise TypeError("Stacked run_config must normalize to an object.")
    return normalized


def _stacked_worker_execution_authentication(
    stage_receipts: Mapping[str, object],
) -> dict[str, object]:
    """Derive publication evidence from the signed primary-QRF DAG resource."""

    impute = stage_receipts.get("impute")
    dag = (
        impute.get("stacked_late_producer_dag") if isinstance(impute, Mapping) else None
    )
    execution = dag.get("execution") if isinstance(dag, Mapping) else None
    primary_rows = [
        row
        for row in execution or ()
        if isinstance(row, Mapping) and row.get("producer") == "primary_puf_qrf"
    ]
    if len(primary_rows) != 1:
        raise ValueError(
            "Stacked publication must carry exactly one primary-QRF execution row."
        )
    available = primary_rows[0].get("available_input_receipts")
    config_receipt = (
        available.get("tax_unit.@primary_puf_execution_config")
        if isinstance(available, Mapping)
        else None
    )
    config = (
        config_receipt.get("binding") if isinstance(config_receipt, Mapping) else None
    )
    qrf = config.get("qrf") if isinstance(config, Mapping) else None
    if (
        not isinstance(config, Mapping)
        or config.get("schema_version") != PRIMARY_PUF_EXECUTION_CONFIG_SCHEMA_VERSION
        or not isinstance(qrf, Mapping)
    ):
        raise ValueError("Stacked publication primary execution config changed.")
    return current_worker_execution_authentication_receipt(
        qrf.get("worker_execution"),
        manifest_schema_version=POOL_MANIFEST_SCHEMA_VERSION,
        execution_config_schema_version=PRIMARY_PUF_EXECUTION_CONFIG_SCHEMA_VERSION,
        boundary="stacked publication primary-QRF worker",
    )


def _stacked_manifest_payload(
    *,
    result: StackedPoolBuildResult,
    outputs: PoolBuildOutputs,
    verified_inputs: Mapping[str, _VerifiedInput],
    acs_source_manifest: AcsSourceManifest,
    input_receipts: Mapping[str, object],
    checkpoint_provenance: Mapping[str, object],
    publication_run_id: str,
    sample_fraction: float,
    sample_seed: int,
    clone_attachment_fraction: float,
    clone_attachment_seed: int,
    run_config: Mapping[str, object] | None = None,
    geography_contract: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build the stacked-only manifest without changing the legacy envelope.

    ``geography_contract`` defaults to the legacy geography contract.  A
    ``block_v1`` run passes its block-location contract; only then does the
    manifest bind the block-location operator order and gain a top-level
    ``household_location`` record.
    """

    _validate_stacked_post_puf_stage_receipt(
        result.frame,
        result.stage_receipts,
        boundary="stacked production manifest",
        transition_authority_sha256=(result.late_producer_transition_authority_sha256),
        require_live_output=False,
    )
    _validate_qbi_stage_receipt(
        result.frame,
        result.stage_receipts,
        route="stacked",
        boundary="stacked production manifest",
        transition_authority_sha256=(result.qbi_transition_authority_sha256),
    )
    status = "simulation_ready" if result.simulation_ready else "gate_failed"
    puf_donor_receipt = input_receipts.get("puf_donor")
    if not isinstance(puf_donor_receipt, Mapping):
        raise ValueError("Stacked pool input receipts have no PUF donor object.")
    geography_assignment = result.stage_receipts.get("geography_assignment")
    if not isinstance(geography_assignment, Mapping):
        raise ValueError(
            "Stacked pool stage receipts have no geography assignment object."
        )
    expected_geography_contract = (
        _stacked_geography_assignment_contract()
        if geography_contract is None
        else geography_contract
    )
    if _json_ready(geography_assignment.get("contract")) != _json_ready(
        expected_geography_contract
    ):
        raise ValueError("Stacked pool geography assignment contract changed.")
    _assert_stacked_geography_verified_inputs(
        verified_inputs,
        geography_contract=geography_contract,
    )
    gates = _stacked_gate_payload(result)
    stack_manifest = _json_ready(result.stack_receipt)
    worker_execution_authentication = _stacked_worker_execution_authentication(
        result.stage_receipts
    )
    payload: dict[str, object] = {
        "artifact_kind": US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND,
        "schema_version": POOL_MANIFEST_SCHEMA_VERSION,
        "pipeline": _STACKED_PIPELINE,
        "release_id": result.release_id,
        "status": status,
        "simulation_ready": result.simulation_ready,
        "publication_run_id": publication_run_id,
        "calibration_applied": False,
        "operator_order": list(
            _stacked_operator_order_for_contract(expected_geography_contract)
        ),
        "period": POOL_TIME_PERIOD,
        "random_seed": POOL_RANDOM_SEED,
        "run_config": _stacked_run_config_receipt(run_config),
        "sampling": {
            "sample_fraction": float(sample_fraction),
            "fraction_token": _stacked_rung(sample_fraction),
            "sample_seed": sample_seed,
            "realized_households": {
                channel: result.stack_receipt["survey_samples"][channel][
                    "realized_household_count"
                ]
                for channel in ("asec", "acs")
            },
            "stack_manifest_sha256": hashlib.sha256(
                _canonical_json_bytes(stack_manifest)
            ).hexdigest(),
        },
        "clone_attachment": {
            "fraction": float(clone_attachment_fraction),
            "seed": clone_attachment_seed,
        },
        "geography_assignment": _json_ready(geography_assignment),
        "provenance_pins": {
            role: pin.to_manifest() for role, pin in verified_inputs.items()
        },
        "input_pins_digest": _input_pins_digest(verified_inputs),
        "late_producer_transition_authority_sha256": (
            result.late_producer_transition_authority_sha256
        ),
        "asec_raw_stage_checkpoint": input_receipts.get("asec_raw_stage_checkpoint"),
        "acs_source_manifest": asdict(acs_source_manifest),
        "acs_pums_build": input_receipts.get("acs_pums_build"),
        "acs_native_inputs": input_receipts.get("acs_native_inputs"),
        "puf_donor": dict(puf_donor_receipt),
        "stack_manifest": stack_manifest,
        "assembly_receipt": result.assembly_receipt,
        "assembly_contract": {
            "household_mass_shares": result.stack_receipt["household_mass_shares"],
            "clone_safe_source_id_upper_bound": PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID,
            "output_household_weight_kind": result.frame.weights_for(
                "household"
            ).kind.value,
            "output_household_weight_total": result.frame.weights_for(
                "household"
            ).total,
            "mass_log": list(result.frame.mass_log),
        },
        "provenance_counts": result.provenance_counts,
        "stage_receipts": result.stage_receipts,
        "stage_checkpoints": checkpoint_provenance,
        "worker_execution_authentication": worker_execution_authentication,
        "terminal_gates": gates,
        # Compatibility alias for existing simulation-ready manifest readers.
        # Its contents are the stacked terminal battery, never us_spine_agreement.
        "agreement_gate": gates,
        "pool_h5": {
            "path": str(outputs.pool_h5.resolve()),
            "sha256": _file_sha256(outputs.pool_h5),
            "size_bytes": outputs.pool_h5.stat().st_size,
            "artifact_kind": POOL_H5_ARTIFACT_KIND,
            "publication_run_id": publication_run_id,
            "materializer_version": US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION,
            "nullable": True,
            "input_only": True,
            "formula_outputs_persisted": False,
        },
        "agreement_diagnostics": {
            "path": str(outputs.agreement_diagnostics.resolve()),
            "sha256": _file_sha256(outputs.agreement_diagnostics),
            "size_bytes": outputs.agreement_diagnostics.stat().st_size,
            "publication_run_id": publication_run_id,
            "semantic_kind": "stacked_terminal_gates",
        },
        "primary_qrf_checkpoint_dir": str(outputs.primary_qrf_checkpoint_dir.resolve()),
        "acs_transfer_checkpoint_dir": str(
            outputs.acs_transfer_checkpoint_dir.resolve()
        ),
        "calibration": {
            "applied": False,
            "position": "downstream",
            "consumer": "k-ladder",
            "requires_manifest_simulation_ready": True,
        },
    }
    if _is_block_location_contract(expected_geography_contract):
        payload["household_location"] = _json_ready(
            geography_assignment.get("household_location")
        )
    return payload


def _stacked_publication_tombstone(
    outputs: PoolBuildOutputs,
    *,
    release_id: str,
    publication_run_id: str,
) -> dict[str, object]:
    return {
        "artifact_kind": US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND,
        "schema_version": POOL_MANIFEST_SCHEMA_VERSION,
        "pipeline": _STACKED_PIPELINE,
        "release_id": release_id,
        "status": "publication_in_progress",
        "simulation_ready": False,
        "publication_run_id": publication_run_id,
        "message": "stacked publication in progress",
        "pool_h5": {
            "path": str(outputs.pool_h5.resolve()),
            "artifact_kind": POOL_H5_ARTIFACT_KIND,
            "publication_run_id": publication_run_id,
            "materializer_version": US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION,
        },
        "agreement_diagnostics": {
            "path": str(outputs.agreement_diagnostics.resolve()),
            "publication_run_id": publication_run_id,
            "semantic_kind": "stacked_terminal_gates",
        },
    }


def _publication_tombstone(
    outputs: PoolBuildOutputs,
    *,
    publication_run_id: str,
) -> dict[str, object]:
    return {
        "artifact_kind": US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND,
        "schema_version": _LEGACY_POOL_MANIFEST_SCHEMA_VERSION,
        "status": "publication_in_progress",
        "simulation_ready": False,
        "publication_run_id": publication_run_id,
        "message": "publication in progress",
        "pool_h5": {
            "path": str(outputs.pool_h5.resolve()),
            "artifact_kind": POOL_H5_ARTIFACT_KIND,
            "publication_run_id": publication_run_id,
        },
        "agreement_diagnostics": {
            "path": str(outputs.agreement_diagnostics.resolve()),
            "publication_run_id": publication_run_id,
        },
    }


def _new_publication_run_id() -> str:
    return uuid.uuid4().hex


def _publication_temporary_path(path: Path, *, publication_run_id: str) -> Path:
    output = Path(path)
    return output.with_name(f".{output.name}.{publication_run_id}.publication.tmp")


def _write_outputs(
    result: MultispinePoolResult,
    *,
    outputs: PoolBuildOutputs,
    verified_inputs: Mapping[str, _VerifiedInput],
    acs_source_manifest: AcsSourceManifest,
    loaded: _LoadedInputs | None = None,
    input_receipts: Mapping[str, object] | None = None,
    checkpoint_provenance: Mapping[str, object] | None = None,
) -> None:
    _validate_qbi_stage_receipt(
        result.frame,
        result.stage_receipts,
        route="legacy",
        boundary="legacy publication entry",
        transition_authority_sha256=(result.qbi_transition_authority_sha256),
    )
    if input_receipts is None:
        if loaded is None:
            raise ValueError(
                "Pool publication requires loaded inputs or checkpointed receipts."
            )
        input_receipts = _loaded_input_receipts(loaded)
    if checkpoint_provenance is None:
        checkpoint_provenance = {
            "artifact_kind": ("populace_us_multispine_pool_checkpoint_provenance"),
            "schema_version": POOL_STAGE_CHECKPOINT_SCHEMA_VERSION,
            "materializer_version": (
                US_LEGACY_MULTISPINE_POOL_CHECKPOINT_MATERIALIZER_VERSION
            ),
            "enabled": False,
            "agreement": {
                "source": "always_fresh",
                "cached": False,
                "terminal_verdict_persisted": False,
            },
        }
    publication_run_id = _new_publication_run_id()
    _atomic_write_json(
        outputs.manifest,
        _publication_tombstone(
            outputs,
            publication_run_id=publication_run_id,
        ),
    )
    temporary_h5 = _publication_temporary_path(
        outputs.pool_h5,
        publication_run_id=publication_run_id,
    )
    temporary_diagnostics = _publication_temporary_path(
        outputs.agreement_diagnostics,
        publication_run_id=publication_run_id,
    )
    diagnostics = {
        "artifact_kind": US_MULTISPINE_AGREEMENT_DIAGNOSTICS_ARTIFACT_KIND,
        "schema_version": _LEGACY_POOL_MANIFEST_SCHEMA_VERSION,
        "simulation_ready": result.simulation_ready,
        "publication_run_id": publication_run_id,
        "agreement_gate": _agreement_payload(result),
    }
    assert_no_model_simulated_take_up_columns(
        result.frame,
        boundary="multispine pool publication",
    )
    try:
        write_nullable_us_h5(
            result.frame,
            temporary_h5,
            period=POOL_TIME_PERIOD,
            artifact_kind=POOL_H5_ARTIFACT_KIND,
            publication_run_id=publication_run_id,
        )
        _atomic_write_json(temporary_diagnostics, diagnostics)
        os.replace(temporary_h5, outputs.pool_h5)
        os.replace(temporary_diagnostics, outputs.agreement_diagnostics)
        manifest = _manifest_payload(
            result=result,
            outputs=outputs,
            verified_inputs=verified_inputs,
            acs_source_manifest=acs_source_manifest,
            input_receipts=input_receipts,
            checkpoint_provenance=checkpoint_provenance,
            publication_run_id=publication_run_id,
        )
        _atomic_write_json(outputs.manifest, manifest)
    finally:
        temporary_h5.unlink(missing_ok=True)
        temporary_diagnostics.unlink(missing_ok=True)


def _stacked_household_location_record(
    stage_receipts: Mapping[str, object],
) -> Mapping[str, object] | None:
    """The geography receipt's ``household_location`` record (block_v1 only)."""

    assignment = stage_receipts.get("geography_assignment")
    record = (
        assignment.get("household_location")
        if isinstance(assignment, Mapping)
        else None
    )
    return record if isinstance(record, Mapping) else None


def _stacked_location_root_attributes(
    geography_contract: Mapping[str, object] | None,
    verified_inputs: Mapping[str, _VerifiedInput],
    household_location: Mapping[str, object] | None = None,
) -> dict[str, str]:
    """H5 root attrs recording a block_v1 rule and seed (none under legacy).

    Seed and clones are text, as the base-H5 line writes them; the block
    ladder digest and layer vintages use the ACS line's attribute names.
    """

    if geography_contract is None or not _is_block_location_contract(
        geography_contract
    ):
        return {}
    seed = geography_contract["seed"]["value"]  # type: ignore[index]
    clones = geography_contract["algorithm"]["clones"]  # type: ignore[index]
    ladder_record = (
        household_location.get("block_ladder")
        if isinstance(household_location, Mapping)
        else None
    )
    vintages = (
        ladder_record.get("layer_vintages")
        if isinstance(ladder_record, Mapping)
        else None
    )
    if not isinstance(vintages, Mapping) or not vintages:
        raise ValueError(
            "A block_v1 pool H5 needs the household_location record's block "
            "ladder layer vintages."
        )
    return {
        POPULACE_LOCATION_RULE_ATTR: US_LOCATION_RULE_BLOCK_V1,
        POPULACE_LOCATION_SEED_ATTR: str(int(seed)),
        POPULACE_LOCATION_CLONES_ATTR: str(int(clones)),
        POPULACE_BLOCK_LADDER_SHA256_ATTR: (
            verified_inputs[_STACKED_BLOCK_LADDER_INPUT_ROLE].actual_sha256
        ),
        POPULACE_BLOCK_LADDER_VINTAGES_ATTR: json.dumps(
            _json_ready(dict(vintages)), sort_keys=True
        ),
    }


def _write_stacked_outputs(
    result: StackedPoolBuildResult,
    *,
    outputs: PoolBuildOutputs,
    verified_inputs: Mapping[str, _VerifiedInput],
    acs_source_manifest: AcsSourceManifest,
    input_receipts: Mapping[str, object],
    checkpoint_provenance: Mapping[str, object],
    sample_fraction: float,
    sample_seed: int,
    clone_attachment_fraction: float,
    clone_attachment_seed: int,
    run_config: Mapping[str, object] | None = None,
    geography_contract: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Atomically publish the stacked input-only pool and terminal receipts."""

    _validate_stacked_post_puf_stage_receipt(
        result.frame,
        result.stage_receipts,
        boundary="stacked publication entry",
        transition_authority_sha256=(result.late_producer_transition_authority_sha256),
        require_live_output=False,
    )
    _validate_qbi_stage_receipt(
        result.frame,
        result.stage_receipts,
        route="stacked",
        boundary="stacked publication entry",
        transition_authority_sha256=(result.qbi_transition_authority_sha256),
    )
    publication_run_id = _new_publication_run_id()
    _atomic_write_json(
        outputs.manifest,
        _stacked_publication_tombstone(
            outputs,
            release_id=result.release_id,
            publication_run_id=publication_run_id,
        ),
    )
    temporary_h5 = _publication_temporary_path(
        outputs.pool_h5,
        publication_run_id=publication_run_id,
    )
    temporary_diagnostics = _publication_temporary_path(
        outputs.agreement_diagnostics,
        publication_run_id=publication_run_id,
    )
    gates = _stacked_gate_payload(result)
    worker_execution_authentication = _stacked_worker_execution_authentication(
        result.stage_receipts
    )
    diagnostics = {
        "artifact_kind": US_MULTISPINE_AGREEMENT_DIAGNOSTICS_ARTIFACT_KIND,
        "schema_version": POOL_MANIFEST_SCHEMA_VERSION,
        "pipeline": _STACKED_PIPELINE,
        "semantic_kind": "stacked_terminal_gates",
        "release_id": result.release_id,
        "simulation_ready": result.simulation_ready,
        "publication_run_id": publication_run_id,
        "terminal_gates": gates,
        "agreement_gate": gates,
        "worker_execution_authentication": worker_execution_authentication,
    }
    assert_no_model_simulated_take_up_columns(
        result.frame,
        boundary="stacked pool publication",
    )
    try:
        write_nullable_us_h5(
            result.frame,
            temporary_h5,
            period=POOL_TIME_PERIOD,
            artifact_kind=POOL_H5_ARTIFACT_KIND,
            publication_run_id=publication_run_id,
            materializer_version=US_MULTISPINE_POOL_H5_MATERIALIZER_VERSION,
            root_attributes={
                CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR: (
                    verified_inputs[_STACKED_CD_CROSSWALK_INPUT_ROLE].actual_sha256
                ),
                CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR: (
                    CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
                ),
                **_stacked_location_root_attributes(
                    geography_contract,
                    verified_inputs,
                    _stacked_household_location_record(result.stage_receipts),
                ),
            },
        )
        _atomic_write_json(temporary_diagnostics, diagnostics)
        os.replace(temporary_h5, outputs.pool_h5)
        os.replace(temporary_diagnostics, outputs.agreement_diagnostics)
        manifest = _stacked_manifest_payload(
            result=result,
            outputs=outputs,
            verified_inputs=verified_inputs,
            acs_source_manifest=acs_source_manifest,
            input_receipts=input_receipts,
            checkpoint_provenance=checkpoint_provenance,
            publication_run_id=publication_run_id,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            clone_attachment_fraction=clone_attachment_fraction,
            clone_attachment_seed=clone_attachment_seed,
            run_config=run_config,
            geography_contract=geography_contract,
        )
        _atomic_write_json(outputs.manifest, manifest)
        return manifest
    finally:
        temporary_h5.unlink(missing_ok=True)
        temporary_diagnostics.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json_object(path: Path) -> dict[str, object]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object at {path}.")
    return raw


def _json_ready(value: object) -> object:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Build receipt mappings must use string JSON keys.")
        return {
            key: _json_ready(item)
            for key, item in value.items()
            # The opt-in stacked audit field did not exist on legacy transfer
            # provenance. Preserve the default build-receipt JSON schema.
            if key != "target_regimes" or item
        }
    if is_dataclass(value) and not isinstance(value, type):
        # Walk fields directly rather than through dataclasses.asdict(), whose
        # recursive deepcopy cannot serialize immutable MappingProxyType
        # fields used by the generation-0 authority records.
        return {
            field.name: _json_ready(getattr(value, field.name))
            for field in fields(value)
            # Match the mapping path above while avoiding dataclasses.asdict()
            # for immutable authority records.
            if field.name != "target_regimes" or getattr(value, field.name)
        }
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized = [_json_ready(item) for item in value]
        return sorted(
            normalized,
            key=lambda item: json.dumps(
                item,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
        )
    if isinstance(value, np.ndarray):
        return [_json_ready(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _json_ready(value.value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Build receipts must not contain non-finite JSON numbers.")
    if value is pd.NA:
        return None
    return value


def _packaged_us_json(filename: str) -> dict[str, object]:
    """Read one generation-0 US compatibility object from package data."""

    resource = files("microcosm.build.us").joinpath(filename)
    payload = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(
            f"Packaged US compatibility resource {filename!r} is not an object."
        )
    return payload


def _adapter_mapping(value: object, *, location: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Compiled legacy payload has no {location} object.")
    return value


def _live_constants_adapter_gate() -> dict[str, object]:
    """Return the live constants surfaces consumed by the stacked tool.

    This is an equality oracle only.  The tool continues to call the same
    generation-0 constructors after the assertion; F0 does not construct a
    bundle-mode authority or alter any checkpoint identity.
    """

    checkpoint_identity = _stacked_checkpoint_base_identity(
        {},
        stack_receipt={"sample_fraction": 1.0, "sample_seed": 578},
        sample_fraction=1.0,
        sample_seed=578,
        clone_attachment_fraction=1.0,
        clone_attachment_seed=578,
        policyengine_us_version=_policyengine_us_version(),
    )
    static_keys = (
        "artifact_kind",
        "schema_version",
        "materializer_version",
        "pipeline",
        "period",
        "model_seed",
        "policyengine_us_version",
        "geography_assignment",
        "stacked_authority",
        "pool_code",
    )
    authority_value = _json_ready(stacked_spine_authority_receipt())
    if not isinstance(authority_value, Mapping):  # pragma: no cover - live invariant
        raise TypeError("Live stacked authority receipt must be an object.")
    authority_receipt = dict(authority_value)
    rung_rows = [
        {
            "fraction": float(fraction),
            "token": token,
            "percent_basis_points": int(round(fraction * 10_000)),
        }
        for fraction, token in _STACKED_SAMPLE_RUNG_TOKENS.items()
    ]
    parser = _parser()
    household_mass_shares = dict(POOL_HOUSEHOLD_MASS_SHARES)
    if household_mass_shares != dict(DEFAULT_STACKED_HOUSEHOLD_MASS_SHARES):
        raise ValueError(
            "Pool and stacked-spine live household mass-share authorities differ."
        )
    return {
        "battery_contract": project_battery_legacy_contract(
            build_live_stacked_battery_contract(),
            authority_receipt=authority_receipt,
        ),
        "source_manifest": _packaged_us_json("source_stages.json"),
        "spine_assembly": {
            "mass_anchor_channel": BASE_ASEC_SUPPORT_CHANNEL,
            "household_mass_shares": household_mass_shares,
        },
        "spine_sampling": {
            "channels": [
                BASE_ASEC_SUPPORT_CHANNEL,
                ACS_STACKED_SUPPORT_CHANNEL,
            ],
            "fraction": {
                "default": float(parser.get_default("sample_fraction")),
                "rungs": rung_rows,
            },
            "seed": {"default": parser.get_default("sample_seed")},
            "exact_count_rule": EXACT_COUNT_RULE,
        },
        "publication_release": {
            "legacy_prefixes": [_STACKED_LEGACY_RELEASE_LINE],
            "rungs": list(_STACKED_SAMPLE_RUNG_TOKENS.values()),
            "legacy_compiled_regexes": [_STACKED_RELEASE_ID_PATTERN.pattern],
        },
        "support_spine": _packaged_us_json("support_spine.json"),
        "take_up_contract": _packaged_us_json("take_up_contract.json"),
        "take_up_contract_identity": take_up_contract_identity(),
        "stacked_authority_receipt": authority_receipt,
        "gap_fill_plan": _json_ready(stacked_gap_fill_plan()),
        "gap_fill_producer_schedule_receipt": _json_ready(
            stacked_gap_fill_producer_schedule_receipt()
        ),
        "late_producer_schedule_receipt": _json_ready(
            us_late_producer_schedule_receipt()
        ),
        "overlap_ownership": _json_ready(us_late_overlap_ownership_receipt()),
        "stacked_checkpoint_static_components": {
            key: checkpoint_identity[key] for key in static_keys
        },
    }


def _compiled_constants_adapter_gate(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Select the corresponding named surfaces from the compiled payload."""

    imputation = _adapter_mapping(payload.get("imputation"), location="imputation")
    assembly = _adapter_mapping(
        payload.get("spine_assembly"),
        location="spine_assembly",
    )
    publication = _adapter_mapping(
        payload.get("publication_release"),
        location="publication_release",
    )
    release_line = _adapter_mapping(
        publication.get("line"),
        location="publication_release/line",
    )
    sampling = _adapter_mapping(
        payload.get("spine_sampling"),
        location="spine_sampling",
    )
    sampling_fraction = _adapter_mapping(
        sampling.get("fraction"),
        location="spine_sampling/fraction",
    )
    sampling_seed = _adapter_mapping(
        sampling.get("seed"),
        location="spine_sampling/seed",
    )
    return {
        "battery_contract": payload.get("battery_contract"),
        "source_manifest": payload.get("source_manifest"),
        "spine_assembly": {
            "mass_anchor_channel": assembly.get("mass_anchor_channel"),
            "household_mass_shares": assembly.get("household_mass_shares"),
        },
        "spine_sampling": {
            "channels": sampling.get("channels"),
            "fraction": {
                "default": sampling_fraction.get("default"),
                "rungs": sampling_fraction.get("rungs"),
            },
            "seed": {"default": sampling_seed.get("default")},
            "exact_count_rule": sampling.get("exact_count_rule"),
        },
        "publication_release": {
            "legacy_prefixes": release_line.get("legacy_prefixes"),
            "rungs": publication.get("rungs"),
            "legacy_compiled_regexes": publication.get("legacy_compiled_regexes"),
        },
        "support_spine": payload.get("support_spine"),
        "take_up_contract": payload.get("take_up_contract"),
        "take_up_contract_identity": payload.get("take_up_contract_identity"),
        "stacked_authority_receipt": payload.get("stacked_authority_receipt"),
        "gap_fill_plan": imputation.get("gap_fill_plan"),
        "gap_fill_producer_schedule_receipt": imputation.get(
            "gap_fill_producer_schedule_receipt"
        ),
        "late_producer_schedule_receipt": imputation.get(
            "late_producer_schedule_receipt"
        ),
        "overlap_ownership": imputation.get("overlap_ownership"),
        "stacked_checkpoint_static_components": payload.get(
            "stacked_checkpoint_static_components"
        ),
    }


def _stacked_run_config(args: argparse.Namespace) -> dict[str, object]:
    """Resolve the receipt-only configuration authority for one stacked run."""

    config_authority = getattr(args, "config_authority", "constants")
    if config_authority == "constants":
        return {"config_authority": "constants"}
    if config_authority != "constants_adapter":
        raise ValueError(f"Unsupported config authority: {config_authority!r}.")

    resolved = load_bundle("us")
    compiled_payload = compile_to_legacy_payload(resolved)
    assert_legacy_payload_equal(
        _live_constants_adapter_gate(),
        _compiled_constants_adapter_gate(compiled_payload),
    )
    binding = resolved.spec_binding.to_wire()
    if binding.get("attestation") != "mirror-attested":  # pragma: no cover
        raise ValueError("F0 spec binding must remain mirror-attested.")
    return {
        "config_authority": "constants_adapter",
        "spec_binding_status": "resolved",
        "spec_binding": binding,
    }


def _with_location_run_config(
    run_config: dict[str, object],
    args: argparse.Namespace,
) -> dict[str, object]:
    """Add the location rule and seed to run_config only under block_v1."""

    if not _is_block_location(args):
        return run_config
    return {
        **run_config,
        "location_rule": US_LOCATION_RULE_BLOCK_V1,
        "location_seed": getattr(args, "location_seed", 0),
        "location_clones": getattr(args, "location_clones", 1),
    }


def _requested_stacked_run_config(args: argparse.Namespace) -> dict[str, object]:
    """Return receipt state before any fallible adapter resolution."""

    config_authority = getattr(args, "config_authority", "constants")
    result: dict[str, object] = {"config_authority": config_authority}
    if config_authority == "constants_adapter":
        result["spec_binding_status"] = "resolution_pending"
    return result


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    _json_ready(payload),
                    allow_nan=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        _fsync_parent_directory(output)
    finally:
        temporary.unlink(missing_ok=True)


def _fsync_parent_directory(path: Path) -> None:
    """Persist a completed atomic rename in its containing directory."""

    # O_DIRECTORY is not universal. A read-only directory descriptor is the
    # supported POSIX fallback; failures to open or fsync still propagate.
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(Path(path).parent, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _main_legacy(args: argparse.Namespace) -> int:
    """Run the retiring two-spine implementation without semantic changes."""

    outputs = _output_paths(
        args.out,
        checkpoint_root=args.checkpoint_root,
    )
    verified_inputs, acs_source_manifest = _verify_inputs(args, outputs)
    checkpoint_store = _PoolStageCheckpointStore(
        outputs.checkpoint_root,
        base_identity=_legacy_pool_checkpoint_base_identity(verified_inputs),
        materializer_version=US_LEGACY_MULTISPINE_POOL_CHECKPOINT_MATERIALIZER_VERSION,
    )
    outputs = _with_checkpoint_identity(
        outputs,
        base_identity_sha256=checkpoint_store.base_identity_sha256,
    )
    resume = checkpoint_store.load_deepest()
    pool_checks = _open_pool_check_run(
        args,
        checkpoint_root=outputs.checkpoint_root,
        resumed_from=None if resume is None else resume.stage,
        conditions={"location_rule_block_v1": False, "legacy_two_spine": True},
        reduced_build=None,
    )

    loaded: _LoadedInputs | None = None
    asec: Frame | None = None
    acs: Frame | None = None
    acs_rent_donor: pd.DataFrame | None = None
    acs_bedroom_donor: pd.DataFrame | None = None
    puf_donor: pd.DataFrame | None = None
    source_native_inputs: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None
    if resume is None:
        loaded = _load_inputs(args, acs_source_manifest=acs_source_manifest)
        checkpoint_store.bind_input_receipts(_loaded_input_receipts(loaded))
        asec = loaded.asec
        acs = loaded.acs
        acs_rent_donor = loaded.acs_rent_donor
        acs_bedroom_donor = loaded.acs_bedroom_donor
        puf_donor = loaded.puf_donor
        source_native_inputs = {"acs": loaded.acs_native_inputs}
    elif resume.stage == "assembled":
        acs_rent_donor = load_acs_2022_rent_donor(args.acs_rent_h5)
        acs_bedroom_donor = _load_acs_bedroom_donor(
            args, acs_source_manifest=acs_source_manifest
        )
        puf_donor, _puf_build = _load_puf_donor(args)
        _validate_resumed_puf_donor(
            puf_donor,
            checkpoint_store.input_receipts,
        )

    result = build_multispine_pool(
        asec,
        acs,
        puf_donor=puf_donor,
        acs_rent_donor=acs_rent_donor,
        acs_bedroom_donor=acs_bedroom_donor,
        primary_qrf_checkpoint_dir=outputs.primary_qrf_checkpoint_dir,
        acs_transfer_checkpoint_dir=outputs.acs_transfer_checkpoint_dir,
        checkpoint_identity=checkpoint_store.base_identity,
        checkpoint_input_binding=_checkpoint_input_binding(verified_inputs),
        source_native_inputs=source_native_inputs,
        checkpoint=pool_checks.saving(checkpoint_store.write),
        resume=resume,
    )
    pool_checks.run.finish()
    result = _with_report_failures(
        result,
        _report_run_failed_verdicts(pool_checks.run, held=(result.agreement_gate,)),
    )
    checkpoint_provenance = checkpoint_store.provenance(
        primary_qrf_checkpoint_dir=outputs.primary_qrf_checkpoint_dir,
        acs_transfer_checkpoint_dir=outputs.acs_transfer_checkpoint_dir,
    )
    _write_outputs(
        result,
        outputs=outputs,
        verified_inputs=verified_inputs,
        acs_source_manifest=acs_source_manifest,
        input_receipts=checkpoint_store.input_receipts,
        checkpoint_provenance=checkpoint_provenance,
    )
    if not result.simulation_ready:
        _print_report_failures(pool_checks.run)
        print(
            "US multispine agreement failed; diagnostics and a non-ready "
            f"manifest were written to {outputs.agreement_diagnostics} and "
            f"{outputs.manifest}.",
        )
        return 1
    print(f"Wrote simulation-ready multispine pool: {outputs.pool_h5}")
    print(f"Wrote pool manifest: {outputs.manifest}")
    return 0


def _git_code_pin() -> str:
    """Resolve the exact local commit without consulting the network."""

    repository = Path(__file__).resolve().parents[1]
    try:
        pin = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Could not resolve the local git code pin.") from exc
    if not re.fullmatch(r"[0-9a-f]{40}", pin):
        raise ValueError(f"Local git code pin is malformed: {pin!r}.")
    return pin


def _local_artifact_reference(path: Path) -> str:
    """Render one exportable artifact reference without host-absolute paths.

    Recorded rows export to a public archive, so locations anchor to the
    owning checkout first, then the home directory, and never embed an
    absolute host path (which would leak local usernames and layout).
    """

    resolved = path.resolve()
    try:
        repo_root = Path(
            subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=Path(__file__).resolve().parents[1],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        ).resolve()
    except (OSError, subprocess.CalledProcessError):
        repo_root = None
    if repo_root is not None and resolved.is_relative_to(repo_root):
        return f"local://{resolved.relative_to(repo_root).as_posix()}"
    home = Path.home().resolve()
    if resolved.is_relative_to(home):
        return f"local://~/{resolved.relative_to(home).as_posix()}"
    return f"local://{resolved.as_posix().lstrip('/')}"


def _logbook_predecessor(args: argparse.Namespace) -> str | None:
    cli_value = args.logbook_prev_row_digest
    environment_value = os.environ.get("POPULACE_LOGBOOK_PREV_ROW_DIGEST")
    if cli_value is not None and environment_value not in {None, cli_value}:
        raise ValueError(
            "--logbook-prev-row-digest disagrees with POPULACE_LOGBOOK_PREV_ROW_DIGEST."
        )
    value = cli_value if cli_value is not None else environment_value
    if value is not None and not _LOWERCASE_SHA256.fullmatch(value):
        raise ValueError(
            "POPULACE_LOGBOOK_PREV_ROW_DIGEST must be a lowercase SHA-256."
        )
    return value


def _append_phase(state: _StackedAttemptState, phase: str) -> None:
    if phase not in state.phases_reached:
        state.phases_reached.append(phase)


def _record_stacked_terminal_attempt(
    *,
    state: _StackedAttemptState,
    outputs: PoolBuildOutputs,
    started_at: float,
    started_ts: datetime,
    code_pin: str,
    rung: str,
    seed: int | None,
    disposition: str,
    predecessor: str | None,
) -> Path:
    result = record_build_attempt(
        build_id=state.build_id,
        ts=started_ts,
        pipeline=_STACKED_PIPELINE,
        rung=rung,
        seed=seed,
        code_pin=code_pin,
        input_pins_digest=state.input_pins_digest,
        identity_digest=state.identity_digest,
        phases_reached=state.phases_reached,
        gate_verdicts=state.gate_verdicts,
        wall_seconds=time.perf_counter() - started_at,
        cost_usd=None,
        artifact_location=state.artifact_location,
        disposition=disposition,
        prediction_id=None,
        prev_row_digest=predecessor,
        spool_dir=outputs.pool_h5.parent / "logbook-spool",
    )
    return result.spool_path


def _stacked_attempt_outputs(args: argparse.Namespace) -> PoolBuildOutputs:
    """Construct safe terminal-spool paths before validating ``--out``."""

    pool_h5 = Path(args.out)
    fallback_name = pool_h5.name or "stacked-pool-output"
    checkpoint_root = (
        Path(args.checkpoint_root)
        if args.checkpoint_root is not None
        else pool_h5.parent / f"{fallback_name}.checkpoints"
    )
    return PoolBuildOutputs(
        pool_h5=pool_h5,
        manifest=pool_h5.parent / f"{fallback_name}.manifest.json",
        agreement_diagnostics=pool_h5.parent / f"{fallback_name}.gates.json",
        checkpoint_root=checkpoint_root,
        primary_qrf_checkpoint_dir=checkpoint_root / "primary-qrf",
        acs_transfer_checkpoint_dir=checkpoint_root / "acs-transfer",
    )


def _stacked_attempt_receipt_dir(
    outputs: PoolBuildOutputs,
    *,
    build_id: str,
) -> Path:
    """Return the immutable, build-scoped receipt directory beside output."""

    return outputs.pool_h5.parent / "logbook-receipts" / build_id


def _stacked_error_receipt_path(
    outputs: PoolBuildOutputs,
    *,
    build_id: str,
) -> Path:
    return _stacked_attempt_receipt_dir(outputs, build_id=build_id) / "error.json"


def _stacked_terminal_gate_receipt_path(
    outputs: PoolBuildOutputs,
    *,
    build_id: str,
) -> Path:
    return (
        _stacked_attempt_receipt_dir(outputs, build_id=build_id) / "terminal-gates.json"
    )


def _write_stacked_terminal_gate_receipt(
    result: StackedPoolBuildResult,
    *,
    outputs: PoolBuildOutputs,
    run_config: Mapping[str, object] | None = None,
) -> Path:
    """Persist the attempt's immutable terminal-gate receipt before publish."""

    path = _stacked_terminal_gate_receipt_path(
        outputs,
        build_id=result.release_id,
    )
    _atomic_write_json(
        path,
        {
            "artifact_kind": "populace_us_stacked_terminal_gate_receipt",
            "schema_version": 1,
            "pipeline": _STACKED_PIPELINE,
            "build_id": result.release_id,
            "run_config": _stacked_run_config_receipt(run_config),
            "terminal_gates": _stacked_gate_payload(result),
        },
    )
    return path


def _validate_stacked_seed(value: int, *, option: str) -> int:
    """Keep build RNGs and Logbook inside the signed-64-bit contract."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > 2**63 - 1
    ):
        raise ValueError(f"{option} must be a non-negative signed 64-bit integer.")
    return value


def _new_stacked_attempt_id(*, timestamp: datetime) -> str:
    """Name a preflight attempt before its rung and realized counts validate."""

    instant = timestamp.astimezone(UTC)
    return (
        "populace-us-2024-stacked-attempt-"
        f"{instant.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    )


def _promote_stacked_attempt_identity(
    state: _StackedAttemptState,
    *,
    stack_receipt: Mapping[str, object],
    checkpoint_identity: Mapping[str, object],
    sample_fraction: float,
    sample_seed: int,
    timestamp: datetime,
) -> None:
    """Bind terminal receipts as soon as the live stack identity is known."""

    asec_count, acs_count = _stacked_realized_counts(stack_receipt)
    build_id = _new_stacked_release_id(
        sample_fraction=sample_fraction,
        sample_seed=sample_seed,
        realized_asec_households=asec_count,
        realized_acs_households=acs_count,
        timestamp=timestamp,
    )
    identity_digest = _pool_checkpoint_identity_sha256(checkpoint_identity)
    state.build_id = build_id
    state.identity_digest = identity_digest


def _main_stacked(args: argparse.Namespace) -> int:
    """Build the default stacked pipeline and emit one terminal Logbook row."""

    started_at = time.perf_counter()
    started_ts = datetime.now(UTC)
    outputs = _stacked_attempt_outputs(args)
    code_pin = "unresolved-local-git-code-pin"
    predecessor = args.logbook_prev_row_digest
    rung = _stacked_rung(args.sample_fraction)
    logbook_seed: int | None = None
    run_config = _with_location_run_config(_requested_stacked_run_config(args), args)
    preflight_digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "pipeline": _STACKED_PIPELINE,
                "state": "preflight",
            }
        )
    ).hexdigest()
    state = _StackedAttemptState(
        build_id=_new_stacked_attempt_id(timestamp=started_ts),
        identity_digest=preflight_digest,
        input_pins_digest=preflight_digest,
        phases_reached=["attempt_started"],
        gate_verdicts={
            "pipeline": {
                "verdict": "running",
                "receipt": "pending-build-scoped-terminal-receipt",
            }
        },
    )

    try:
        code_pin = _git_code_pin()
        predecessor = _logbook_predecessor(args)
        state.input_pins_digest = _configured_input_pins_digest(args)
        logbook_seed = _validate_stacked_seed(
            args.sample_seed,
            option="--sample-seed",
        )
        _validate_stacked_seed(
            args.clone_attachment_seed,
            option="--clone-attachment-seed",
        )
        outputs = _stacked_output_paths(
            args.out,
            checkpoint_root=args.checkpoint_root,
        )
        state.build_id = _new_stacked_release_id(
            sample_fraction=args.sample_fraction,
            sample_seed=args.sample_seed,
            realized_asec_households=0,
            realized_acs_households=0,
            timestamp=started_ts,
        )
        # F0 resolves and equality-attests the bundle before constructing any
        # configured/checkpoint identity, then deliberately leaves those
        # generation-0 identities untouched.  The binding is a run receipt.
        try:
            run_config = _with_location_run_config(_stacked_run_config(args), args)
        except Exception:
            if run_config.get("spec_binding_status") == "resolution_pending":
                run_config = {
                    **run_config,
                    "spec_binding_status": "resolution_failed",
                }
            raise
        _require_location_rule_arguments(args)
        geography_contract = (
            _stacked_location_contract_for_args(args)
            if _is_block_location(args)
            else None
        )
        configured_identity = _configured_stacked_identity(args)
        state.identity_digest = hashlib.sha256(
            _canonical_json_bytes(configured_identity)
        ).hexdigest()
        _append_phase(state, "configured")
        verified_inputs, acs_source_manifest = _verify_inputs(args, outputs)
        state.input_pins_digest = _input_pins_digest(verified_inputs)
        _append_phase(state, "inputs_verified")
        congressional_district_crosswalk = (
            load_congressional_district_vintage_crosswalk(
                args.congressional_district_vintage_crosswalk
            )
        )
        geography_target_districts = _crosswalk_target_congressional_districts(
            congressional_district_crosswalk
        )
        stacked_checkpoint_root = _stacked_checkpoint_root(
            outputs,
            configured_identity,
        )
        outputs = replace(
            outputs,
            checkpoint_root=stacked_checkpoint_root,
            primary_qrf_checkpoint_dir=stacked_checkpoint_root / "primary-qrf",
            acs_transfer_checkpoint_dir=stacked_checkpoint_root / "acs-transfer",
        )
        _validate_checkpoint_path_layout(
            outputs,
            source_paths=_configured_source_paths(args),
        )
        checkpoint_identity = _discover_stacked_checkpoint_identity(
            outputs.checkpoint_root,
            verified_inputs=verified_inputs,
            sample_fraction=args.sample_fraction,
            sample_seed=args.sample_seed,
            clone_attachment_fraction=args.clone_attachment_fraction,
            clone_attachment_seed=args.clone_attachment_seed,
            geography_contract=geography_contract,
        )
        checkpoint_store: _PoolStageCheckpointStore | None = None
        resume: MultispinePoolCheckpoint | None = None
        stack_frame: Frame | None = None
        stack_receipt: Mapping[str, object] | None = None
        puf_donor: pd.DataFrame | None = None
        acs_rent_donor: pd.DataFrame | None = None
        acs_bedroom_donor: pd.DataFrame | None = None
        geography_assignment_receipt: Mapping[str, object] | None = None
        if checkpoint_identity is not None:
            checkpoint_store = _PoolStageCheckpointStore(
                outputs.checkpoint_root,
                base_identity=checkpoint_identity,
                materializer_version=POOL_STAGE_CHECKPOINT_MATERIALIZER_VERSION,
            )
            outputs = _with_checkpoint_identity(
                outputs,
                base_identity_sha256=checkpoint_store.base_identity_sha256,
            )
            resume = checkpoint_store.load_deepest()
            if resume is not None:
                sampling = checkpoint_identity.get("sampling")
                if not isinstance(sampling, Mapping):  # pragma: no cover
                    raise ValueError("Discovered stacked identity lost sampling.")
                discovered_receipt = sampling.get("stack_manifest")
                if not isinstance(discovered_receipt, Mapping):  # pragma: no cover
                    raise ValueError("Discovered stacked identity lost its manifest.")
                stack_receipt = dict(discovered_receipt)
                stack_frame = resume.frame
                _promote_stacked_attempt_identity(
                    state,
                    stack_receipt=stack_receipt,
                    checkpoint_identity=checkpoint_identity,
                    sample_fraction=args.sample_fraction,
                    sample_seed=args.sample_seed,
                    timestamp=started_ts,
                )
                _append_phase(state, "checkpoint_loaded")
                if resume.stage == "assembled":
                    acs_rent_donor = load_acs_2022_rent_donor(args.acs_rent_h5)
                    acs_bedroom_donor = _load_acs_bedroom_donor(
                        args, acs_source_manifest=acs_source_manifest
                    )
                    puf_donor, _puf_donor_build = _load_puf_donor(args)
                    _validate_resumed_puf_donor(
                        puf_donor,
                        checkpoint_store.input_receipts,
                    )
                    _append_phase(state, "resume_donors_loaded")

        # The pool's check run, which carries the stages the checkpoints up to
        # the resumed one saved (microcosm#1585 item 11).
        pool_checks = _open_pool_check_run(
            args,
            checkpoint_root=outputs.checkpoint_root,
            resumed_from=None if resume is None else resume.stage,
            conditions={
                "location_rule_block_v1": _is_block_location(args),
                "legacy_two_spine": False,
            },
            reduced_build=(
                ReducedBuild(sample_fraction=float(args.sample_fraction))
                if args.sample_fraction < 1.0
                else None
            ),
        )

        if resume is None:
            loaded = _load_inputs(args, acs_source_manifest=acs_source_manifest)
            _append_phase(state, "sources_loaded")
            assert_operator_free_source_frame(
                loaded.asec,
                label="ASEC raw-stage stacked input",
            )
            assert_operator_free_source_frame(
                loaded.acs,
                label="ACS native-mapped stacked input",
                native_inputs=loaded.acs_native_inputs,
            )
            stack = assemble_stacked_spine(
                loaded.asec,
                loaded.acs,
                sample_fraction=args.sample_fraction,
                sample_seed=args.sample_seed,
            )
            if geography_contract is None:
                puma_ladder = load_us_puma_ladder(args.puma_ladder)
                (
                    stack_frame,
                    geography_assignment_receipt,
                    assigned_target_districts,
                ) = _assign_stacked_household_geography(
                    stack.frame,
                    ladder=puma_ladder,
                    crosswalk=congressional_district_crosswalk,
                )
            else:
                cps_asec_paths, cps_asec_pins = _cps_asec_h5_arguments(args)
                _require_cps_asec_pins_match_raw_stage(
                    loaded.asec_raw_stage_checkpoint,
                    cps_asec_pins,
                )
                (
                    stack_frame,
                    geography_assignment_receipt,
                    assigned_target_districts,
                ) = _assign_stacked_household_block_location(
                    stack.frame,
                    ladder=load_us_location_ladder(args.block_ladder),
                    crosswalk=congressional_district_crosswalk,
                    cps_household_geography=load_cps_household_geography(
                        cps_asec_paths
                    ),
                    contract=geography_contract,
                )
            if assigned_target_districts != geography_target_districts:
                raise ValueError(
                    "Post-assembly geography assignment changed the authenticated "
                    "crosswalk target universe."
                )
            _append_phase(state, "geography_assigned")
            stack_receipt = stack.receipt
            puf_donor = loaded.puf_donor
            acs_rent_donor = loaded.acs_rent_donor
            acs_bedroom_donor = loaded.acs_bedroom_donor
            checkpoint_identity = _stacked_checkpoint_base_identity(
                verified_inputs,
                stack_receipt=stack_receipt,
                sample_fraction=args.sample_fraction,
                sample_seed=args.sample_seed,
                clone_attachment_fraction=args.clone_attachment_fraction,
                clone_attachment_seed=args.clone_attachment_seed,
                geography_contract=geography_contract,
            )
            _promote_stacked_attempt_identity(
                state,
                stack_receipt=stack_receipt,
                checkpoint_identity=checkpoint_identity,
                sample_fraction=args.sample_fraction,
                sample_seed=args.sample_seed,
                timestamp=started_ts,
            )
            checkpoint_store = _PoolStageCheckpointStore(
                outputs.checkpoint_root,
                base_identity=checkpoint_identity,
                materializer_version=POOL_STAGE_CHECKPOINT_MATERIALIZER_VERSION,
            )
            outputs = _with_checkpoint_identity(
                outputs,
                base_identity_sha256=checkpoint_store.base_identity_sha256,
            )
            checkpoint_store.bind_input_receipts(_loaded_input_receipts(loaded))

        if (
            checkpoint_store is None
            or checkpoint_identity is None
            or stack_frame is None
            or stack_receipt is None
        ):  # pragma: no cover - cold/resume branches establish all four
            raise AssertionError("Stacked checkpoint routing did not initialize.")

        result = build_stacked_pool(
            stack_frame,
            expected_stack_receipt=stack_receipt,
            geography_assignment_receipt=geography_assignment_receipt,
            geography_target_districts=geography_target_districts,
            release_id=state.build_id,
            puf_donor=puf_donor,
            acs_rent_donor=acs_rent_donor,
            acs_bedroom_donor=acs_bedroom_donor,
            primary_qrf_checkpoint_dir=outputs.primary_qrf_checkpoint_dir,
            acs_transfer_checkpoint_dir=outputs.acs_transfer_checkpoint_dir,
            checkpoint_identity=checkpoint_store.base_identity,
            clone_attachment_fraction=args.clone_attachment_fraction,
            clone_attachment_seed=args.clone_attachment_seed,
            checkpoint=pool_checks.saving(checkpoint_store.write),
            resume=resume,
            phase_reached=lambda phase: _append_phase(state, phase),
        )
        pool_checks.run.finish()
        result = _with_report_failures(
            result,
            _report_run_failed_verdicts(pool_checks.run, held=result.terminal_gates),
        )
        terminal_receipt_path = _write_stacked_terminal_gate_receipt(
            result,
            outputs=outputs,
            run_config=run_config,
        )
        state.gate_verdicts = {
            gate.name: {
                "verdict": "passed" if gate.passed else "failed",
                "receipt": (
                    f"{_local_artifact_reference(terminal_receipt_path)}"
                    f"#/terminal_gates/gates/{gate.name}"
                ),
            }
            for gate in result.terminal_gates
        }
        _append_phase(state, "terminal_receipt_written")
        checkpoint_provenance = checkpoint_store.provenance(
            primary_qrf_checkpoint_dir=outputs.primary_qrf_checkpoint_dir,
            acs_transfer_checkpoint_dir=outputs.acs_transfer_checkpoint_dir,
        )
        _write_stacked_outputs(
            result,
            outputs=outputs,
            verified_inputs=verified_inputs,
            acs_source_manifest=acs_source_manifest,
            input_receipts=checkpoint_store.input_receipts,
            checkpoint_provenance=checkpoint_provenance,
            sample_fraction=args.sample_fraction,
            sample_seed=args.sample_seed,
            clone_attachment_fraction=args.clone_attachment_fraction,
            clone_attachment_seed=args.clone_attachment_seed,
            run_config=run_config,
            geography_contract=geography_contract,
        )
        _append_phase(state, "publication_completed")
        state.artifact_location = _local_artifact_reference(outputs.pool_h5)
    except Exception as error:
        error_path = _stacked_error_receipt_path(
            outputs,
            build_id=state.build_id,
        )
        _atomic_write_json(
            error_path,
            {
                "artifact_kind": "populace_us_stacked_pool_error_receipt",
                "schema_version": 1,
                "pipeline": _STACKED_PIPELINE,
                "build_id": state.build_id,
                "run_config": _stacked_run_config_receipt(run_config),
                "phases_reached": state.phases_reached,
                "gate_verdicts": state.gate_verdicts,
                "error_type": f"{type(error).__module__}.{type(error).__qualname__}",
                "message": str(error),
            },
        )
        state.gate_verdicts = {
            **({} if set(state.gate_verdicts) == {"pipeline"} else state.gate_verdicts),
            "pipeline_error": {
                "verdict": "error",
                "receipt": f"{_local_artifact_reference(error_path)}#/error_type",
            },
        }
        _append_phase(state, "error")
        _record_stacked_terminal_attempt(
            state=state,
            outputs=outputs,
            started_at=started_at,
            started_ts=started_ts,
            code_pin=code_pin,
            rung=rung,
            seed=logbook_seed,
            disposition="failed",
            predecessor=predecessor,
        )
        raise

    disposition = "iterating" if result.simulation_ready else "failed"
    spool_path = _record_stacked_terminal_attempt(
        state=state,
        outputs=outputs,
        started_at=started_at,
        started_ts=started_ts,
        code_pin=code_pin,
        rung=rung,
        seed=logbook_seed,
        disposition=disposition,
        predecessor=predecessor,
    )
    if not result.simulation_ready:
        _print_report_failures(pool_checks.run)
        print(
            "US stacked terminal gates failed; diagnostics and a non-ready "
            f"manifest were written to {outputs.agreement_diagnostics} and "
            f"{outputs.manifest}."
        )
        print(f"Wrote Logbook row: {spool_path}")
        return 1
    print(f"Wrote simulation-ready stacked pool: {outputs.pool_h5}")
    print(f"Wrote stacked pool manifest: {outputs.manifest}")
    print(f"Wrote Logbook row: {spool_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch to the stacked default or explicit legacy two-spine path."""

    args = _parse_arguments(argv)
    _require_location_rule_arguments(args)
    try:
        if args.legacy_two_spine:
            if getattr(args, "config_authority", "constants") != "constants":
                raise ValueError(
                    "--config-authority constants_adapter is available only for "
                    "the stacked pipeline and cannot be combined with "
                    "--legacy-two-spine."
                )
            return _main_legacy(args)
        return _main_stacked(args)
    finally:
        _POOL_CHECK_RUN_CONTEXT.close()


#: Holds the pool's check run open until ``main`` returns or raises.
_POOL_CHECK_RUN_CONTEXT = ExitStack()

#: The file the run saves this process's stages to at a checkpoint, before
#: the stages new since the previous checkpoint go to that checkpoint's file.
_UNSAVED_CHECK_RESULTS = "unsaved.json"


def _pool_check_results_path(args: argparse.Namespace) -> Path:
    """``<out dir>/<pool stem>.check_results.json``, beside the pool's files."""

    out = Path(args.out).resolve()
    return out.parent / f"{out.stem}.{CHECK_RESULTS_FILENAME}"


@dataclass
class _PoolCheckResults:
    """The pool's open check run, and the check results of its checkpoints.

    Each checkpoint's file, ``<checkpoint root>/check_results/<stage>.json``,
    holds the stages this process decided since its previous checkpoint, so
    a run that resumes from a checkpoint carries the files up to it, each
    stage once.
    """

    run: CheckRun
    directory: Path
    saved: set[str] = field(default_factory=set)

    def save(self, checkpoint_stage: str) -> None:
        document = self.run.save()
        (part,) = document["parts"]
        new = [row for row in part["stages"] if row["stage"] not in self.saved]
        # Written as the runner writes its own files, not through the build
        # receipts' JSON preparation, so a carried stage holds each outcome as
        # the run decided it.
        target = self.directory / f"{checkpoint_stage}.json"
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(
            json.dumps(
                {**document, "parts": [{**part, "stages": new}]},
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)
        self.saved.update(row["stage"] for row in new)
        (self.directory / _UNSAVED_CHECK_RESULTS).unlink(missing_ok=True)

    def saving(
        self, write: Callable[[MultispinePoolCheckpoint], None]
    ) -> Callable[[MultispinePoolCheckpoint], None]:
        """``write``, after saving the checkpoint's check results: a
        checkpoint a later run resumes from has its stages saved. The
        wrapper's ``__wrapped__`` is ``write``."""

        @functools.wraps(write)
        def checkpoint(stage_checkpoint: MultispinePoolCheckpoint) -> None:
            self.save(stage_checkpoint.stage)
            write(stage_checkpoint)

        return checkpoint


def _open_pool_check_run(
    args: argparse.Namespace,
    *,
    checkpoint_root: Path,
    resumed_from: str | None,
    conditions: Mapping[str, bool],
    reduced_build: ReducedBuild | None,
) -> _PoolCheckResults:
    """Open the ``pool`` part's check run for this process.

    It is not a release candidate, and runs in ``--checks``'s mode. Under
    ``enforce`` a stage that blocks stops the build: the location,
    hours-worked and weights-audit stages raise there, and the end stage
    marks the pool not ready. Under ``report`` no stage stops it, and at its
    end every failed verdict marks the pool not ready
    (:func:`_report_run_failed_verdicts`). A cold run removes every checkpoint's
    check results; a run resumed from a checkpoint carries the files up to
    it and removes the later ones. The run's results go beside ``--out``'s
    pool (:func:`_pool_check_results_path`).
    """

    directory = Path(checkpoint_root) / STEP_CHECK_RESULTS_DIRECTORY
    reached = (
        0
        if resumed_from is None
        else POOL_CHECKPOINT_STAGE_ORDER.index(resumed_from) + 1
    )
    run = _POOL_CHECK_RUN_CONTEXT.enter_context(
        open_check_run(
            us_part_manifest(US_POOL_PART),
            US_POOL_PART,
            release_id=f"us-multispine-pool:{Path(args.out).name}",
            results_path=_pool_check_results_path(args),
            release_candidate=False,
            save_path=directory / _UNSAVED_CHECK_RESULTS,
            carry_from=[
                (stage, directory / f"{stage}.json")
                for stage in POOL_CHECKPOINT_STAGE_ORDER[:reached]
            ],
            missing_file_advice=(
                "a checkpoint written before the pool saved its check results; "
                "a cold run records the stages it holds"
            ),
            discard=[
                directory / f"{stage}.json"
                for stage in POOL_CHECKPOINT_STAGE_ORDER[reached:]
            ],
            tool=globals(),
            reduced_build=reduced_build,
            conditions=conditions,
            mode=args.checks,
        )
    )
    return _PoolCheckResults(run=run, directory=directory)


if __name__ == "__main__":
    raise SystemExit(main())
