"""Build a nullable ASEC-by-PUF plus ACS multispine staging artifact.

This tool starts from the dense, input-complete ASEC-by-PUF H5 produced by
the US input-family pipeline. It acquires the byte-pinned ACS PUMS archives,
loads and maps the ACS spine, transfers model input leaves from the dense
donor, assigns the PUMA-anchored state/CD/county geography ladder, audits every
fit's resolved typed weight kind, and writes the combined base. Calibration is
deliberately downstream.

``--location-rule block_v1`` (microcosm#696; default ``legacy``) replaces the
PUMA-ladder assignment with one 2020 census block per household from
``--block-ladder``: ACS rows draw within their observed PUMA, donor rows keep the
block their ``block_v1`` base drew within their CPS source geography (a base
located under any other rule is refused before the ACS fetch), and every
geography derives from the block. The block-location gate is then a hard
failure, and the rule, seed and both ladders' sha256 are recorded in the
summary (``household_location``, ``orchestration``, ``geography_ladder``) and
the staging H5's root attributes. The legacy default is unchanged.

The ESI employer premium (microcosm#454) is qualified on the donor before the
ACS fetch, transferred onto the ACS spine and anchored by
:mod:`microcosm.build.us_runtime.acs_local_esi_premiums`, and graded by both
ESI gates on the final frame before export; a red gate stops the build before
the staging H5 is written. ``--allow-esi-premium-gaps`` (diagnostic builds
only) records a refused donor and red gates in the summary
(``local_esi_premiums``) instead.

``--allow-default-donor-column COLUMN=REASON`` (repeatable; default none) lets
the dense-donor coverage gate accept a transfer-consumed donor column although
every donor value equals the engine default. It skips that one failure only:
an absent, unknown or not transfer-consumed column is still refused, and so is
an allowance for a column with donor signal. The summary records each
allowance and its reason (``allowed_default_donor_columns``,
``orchestration.allow_default_donor_columns``) and a reviewed limitation. It
exists for the County Files proof of concept's patched donor (microcosm#922);
without it the gate, the outputs and the summary are unchanged. Temporary for
the County Files proof of concept (microcosm#1647); removal tracked in
microcosm#1661. Do not use for the final County Files build: its donor is a
new national build that carries these columns.

Export: the staging H5 is written a row range at a time from the pooled frame
(tracker task 2.5 · 3). ``_write_dataset`` hands each table's number and
Boolean arrays to ``write_streamed_nullable_us_h5`` 128 MiB at a time and each
string column and object array whole, stored as ``put_frame_table`` stores
them, then checks every stored value against the frame before it keeps the
file. ``_preflight_staging_export`` estimates that write's peak (the frame, two
row ranges, four copies of the largest column written whole and 512 MiB),
records it as ``staging_export_peak_estimate_bytes`` and refuses a write above
``POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES`` (30 GB by default).

Telemetry: after parsing its arguments the builder starts the emitter
(``microcosm.build.program_telemetry``, pipeline ``us_acs_multispine_staging``),
records a stage change at each main phase (``load_donor``,
``fetch_acs_sources``, ``build_multispine``, ``local_inputs``,
``audit_inputs``, ``export``) and then completion, or failure with the error.
The adapter records each phase's memory footprint and CPU time over the
builder's process tree (``microcosm.build.stage_resource_use``): the event
that ends each phase carries them, and the summary's ``stage_resource_use``
lists the five phases that end before it is written. ``export`` is still open
then, so its figures are in telemetry only (tracker task 3.1 · 1).
With ``MICROCOSM_TELEMETRY_REQUIRED=1``, which the Modal stage runner sets, an
emitter that cannot be used stops the builder before it reads any input.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    # The same start-up step as tools/build_us_acs_multispine_base.py, for a
    # direct run of this file: it comes before numpy loads and does not run on
    # import. The helper is in tools/, which a direct run does not have on its
    # path. E402 is ignored for this file in pyproject for this block.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from us_build_thread_environment import (
        apply_resource_options,
        set_build_thread_environment,
    )

    del sys.path[0]
    # --memory-budget and --max-cores reach MICROCOSM_MEMORY_BUDGET and
    # MICROCOSM_MAX_CORES first, so every thread count, and every child
    # process, is held to them (tracker task 1.8 · 1).
    apply_resource_options(sys.argv[1:])
    set_build_thread_environment()

import argparse
import gc
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build import (
    FitWeightRecord,
    GateResult,
    default_valued_columns_gate,
    host_resources,
    weights_audit_gate,
)
from microcosm.build.program_telemetry import program_telemetry
from microcosm.build.resource_plan import (
    BatchSize,
    HouseholdLimit,
    InvocationPlans,
    resource_plan,
)
from microcosm.build.serialization_dtypes import CANONICAL_STRING_DTYPE
from microcosm.build.stage_resource_use import stage_resource_use_block
from microcosm.build.telemetry_emitter import LocalTelemetryEmitter
from microcosm.build.us_runtime import acs_sources
from microcosm.build.us_runtime.acs_inputs import acs_self_employment_identity_gate
from microcosm.build.us_runtime.acs_local_auto_loans import (
    load_acs_local_auto_loans_donor,
)
from microcosm.build.us_runtime.acs_local_cps_predictors import (
    ACS_LOCAL_OBBBA_INPUTS_ISSUE,
    AcsLocalDonor,
)
from microcosm.build.us_runtime.acs_local_dependent_income import (
    ACS_LOCAL_DEPENDENT_INCOME_KEY,
    acs_local_dependent_income_signal_gate,
)
from microcosm.build.us_runtime.acs_local_esi_premiums import (
    acs_local_esi_premium_gate_payload,
    acs_local_esi_premium_gates,
    acs_local_esi_premium_transfer_target_families,
    prepare_acs_local_esi_premium_donor,
)
from microcosm.build.us_runtime.acs_local_farm_rent_holders import (
    ACS_LOCAL_FARM_RENT_HOLDERS_KEY,
    acs_local_farm_rent_holders_signal_gate,
)
from microcosm.build.us_runtime.acs_local_hours import (
    ACS_UNDER15_ZERO_POLICY,
    acs_local_hours_signal_gate,
    acs_local_transfer_target_families,
    prepare_acs_local_hours_donor,
)
from microcosm.build.us_runtime.acs_local_immigration import (
    ACS_LOCAL_IMMIGRATION_ISSUE,
    acs_local_immigration_signal_gate,
    require_acs_local_immigration_donor,
    with_acs_local_immigration_inputs,
)
from microcosm.build.us_runtime.acs_local_income import (
    ACS_LOCAL_INCOME_TRANSFER_ISSUE,
    acs_local_income_transfer_signal_gate,
    require_acs_local_income_donor,
)
from microcosm.build.us_runtime.acs_local_overtime import (
    load_acs_local_overtime_donor,
)
from microcosm.build.us_runtime.acs_local_receipt_anchors import (
    ACS_LOCAL_RECEIPT_ANCHOR_ISSUE,
    acs_local_receipt_anchor_signal_gate,
)
from microcosm.build.us_runtime.acs_local_snap_asset_predictors import (
    ACS_LOCAL_SNAP_ASSET_PREDICTORS_ISSUE,
    ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY,
    acs_local_snap_asset_predictor_signal_gate,
    require_acs_snap_asset_donor,
)
from microcosm.build.us_runtime.acs_local_spm_units import (
    ACS_LOCAL_SPM_UNIT_ISSUE,
    acs_local_spm_unit_signal_gate,
)
from microcosm.build.us_runtime.acs_local_ssi_disability import (
    ACS_LOCAL_SSI_DISABILITY_ISSUE,
    acs_local_ssi_disability_signal_gate,
    load_acs_local_ssi_disability_donor,
    require_acs_local_ssi_disability_donor,
    with_acs_local_ssi_disability_criteria,
)
from microcosm.build.us_runtime.acs_local_start_receipts import (
    ACS_LOCAL_START_RECEIPTS_ISSUE,
    ACS_LOCAL_START_RECEIPTS_KEY,
    acs_local_start_receipts,
)
from microcosm.build.us_runtime.acs_local_tax_scale_predictors import (
    ACS_LOCAL_TAX_SCALE_PREDICTORS_ISSUE,
    ACS_LOCAL_TAX_SCALE_PREDICTORS_KEY,
    acs_local_tax_scale_predictor_signal_gate,
    acs_local_tax_scale_transfer_calls,
)
from microcosm.build.us_runtime.acs_local_tips import load_acs_local_tips_donor
from microcosm.build.us_runtime.acs_local_voluntary_filing import (
    ACS_LOCAL_VOLUNTARY_FILING_ISSUE,
    load_acs_local_voluntary_filing_donor,
    with_acs_local_voluntary_filing,
)
from microcosm.build.us_runtime.acs_local_work_disability import (
    ACS_DISABILITY_ITEMS,
    ACS_LOCAL_DISABILITY_COLUMNS,
    ACS_LOCAL_WORK_DISABILITY_ISSUE,
    ACS_NATIVE_PROVENANCE,
    acs_local_work_disability_signal_gate,
)
from microcosm.build.us_runtime.acs_multispine import (
    AcsMultispineResult,
    build_optional_acs_multispine,
)
from microcosm.build.us_runtime.acs_own_investment import require_own_investment
from microcosm.build.us_runtime.acs_pums import (
    ACS_2024_1YR_SPINE,
    DEFAULT_CHUNKSIZE,
    AcsPumsSource,
)
from microcosm.build.us_runtime.acs_transfer import (
    ACS_DONOR_CHANNEL_AUTO,
    ASEC_PUF_DONOR_SPINE,
    DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
    TargetFamilies,
    acs_derived_transfer_expectations,
    acs_transfer_donor_requirements,
    declared_acs_transfer_target_families,
    default_acs_transfer_target_families,
    resolve_acs_donor_channel,
)
from microcosm.build.us_runtime.base_pool import (
    ACS_POOL_DONOR_LOCATION_REFUSAL,
    ACS_POOL_LOCATION_CLONES_REFUSAL,
    DONOR_BLOCK_PRESERVED,
    spine_column,
)
from microcosm.build.us_runtime.block_location import (
    POPULACE_BLOCK_LADDER_SHA256_ATTR,
    POPULACE_BLOCK_LADDER_VINTAGES_ATTR,
    POPULACE_LOCATION_CLONES_ATTR,
    POPULACE_LOCATION_RULE_ATTR,
    POPULACE_LOCATION_SEED_ATTR,
    US_LOCATION_RULE_BLOCK_V1,
    US_LOCATION_RULE_CHOICES,
    US_LOCATION_RULE_LEGACY,
    UsLocationLadder,
    load_us_location_ladder,
    location_geography_columns,
    us_block_location_gate,
)
from microcosm.build.us_runtime.h5_io import (
    StreamedEntityTable,
    assert_h5_unchanged,
    refuse_denied_frame,
    refuse_denied_pool_h5,
    write_streamed_nullable_us_h5,
)
from microcosm.build.us_runtime.org_wages import (
    require_us_occupation_and_work_experience_inputs,
)
from microcosm.build.us_runtime.puma_ladder import (
    PUMA_LADDER_ARTIFACT_SHA256_ATTR,
    PUMA_LADDER_VINTAGES_ATTR,
    UsPumaLadder,
    load_us_puma_ladder,
)
from microcosm.build.us_runtime.spm_independence_role import (
    us_declared_dataset_source_inputs,
)
from microcosm.build.us_runtime.spm_measurement_gate import engine_scopes_spm_universe
from microcosm.build.us_runtime.spm_role_source import NATIVE_SPM_ROLE
from microcosm.build.us_runtime.ssi_disability_criteria import (
    SIPP_2023_SSI_DISABILITY_DONOR_SHA256,
    fetch_sipp_2023_ssi_disability_donor,
)
from microcosm.frame import (
    Frame,
    WeightKind,
    Weights,
    read_frame_table,
)
from microcosm.frame.materialize import nullable_boolean_values_and_mask
from microcosm.frame.units import US_SCHEMA

PERIOD = 2024
# This implementation moved from tools/ into tools/_legacy/ unchanged.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUTS_DIR = _REPOSITORY_ROOT / "inputs" / "acs_2024_1yr"
DEFAULT_PUMA_LADDER = _REPOSITORY_ROOT / "build" / "us" / "us_puma_ladder_2020.npz"
DEFAULT_N_ESTIMATORS = 32
DEFAULT_STAGING_EXPORT_PEAK_LIMIT_BYTES = int(
    os.environ.get("POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES", 30_000_000_000)
)
_STAGING_EXPORT_FIXED_OVERHEAD_BYTES = 512 * 1024**2
#: Bytes of one row range of one number or Boolean array that the staging
#: write holds at a time (tracker task 2.5 · 3); the calibrated write in
#: tools/build_us_acs_local_release.py uses the same size.
_STAGING_EXPORT_RANGE_BYTES = 128 * 1024 * 1024
#: How many copies of the largest column written whole (one string column, or
#: a table's object columns, which pandas pickles as one array) the estimate
#: counts the staging write as holding at once. Writing holds two (the stored
#: form and its pickled bytes). Checking the file holds at most three: the
#: column read back (strings in pandas' Arrow form), its conversion to the
#: canonical string dtype and the frame's column converted the same way; each
#: column's copies are released before the next is read. Four leaves room.
_STAGING_EXPORT_WHOLE_COLUMN_COPIES = 4
_PACKAGED_MANIFEST_REFERENCE = (
    "package:microcosm.build.us_runtime/acs_2024_1yr_sources.json"
)
#: The raw ACS items a native disability receipt must name (microcosm#1021).
_NATIVE_DISABILITY_SOURCES: dict[str, tuple[str, ...]] = {
    "is_disabled": ACS_DISABILITY_ITEMS,
    "is_blind": ("DEYE",),
}


#: H5 root attributes that record a build's household location rule. The
#: base-H5 line writes the first three under ``block_v1``, and the stacked pool
#: writes all five; this line writes them (plus the PUMA ladder's
#: ``PUMA_LADDER_ARTIFACT_SHA256_ATTR`` / ``PUMA_LADDER_VINTAGES_ATTR``) on its
#: staging H5 only under ``block_v1`` (a legacy staging H5 is unchanged).
LOCATION_RULE_ATTR = POPULACE_LOCATION_RULE_ATTR
LOCATION_SEED_ATTR = POPULACE_LOCATION_SEED_ATTR
LOCATION_CLONES_ATTR = POPULACE_LOCATION_CLONES_ATTR
LOCATION_BLOCK_LADDER_SHA256_ATTR = POPULACE_BLOCK_LADDER_SHA256_ATTR
LOCATION_BLOCK_LADDER_VINTAGES_ATTR = POPULACE_BLOCK_LADDER_VINTAGES_ATTR


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Append the pinned ACS 2024 1-year PUMS spine to an already-built "
            "dense ASEC-by-PUF base. The nullable result has reviewed source-"
            "universe limitations and is simulation-ready except for the "
            "downstream calibration solve."
        )
    )
    parser.add_argument("--base-h5", required=True, type=Path)
    parser.add_argument("--acs-student-rule", action="store_true")
    parser.add_argument("--acs-own-children", action="store_true")
    parser.add_argument("--out-h5", required=True, type=Path)
    parser.add_argument(
        "--own-investment",
        action="store_true",
        help="Split each ACS head's and spouse's own adjusted investment answer.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help=(
            "JSON build summary path. Defaults to OUT-H5 with a .summary.json suffix."
        ),
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        help="Strict ACS source manifest override; defaults to the packaged pin.",
    )
    parser.add_argument(
        "--inputs-dir",
        default=DEFAULT_INPUTS_DIR,
        type=Path,
        help="Hash-verified ACS archive cache (default: inputs/acs_2024_1yr).",
    )
    parser.add_argument(
        "--puma-ladder",
        default=DEFAULT_PUMA_LADDER,
        type=Path,
        help=(
            "Validated national PUMA-ladder NPZ (default: "
            "build/us/us_puma_ladder_2020.npz)."
        ),
    )
    parser.add_argument(
        "--max-households",
        type=_positive_int,
        help="Optional deterministic smoke limit applied after ACS household sort.",
    )
    parser.add_argument("--period", default=PERIOD, type=_positive_int)
    parser.add_argument("--chunksize", default=DEFAULT_CHUNKSIZE, type=_positive_int)
    parser.add_argument("--acs-share", default=0.5, type=_open_unit_interval)
    parser.add_argument(
        "--acs-family-links",
        action="store_true",
        help="Use ACS SFN and SFR to link related subfamilies and count own children.",
    )
    parser.add_argument("--seed", default=0, type=_nonnegative_int)
    parser.add_argument(
        "--hours-under15-policy",
        choices=[ACS_UNDER15_ZERO_POLICY],
        default=None,
        help="Explicit modeled hours completion for unresolved ACS children; disabled by default.",
    )
    parser.add_argument(
        "--geography-seed",
        default=0,
        type=_nonnegative_int,
        help="Deterministic PUMA/CD/county assignment seed (default: 0).",
    )
    parser.add_argument(
        "--location-rule",
        choices=US_LOCATION_RULE_CHOICES,
        default=US_LOCATION_RULE_LEGACY,
        help=(
            "Household location rule (default: legacy, the PUMA-ladder draw "
            "seeded by --geography-seed). block_v1 (microcosm#696) gives every "
            "household one 2020 census block drawn by population within its "
            "finest source geography (ACS: observed PUMA; an ASEC-by-PUF donor "
            "keeps the block its base drew) and derives every other geography "
            "from the block. Requires --block-ladder and a --base-h5 built "
            "with --location-rule block_v1, in which every donor carries a "
            "block; any other base is refused."
        ),
    )
    parser.add_argument(
        "--location-seed",
        default=0,
        type=_nonnegative_int,
        help="block_v1 location seed (default: 0; legacy refuses non-zero).",
    )
    parser.add_argument(
        "--location-clones",
        default=1,
        type=_positive_int,
        help=(
            "block_v1 location clones per household (default: 1; values above "
            "1 are refused on this line for now, see the error for why)."
        ),
    )
    parser.add_argument(
        "--block-ladder",
        type=Path,
        help=(
            "Block-ladder NPZ carrying the per-block 2020 PUMA (required by, "
            "and only accepted with, --location-rule block_v1). The PUMA "
            "ladder is still loaded for its coverage summary and downstream "
            "population targets."
        ),
    )
    parser.add_argument(
        "--n-estimators",
        default=DEFAULT_N_ESTIMATORS,
        type=_positive_int,
    )
    parser.add_argument(
        "--max-targets-per-fit",
        default=DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
        type=_positive_int,
        help="Maximum QRF targets chained together in one ACS transfer batch (default: 8).",
    )
    parser.add_argument(
        "--donor-channel",
        default=ACS_DONOR_CHANNEL_AUTO,
        help=(
            "ASEC-by-PUF support channel used by transfer. The default selects "
            "the appropriate support channel for each input family."
        ),
    )
    parser.add_argument(
        "--sipp-donor",
        type=Path,
        help=(
            "Local copy of the sha-pinned full SIPP 2023 public-use file "
            "(pu2023.csv) for the ACS rows' SSI disability criteria "
            f"({ACS_LOCAL_SSI_DISABILITY_ISSUE}). Defaults to the canonical "
            "cache, downloading the pinned 3.73 GB file on first use."
        ),
    )
    parser.add_argument(
        "--sipp-tip-donor",
        type=Path,
        help=(
            "Local copy of the donor release's sha-pinned SIPP 2023 tip "
            "extract for the ACS rows' tip income "
            f"({ACS_LOCAL_OBBBA_INPUTS_ISSUE}). Defaults to the canonical "
            "cache, downloading the pinned file on first use."
        ),
    )
    parser.add_argument(
        "--org-wages-donor",
        type=Path,
        help=(
            "Local copy of the donor release's content-pinned 2024 CPS ORG "
            "wage donor (census_cps_org_2024_wages.csv.gz) for the ACS rows' "
            f"FLSA overtime premium ({ACS_LOCAL_OBBBA_INPUTS_ISSUE}). Defaults "
            "to the canonical cache, building it from the twelve 2024 Census "
            "basic-month files on first use."
        ),
    )
    parser.add_argument(
        "--scf-summary-extract",
        type=Path,
        help=(
            "Local copy of a pinned SCF 2022 summary-extract member "
            "(rscfp2022.dta) for the ACS households' car-loan interest "
            f"({ACS_LOCAL_OBBBA_INPUTS_ISSUE}). Defaults to the canonical "
            "cache, fetching the current reissue on first use."
        ),
    )
    parser.add_argument(
        "--scf-full-extract",
        type=Path,
        help=(
            "Local copy of the pinned SCF 2022 full-extract member "
            "(p22i6.dta) for the ACS households' car-loan interest "
            f"({ACS_LOCAL_OBBBA_INPUTS_ISSUE}). Defaults to the canonical "
            "cache, fetching it on first use."
        ),
    )
    parser.add_argument(
        "--allow-esi-premium-gaps",
        action="store_true",
        help=(
            "Diagnostic escape hatch (microcosm#454): build from a donor "
            "release that predates the meps_esi_premiums stage. No row then "
            "carries employer_sponsored_insurance_premiums and both ESI gates "
            "are red; what was red is written to the staging summary. A donor "
            "that carries the column but fails qualification leaves it null "
            "on the ACS spine, which the release tool refuses. Release builds "
            "must leave this unset."
        ),
    )
    parser.add_argument(
        "--donor-release-manifest",
        type=Path,
        help=(
            "release_manifest.json of the published release BASE-H5 came "
            "from. When given, the donor H5's sha256 must match the "
            "manifest's root microdata artifact, and the donor release "
            "identity is pinned into the staging summary."
        ),
    )
    parser.add_argument(
        "--allow-default-donor-column",
        action="append",
        metavar="COLUMN=REASON",
        help=(
            "Let the dense-donor coverage gate accept the transfer-consumed "
            "donor column COLUMN although every donor value equals the engine "
            "default, for the stated REASON; repeat for more columns (default: "
            "none). Only that failure is skipped: an absent, unknown or not "
            "transfer-consumed column is still refused, and so is an allowance "
            "for a column with donor signal. Each allowance and its reason is "
            "recorded in the summary (microcosm#922). Temporary for the County "
            "Files proof of concept (microcosm#1647); removal tracked in "
            "microcosm#1661. Do not use for the final County Files build."
        ),
    )
    host_resources.add_resource_arguments(parser)
    return parser.parse_args(argv)


#: The reviewed limitation an allowance adds to the staging summary.
DEFAULT_DONOR_COLUMN_LIMITATION = "allowed_default_valued_donor_columns"
DEFAULT_DONOR_COLUMN_ISSUE = "microcosm#922"


def _default_donor_column_allowances(
    values: list[str] | None,
) -> dict[str, str]:
    """``--allow-default-donor-column`` values as ``{column: reason}``."""

    allowances: dict[str, str] = {}
    for value in values or ():
        column, separator, reason = value.partition("=")
        column, reason = column.strip(), reason.strip()
        if not separator or not column or not reason:
            raise SystemExit(
                f"--allow-default-donor-column {value!r} must be COLUMN=REASON "
                "with a column name and a non-empty reason."
            )
        if column in allowances:
            raise SystemExit(
                f"--allow-default-donor-column names {column!r} more than once."
            )
        allowances[column] = reason
    return allowances


def _donor_release_identity(
    manifest_path: Path | None,
    base_sha256: str,
) -> dict[str, object] | None:
    """Verify the donor H5 against its release manifest and pin its identity.

    The identity names the donor build so that
    :func:`microcosm.data.build_folder_manifests.referenced_build` can find
    its files (microcosm#1570). A donor whose manifest is in the build-folder
    layout (``release`` and ``build`` as strings, no ``revision`` on its
    artifacts) is named by ``repo_id``, ``release`` and ``build``; a donor
    that keeps only its tag (a ``build`` object) by its ID, as
    ``release_id``, and its ``revision``. A manifest with parts of both
    layouts is refused.
    """

    if manifest_path is None:
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"Cannot read donor release manifest {manifest_path}: {exc}."
        ) from exc
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise SystemExit(
            f"Donor release manifest {manifest_path} carries no artifacts map."
        )
    microdata = [
        (name, entry)
        for name, entry in artifacts.items()
        if isinstance(entry, dict) and entry.get("kind") == "microdata"
    ]
    if len(microdata) != 1:
        raise SystemExit(
            "Donor release manifest must carry exactly one microdata "
            f"artifact; found {sorted(name for name, _ in microdata)}."
        )
    name, entry = microdata[0]
    if entry.get("sha256") != base_sha256:
        raise SystemExit(
            "Donor H5 sha256 does not match its release manifest: base-h5 "
            f"is {base_sha256} but {manifest_path} pins "
            f"{entry.get('sha256')!r} for {name!r}. Refusing to transfer "
            "from an unverified donor."
        )
    release, build = manifest.get("release"), manifest.get("build")
    if "release" in manifest or isinstance(build, str):
        if not (
            isinstance(release, str) and release and isinstance(build, str) and build
        ):
            raise SystemExit(
                f"Donor release manifest {manifest_path} is in neither layout: a "
                "build-folder manifest names its release and its build as "
                f"strings, a tagged one has a build object (release={release!r}, "
                f"build={build!r})."
            )
        pinned = sorted(
            key
            for key, artifact in artifacts.items()
            if isinstance(artifact, dict) and "revision" in artifact
        )
        if pinned:
            raise SystemExit(
                f"Donor release manifest {manifest_path} names release {release!r} "
                f"and build {build!r}, but it pins revision on artifacts {pinned}; "
                "a build folder has no tag."
            )
        return {
            "manifest_path": str(manifest_path.resolve()),
            "artifact": name,
            "repo_id": entry.get("repo_id"),
            "release": release,
            "build": build,
            "sha256": entry.get("sha256"),
            "dataset_role": manifest.get("dataset_role"),
            "is_default": manifest.get("is_default"),
        }
    build = build if isinstance(build, dict) else {}
    return {
        "manifest_path": str(manifest_path.resolve()),
        "artifact": name,
        "release_id": build.get("build_id"),
        "revision": entry.get("revision"),
        "repo_id": entry.get("repo_id"),
        "sha256": entry.get("sha256"),
        "dataset_role": manifest.get("dataset_role"),
        "is_default": manifest.get("is_default"),
    }


#: The telemetry pipeline this builder reports under.
TELEMETRY_PIPELINE = "us_acs_multispine_staging"
#: The run's resource plan, beside the summary (tracker task 1.8 · 4): one
#: entry per invocation, with the stages it finished.
RESOURCE_PLAN_FILENAME = "resource_plan.json"


def _validate_location_arguments(args: argparse.Namespace) -> None:
    """Refuse location flags the selected rule would silently ignore."""

    if args.location_rule == US_LOCATION_RULE_LEGACY:
        if args.location_seed != 0 or args.location_clones != 1:
            raise SystemExit(
                "--location-seed and --location-clones apply only to "
                "--location-rule block_v1; the legacy rule is seeded by "
                f"--geography-seed (got --location-seed {args.location_seed}, "
                f"--location-clones {args.location_clones})."
            )
        if args.block_ladder is not None:
            raise SystemExit(
                "--block-ladder is only used by --location-rule block_v1; the "
                "legacy rule assigns geography from --puma-ladder."
            )
        return
    if args.block_ladder is None:
        raise SystemExit("--location-rule block_v1 requires --block-ladder.")
    if args.location_clones > 1:
        raise SystemExit(ACS_POOL_LOCATION_CLONES_REFUSAL)
    if args.geography_seed != 0:
        raise SystemExit(
            "--geography-seed seeds only the legacy PUMA-ladder draw; under "
            "--location-rule block_v1 use --location-seed (refusing "
            f"--geography-seed {args.geography_seed} rather than ignoring it)."
        )


def _base_location_rule(path: Path) -> dict[str, object]:
    """The donor base's recorded location rule, from its H5 root attributes.

    A base H5 without :data:`LOCATION_RULE_ATTR` predates the attribute, so
    its rule is recorded as ``legacy``.
    """

    with pd.HDFStore(path, mode="r") as store:
        attributes = store.get_node("/")._v_attrs
        names = set(attributes._v_attrnames)
        recorded = {
            key: _attribute_text(attributes[key])
            for key in (LOCATION_RULE_ATTR, LOCATION_SEED_ATTR, LOCATION_CLONES_ATTR)
            if key in names
        }
    return {
        "location_rule": recorded.get(LOCATION_RULE_ATTR, US_LOCATION_RULE_LEGACY),
        "recorded": LOCATION_RULE_ATTR in recorded,
        "attributes": recorded,
    }


def _attribute_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        return _attribute_text(value.item())
    return str(value)


def _engine_versions() -> dict[str, str | None]:
    """The engine this staging runs, for R2 to match before it loads the file.

    Staging audits the nulls of every input the installed policyengine-us
    defines (``reviewed_engine_input_nulls``), so its summary only holds for
    that engine. Require the core pinned for the US engine.
    """

    from importlib.metadata import PackageNotFoundError, version

    from microcosm.build.us_runtime.local_engine import checked_core

    try:
        engine = version("policyengine-us")
    except PackageNotFoundError:
        engine = None
    return {
        "policyengine_core": checked_core(
            _REPOSITORY_ROOT / "uv.lock", stage="staging"
        ),
        "policyengine_us": engine,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # The run's resource plan (tracker task 1.8 · 4): its telemetry run's
    # first event carries it, and a file beside the summary keeps it once the
    # run has finished. A smoke run's --max-households cap goes in it, so the
    # per-stage cost model leaves its figures out (tracker task 2.6 · 1).
    plan = resource_plan(
        host_resources.report_resource_budget(args),
        options=args,
        batch_size=BatchSize("--chunksize", args.chunksize),
        household_limit=(
            None
            if args.max_households is None
            else HouseholdLimit("--max-households", args.max_households)
        ),
    )
    with program_telemetry(
        pipeline=TELEMETRY_PIPELINE,
        resource_plan=plan,
        record_stage_resources=True,
    ) as telemetry:
        summary_path = args.summary or args.out_h5.with_suffix(".summary.json")
        invocation = InvocationPlans(
            Path(summary_path).parent / RESOURCE_PLAN_FILENAME,
            plan,
            telemetry_run_id=telemetry.run.run_id,
        )
        result = _build(args, telemetry)
        if result == 0:
            invocation.add(["all"])
        return result


def _build(args: argparse.Namespace, telemetry: LocalTelemetryEmitter) -> int:
    telemetry.transition_stage("load_donor")
    summary_path = args.summary or args.out_h5.with_suffix(".summary.json")
    _validate_artifact_paths(args, summary_path=summary_path)
    _validate_location_arguments(args)
    default_donor_allowances = _default_donor_column_allowances(
        args.allow_default_donor_column
    )
    block_location = args.location_rule != US_LOCATION_RULE_LEGACY
    block_ladder: UsLocationLadder | None = None
    base_location: dict[str, object] | None = None
    if block_location:
        block_ladder = load_us_location_ladder(args.block_ladder)
        if block_ladder.puma is None:
            raise SystemExit(
                f"--block-ladder {args.block_ladder} carries no per-block 'puma' "
                "array; block_v1 ACS rows draw within their observed PUMA."
            )
        base_location = _base_location_rule(args.base_h5)
        if base_location["location_rule"] != US_LOCATION_RULE_BLOCK_V1:
            raise SystemExit(
                f"--base-h5 {args.base_h5} records location rule "
                f"{base_location['location_rule']!r}. "
                f"{ACS_POOL_DONOR_LOCATION_REFUSAL}"
            )

    started_on = _engine_versions()
    manifest = acs_sources.load_acs_source_manifest(args.source_manifest)
    manifest_file = _manifest_file(args.source_manifest)
    manifest_sha256 = _sha256(manifest_file)
    base_sha256 = _sha256(args.base_h5)
    donor_release = _donor_release_identity(args.donor_release_manifest, base_sha256)
    base = _load_base_frame(args.base_h5)
    _require_benefit_participation_inputs(base)
    _require_donor_spm_independence_role(base)
    _require_immigration_donor(base, period=args.period)
    _require_income_donor(base)
    _require_snap_asset_donor(base)
    _require_ssi_disability_donor(base)
    _require_donor_work_experience(base)
    transfer_plan = declared_acs_transfer_target_families()
    # Without an allowance the gate is called exactly as before.
    allowance_options: dict[str, object] = {}
    if default_donor_allowances:
        allowance_options["allowed_default_columns"] = default_donor_allowances
    # microcosm#2022: the shared plan's tax families fit on every donor row,
    # the rest on --donor-channel; each call is graded on the rows it fits.
    allowed_default_columns = _require_dense_donor_coverage_by_call(
        base,
        donor_channel=args.donor_channel,
        target_families=transfer_plan,
        **allowance_options,
    )
    # microcosm#454: qualify the ESI employer premium's donor before the SIPP
    # donor load and the ACS fetch, so a donor that cannot carry the premium
    # onto the ACS spine fails in minutes, not after the transfer.
    esi_premium_waiver = _qualify_esi_premium_donor(
        base, allow_gaps=args.allow_esi_premium_gaps
    )
    transfer_esi_premiums = esi_premium_waiver is None
    # microcosm#1022: resolve and verify the pinned SIPP donor before the ACS
    # fetch and transfer, so an unavailable donor fails in minutes, not hours.
    ssi_disability_donor, ssi_disability_identity = _load_ssi_disability_donor(
        args.sipp_donor, period=args.period
    )
    # microcosm#1720: the voluntary-filing model reads the same verified SIPP
    # file, so nothing is downloaded twice.
    voluntary_filing_donor, voluntary_filing_identity = _load_voluntary_filing_donor(
        ssi_disability_identity
    )
    # microcosm#1720: the tip, overtime and car-loan donors, verified before
    # the ACS fetch for the same reason.
    obbba_input_donors = _load_obbba_input_donors(args)
    base_rows = _row_counts(base)
    base_mass = float(base.weights_for("household").total)
    puma_ladder_sha256 = _sha256(args.puma_ladder)
    puma_ladder = load_us_puma_ladder(args.puma_ladder)
    ladder_agreement: dict[str, object] | None = None
    if block_location:
        assert block_ladder is not None
        ladder_agreement = _block_puma_ladder_agreement(block_ladder, puma_ladder)

    telemetry.transition_stage("fetch_acs_sources")
    source = acs_sources.fetch_acs_pums_sources(
        args.inputs_dir,
        manifest=manifest,
    )
    if args.max_households is not None:
        source = replace(source, max_households=args.max_households)
    drop_group_quarters_children = _drop_acs_group_quarters_children()

    # The legacy call is unchanged; block_v1 adds its options only when set.
    location_options: dict[str, object] = {}
    if block_location:
        location_options = {
            "location_rule": args.location_rule,
            "block_ladder": block_ladder,
            "location_seed": args.location_seed,
            "location_clones": args.location_clones,
            "donor_location_rule": base_location["location_rule"]
            if base_location is not None
            else None,
        }
    telemetry.transition_stage("build_multispine")
    student_rule = getattr(args, "acs_student_rule", False)
    own_children = getattr(args, "acs_own_children", False)
    result = build_optional_acs_multispine(
        base,
        source,
        chunksize=args.chunksize,
        acs_share=args.acs_share,
        **({"family_links": True} if getattr(args, "acs_family_links", False) else {}),
        target_families=transfer_plan,
        hours_donor_factory=lambda donor: prepare_acs_local_hours_donor(
            donor, seed=args.seed, period=args.period
        ),
        hours_under15_policy=args.hours_under15_policy,
        esi_premium_donor_factory=(
            prepare_acs_local_esi_premium_donor if transfer_esi_premiums else None
        ),
        work_disability_inputs=True,
        # microcosm#1720: ACS MAR, MIL and OCCP under the donor's rules.
        status_inputs=True,
        income_transfer=True,
        # microcosm#1023: adult roommates and other nonrelatives get SPM
        # units of their own on the loader frame.
        split_adult_nonrelative_spm_units=True,
        # microcosm#1720: the donor's self-employed premium attribution, and
        # weeks unemployed and three deferrals from the ASEC observations.
        se_health_premiums=True,
        weeks_deferrals=True,
        # microcosm#975: no housing take-up in group quarters.
        group_quarters_housing=True,
        # microcosm#1720: has_esi and the direct-purchase flags from HINS1/2.
        coverage_anchors=True,
        **({"student_rule": True} if student_rule else {}),
        **({"own_children_from_relationship": True} if own_children else {}),
        native_receipt_anchors=True,
        # microcosm#1154: the ACS rows' WIC decisions, drawn before pooling.
        wic_take_up=True,
        # microcosm#1387: ACS SEMP already includes own-partnership income.
        semp_covers_partnership_income=True,
        # microcosm#2022 (tax-only): the shared plan's tax families fit on
        # every donor row and read RETP and INTP on that donor's scale; every
        # other family fits as before, on --donor-channel.
        tax_scale_predictors=True,
        # microcosm#1712: bank, bond and stock assets drawn again in a call of
        # their own that reads household SNAP receipt (donor receives_snap,
        # ACS FS), on --donor-channel; every other draw is unchanged.
        snap_asset_predictors=True,
        dependent_income=True,
        own_investment=args.own_investment,
        # Farm rent as common on ACS returns as on the donor's, by sign.
        farm_rent_holders=True,
        # microcosm#1720: the donor's tip, overtime and car-loan models on
        # the ACS rows, after every other ACS-only step and before pooling.
        **obbba_input_donors,
        donor_channel=args.donor_channel,
        seed=args.seed,
        n_estimators=args.n_estimators,
        max_targets_per_fit=args.max_targets_per_fit,
        puma_ladder=puma_ladder,
        geography_seed=args.geography_seed,
        drop_group_quarters_children=drop_group_quarters_children,
        **location_options,
    )
    del obbba_input_donors
    _require_puma_ladder_assignment(result)
    location_gate = None
    if block_location:
        assert block_ladder is not None
        location_gate = _require_block_location(result, block_ladder)
    _require_benefit_participation_transfer(result)
    # microcosm#1022: the ACS rows' receives_snap is native household FS,
    # written after the transfer and before pooling; gate the pooled frame.
    receipt_anchors = _require_local_receipt_anchors(result)
    self_employment_gate = _require_acs_self_employment_identity(result.frame)
    _require_pooled_spm_independence_role(result)
    # microcosm#1023: the ACS rows' adult roommates and other nonrelatives got
    # SPM units of their own on the loader frame; gate the pooled partition.
    spm_units = _require_local_spm_units(result)
    transfer_coverage = _require_default_transfer_coverage(
        result,
        base,
        target_families=_local_coverage_plan(esi_premiums=transfer_esi_premiums),
    )
    weights_audit = _audit_fits(result)

    # The pooled frame owns its assembled blocks. Release the dense donor
    # before HDF serialization so export cannot retain both full spines plus
    # writer scratch at once.
    del base
    gc.collect()
    telemetry.transition_stage("local_inputs")
    # microcosm#1020: label the ACS rows' immigration status and fill every
    # person's years_since_us_entry BEFORE the input-null audit. Left missing,
    # they enter the reviewed-null register, whose fill is the engine default:
    # every ACS person a citizen with a valid SSN, every clock 5 years.
    result, immigration = _with_local_immigration(
        result, seed=args.seed, period=args.period
    )
    gc.collect()
    # microcosm#1021: the ACS rows' is_disabled/is_blind/weeks_worked were
    # mapped natively before the transfer; gate them on the pooled frame.
    work_disability = _require_local_work_disability(result)
    gc.collect()
    # microcosm#1022: the ACS rows' SNAP-relevant income leaves came from the
    # separate ASEC-channel pass; gate them before the input-null audit.
    income = _require_local_income_transfer(result)
    # microcosm#2022: the shared transfer's aligned predictors kept every
    # reporter and sign and left no temporary column on the frame.
    tax_scale = _require_local_tax_scale_predictors(result, plan=transfer_plan)
    # microcosm#1712: the three liquid assets were drawn again with household
    # SNAP receipt, on the shared call's rows, and no temporary column is left.
    snap_assets = _require_local_snap_asset_predictors(result, plan=transfer_plan)
    gc.collect()
    # microcosm#1022: run the donor's SIPP SSI disability-criteria model on
    # the ACS rows (it reads the income pass's disability_benefits) and gate
    # it before the input-null audit; left missing, the reviewed-null fill
    # would fail every ACS person under 65 who is not blind.
    result, ssi_disability = _with_local_ssi_disability(
        result,
        sipp_donor=ssi_disability_donor,
        donor_identity=ssi_disability_identity,
        seed=args.seed,
    )
    del ssi_disability_donor
    gc.collect()
    # microcosm#1720: the donor's SIPP voluntary-filing model on the ACS tax
    # units, before the input-null audit; recorded, never graded.
    result, voluntary_filing = _with_local_voluntary_filing(
        result,
        sipp_donor=voluntary_filing_donor,
        donor_identity=voluntary_filing_identity,
        seed=args.seed,
    )
    del voluntary_filing_donor
    gc.collect()
    telemetry.transition_stage("audit_inputs")
    dependent_income = _require_local_dependent_income(result)
    if args.own_investment:
        require_own_investment(
            result.frame.table("person"), _acs_person_rows(result.frame)
        )
    farm_rent_holders = _require_local_farm_rent_holders(result)
    input_null_audit = _engine_input_null_audit(result.frame)
    gc.collect()
    hours_gate = acs_local_hours_signal_gate(
        result.frame, source_null_audit=input_null_audit
    )
    if not hours_gate.passed:
        raise SystemExit(
            "Local staging hours gate failed: " + "; ".join(hours_gate.failures)
        )
    # microcosm#454: grade the employer premium on the frame the staging H5
    # is written from, after the last stage that replaces the frame.
    local_esi_premiums = _local_esi_premium_evidence(
        result,
        period=args.period,
        waiver=esi_premium_waiver,
        allow_gaps=args.allow_esi_premium_gaps,
    )

    telemetry.transition_stage("export")
    args.out_h5.parent.mkdir(parents=True, exist_ok=True)
    staging_export_peak_bytes = _preflight_staging_export(result.frame)
    if block_location:
        assert block_ladder is not None
        _write_dataset(
            result.frame,
            args.out_h5,
            period=args.period,
            root_attributes=location_root_attributes(
                location_rule=args.location_rule,
                location_seed=args.location_seed,
                location_clones=args.location_clones,
                block_ladder_sha256=str(block_ladder.sha256),
                block_ladder_vintages=block_ladder.layer_vintages,
                puma_ladder_sha256=puma_ladder_sha256,
                puma_ladder_vintages=puma_ladder.layer_vintages,
            ),
        )
    else:
        _write_dataset(result.frame, args.out_h5, period=args.period)
    # microcosm#2022: the start receipts by spine and state, on the frame the
    # staging H5 was written from. Recorded, never graded; an error is
    # recorded in their place and the build goes on.
    start_receipts = _local_start_receipts(result.frame)
    gc.collect()

    summary = _build_summary(
        args=args,
        summary_path=summary_path,
        manifest=manifest,
        source=source,
        base_rows=base_rows,
        base_mass=base_mass,
        base_sha256=base_sha256,
        donor_release=donor_release,
        # The legacy rule keeps a donor's assigned tract, district and county,
        # a block_v1 base's among them, so the summary records which rule
        # located the donors under either rule.
        base_location=(
            base_location
            if base_location is not None
            else _base_location_rule(args.base_h5)
        ),
        manifest_sha256=manifest_sha256,
        result=result,
        weights_audit=weights_audit,
        transfer_coverage=transfer_coverage,
        input_null_audit=input_null_audit,
        staging_export_peak_bytes=staging_export_peak_bytes,
        puma_ladder=puma_ladder,
        puma_ladder_sha256=puma_ladder_sha256,
    )
    if summary["engine_versions"] != started_on:
        raise SystemExit(
            f"{summary_path}: expected {started_on}, found {summary['engine_versions']}. "
            "Restore the starting environment and re-run staging."
        )
    if block_location:
        assert block_ladder is not None and location_gate is not None
        summary["household_location"] = _household_location_summary(
            args,
            result,
            block_ladder=block_ladder,
            puma_ladder_sha256=puma_ladder_sha256,
            base_location=base_location,
            ladder_agreement=ladder_agreement,
            gate=location_gate,
        )
    if default_donor_allowances:
        summary["orchestration"]["allow_default_donor_columns"] = dict(
            default_donor_allowances
        )
        summary["allowed_default_donor_columns"] = allowed_default_columns
        summary["reviewed_limitations"].append(
            _default_donor_column_limitation(allowed_default_columns)
        )
    summary["local_hours_source"] = result.provenance.get("local_hours_source")
    summary["acs_self_employment_identity_gate"] = {
        "name": self_employment_gate.name,
        "passed": self_employment_gate.passed,
        "failures": list(self_employment_gate.failures),
        "details": dict(self_employment_gate.details),
    }
    summary["local_hours_gate"] = {
        "name": hours_gate.name,
        "passed": hours_gate.passed,
        "failures": list(hours_gate.failures),
        "details": dict(hours_gate.details),
    }
    summary.update(receipt_anchors)
    # microcosm#1720: the ACS rows' marital, military and occupation status,
    # mapped before the transfer, their self-employed premium inputs,
    # attributed after it, and their weeks unemployed and deferrals, drawn
    # after it; recorded, never graded.
    summary["acs_local_status_inputs"] = result.provenance.get(
        "acs_local_status_inputs"
    )
    summary["acs_local_se_health_premiums"] = result.provenance.get(
        "acs_local_se_health_premiums"
    )
    summary["acs_local_weeks_deferrals"] = result.provenance.get(
        "acs_local_weeks_deferrals"
    )
    summary["acs_local_group_quarters_housing"] = result.provenance.get(
        "acs_local_group_quarters_housing"
    )
    summary["acs_family_rules"] = {
        "student_rule": student_rule,
        "own_children_from_relationship": own_children,
        "units": result.provenance.get("loader", {}).get("student_rule"),
        "flag": result.provenance.get("student_flag"),
        "children": result.provenance.get("own_children"),
    }
    summary["acs_local_coverage_anchors"] = result.provenance.get(
        "acs_local_coverage_anchors"
    )
    # microcosm#1720: the ACS rows' tip income, FLSA overtime premium and
    # car-loan interest from the donor's own models; recorded, never graded.
    for key in _OBBBA_INPUT_RECEIPTS:
        summary[key] = result.provenance.get(key)
    summary.update(spm_units)
    summary.update(immigration)
    summary.update(work_disability)
    summary.update(income)
    summary.update(tax_scale)
    summary.update(snap_assets)
    summary.update(dependent_income)
    if args.own_investment:
        summary["own_investment"] = result.provenance["own_investment"]
        summary["own_investment_gate"] = True
    summary.update(farm_rent_holders)
    summary.update(ssi_disability)
    summary.update(voluntary_filing)
    summary["local_esi_premiums"] = local_esi_premiums
    summary[ACS_LOCAL_START_RECEIPTS_KEY] = start_receipts
    # Each step's memory footprint and CPU time, run metadata like the
    # manifests' block of the same name: the steps that ended before this
    # one. ``export`` is still open, so its figures are in telemetry only.
    summary["stage_resource_use"] = stage_resource_use_block(
        telemetry.completed_stage_resource_use()
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    summary_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


def _qualify_esi_premium_donor(base: Frame, *, allow_gaps: bool) -> str | None:
    """Qualify the donor of the employer premium before ACS acquisition.

    Returns ``None`` for a qualified donor, or the refusal a diagnostic build
    waived (``--allow-esi-premium-gaps``). The transfer qualifies the donor
    again when it selects its rows, so no selection is held through the ACS
    load.
    """

    try:
        prepare_acs_local_esi_premium_donor(base)
    except ValueError as exc:
        if not allow_gaps:
            raise SystemExit(
                "Dense ASEC-by-PUF donor failed the ESI employer premium "
                f"qualification: {exc} Pass --allow-esi-premium-gaps only for "
                "a diagnostic build."
            ) from exc
        return str(exc)
    return None


def _local_coverage_plan(*, esi_premiums: bool) -> TargetFamilies:
    """Every input the lane's transfers owe the ACS spine."""

    plan = {
        entity: dict(families)
        for entity, families in acs_local_transfer_target_families().items()
    }
    if esi_premiums:
        local = acs_local_esi_premium_transfer_target_families()
        for entity, families in local.items():
            plan.setdefault(entity, {}).update(families)
    return plan


def _local_esi_premium_evidence(
    result: AcsMultispineResult,
    *,
    period: int,
    waiver: str | None,
    allow_gaps: bool,
) -> dict[str, object]:
    """Grade the employer premium on the pooled staging frame (microcosm#454).

    Both gates run on the frame the staging H5 is written from: the donor
    rows get the MEPS-IC recomputation and the ACS rows are compared with
    them. A red gate fails the build unless a diagnostic build waived it; the
    verdicts are recorded either way.
    """

    signal, anchor = acs_local_esi_premium_gates(result.frame, time_period=period)
    evidence: dict[str, object] = {
        "enforced": not allow_gaps,
        "transferred": waiver is None,
        "donor_qualification_waived": waiver,
        "provenance": result.provenance.get("local_esi_premiums"),
        "signal_gate": acs_local_esi_premium_gate_payload(signal),
        "anchor_gate": acs_local_esi_premium_gate_payload(anchor),
    }
    failures = [
        f"{gate.name}: {failure}"
        for gate in (signal, anchor)
        for failure in gate.failures
    ]
    if failures and not allow_gaps:
        raise SystemExit(
            "Local staging ESI employer premium gates failed: " + "; ".join(failures)
        )
    return evidence


def _audit_fits(result: AcsMultispineResult) -> dict[str, object]:
    records = result.fit_records
    if not records:
        raise SystemExit(
            "ACS input transfer produced no fit records. The dense donor must "
            "carry transferable tax-detail and benefit-participation inputs."
        )
    non_typed = [
        type(record).__name__
        for record in records
        if not isinstance(record, FitWeightRecord)
    ]
    if non_typed:
        raise TypeError(
            "ACS input transfer returned non-FitWeightRecord audit evidence: "
            f"{non_typed}."
        )
    gate = weights_audit_gate(records)
    if not gate.passed:
        raise SystemExit("Weights audit failed:\n  " + "\n  ".join(gate.failures))
    return {
        "passed": gate.passed,
        "failures": list(gate.failures),
        "details": dict(gate.details),
    }


def _require_benefit_participation_inputs(base: Frame) -> None:
    participation = sorted(
        column
        for entity in base.entities
        for column in base.table(entity).columns
        if column.startswith("takes_up_")
    )
    if not participation:
        raise SystemExit(
            "Dense ASEC-by-PUF donor has no takes_up_* benefit-participation "
            "inputs. This tool must run after the benefit input-family stages."
        )


def _require_immigration_donor(base: Frame, *, period: int) -> None:
    """Refuse, before any fetch or fit, a donor the immigration stage can't use."""

    try:
        require_acs_local_immigration_donor(base, time_period=period)
    except ValueError as exc:
        raise SystemExit(
            f"Dense ASEC-by-PUF donor cannot seed the ACS local immigration "
            f"stage ({ACS_LOCAL_IMMIGRATION_ISSUE}): {exc}"
        ) from exc


def _with_local_immigration(
    result: AcsMultispineResult,
    *,
    seed: int,
    period: int,
) -> tuple[AcsMultispineResult, dict[str, object]]:
    """Run and gate the ACS local immigration stage; return the summary entries.

    The stage fills only missing ACS-row labels and every missing
    ``years_since_us_entry``; its gate must pass before the staging H5 is
    written, and the release tool refuses a staging summary without both
    entries (``acs_local_immigration`` and ``acs_local_immigration_gate``).
    """

    try:
        frame, receipt = with_acs_local_immigration_inputs(
            result.frame, seed=seed, time_period=period
        )
    except ValueError as exc:
        raise SystemExit(
            f"ACS local immigration stage failed ({ACS_LOCAL_IMMIGRATION_ISSUE}): {exc}"
        ) from exc
    if "family_links" in result.provenance.get("loader", {}):
        receipt["indicator_mapping"]["A_MARITL, A_SPOUSE"] = (
            "MAR with RELSHIPP and SFN/SFR spouse pairing"
        )
    gate = acs_local_immigration_signal_gate(frame, time_period=period)
    if not gate.passed:
        raise SystemExit(
            "Local staging immigration gate failed: " + "; ".join(gate.failures)
        )
    return replace(result, frame=frame), {
        "acs_local_immigration": receipt,
        "acs_local_immigration_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_local_work_disability(result: AcsMultispineResult) -> dict[str, object]:
    """Gate the ACS local work/disability inputs; return the summary entries.

    ``build_optional_acs_multispine(work_disability_inputs=True)`` maps them
    natively before the transfer and records the receipt in its provenance.
    The gate must pass before the staging H5 is written, and the release tool
    refuses a staging summary without both entries
    (``acs_local_work_disability`` and ``acs_local_work_disability_gate``).
    """

    receipt = result.provenance.get("acs_local_work_disability")
    if not isinstance(receipt, dict):
        raise SystemExit(
            "ACS multispine recorded no native work/disability receipt "
            f"({ACS_LOCAL_WORK_DISABILITY_ISSUE}); the ACS rows' is_disabled "
            "and is_blind would be ASEC-imputed and weeks_worked absent."
        )
    gate = acs_local_work_disability_signal_gate(result.frame, receipt=receipt)
    if not gate.passed:
        raise SystemExit(
            "Local staging work/disability gate failed: " + "; ".join(gate.failures)
        )
    return {
        "acs_local_work_disability": receipt,
        "acs_local_work_disability_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_local_receipt_anchors(result: AcsMultispineResult) -> dict[str, object]:
    """Gate the ACS rows' native SNAP receipt anchor; return the summary entries.

    ``build_optional_acs_multispine(native_receipt_anchors=True)`` replaces the
    transferred ``receives_snap`` with household ``FS`` on every ACS SPM unit
    and records the receipt in its provenance. The gate must pass before the
    staging H5 is written, and the release tool refuses a staging summary
    without both entries (``acs_local_receipt_anchors`` and
    ``acs_local_receipt_anchors_gate``).
    """

    receipt = result.provenance.get("acs_local_receipt_anchors")
    if not isinstance(receipt, dict):
        raise SystemExit(
            "ACS multispine recorded no receipt-anchor receipt "
            f"({ACS_LOCAL_RECEIPT_ANCHOR_ISSUE}); the ACS rows' receives_snap "
            "would be the QRF transfer, not the measured household FS."
        )
    gate = acs_local_receipt_anchor_signal_gate(result.frame, receipt=receipt)
    if not gate.passed:
        raise SystemExit(
            "Local staging receipt-anchor gate failed: " + "; ".join(gate.failures)
        )
    return {
        "acs_local_receipt_anchors": receipt,
        "acs_local_receipt_anchors_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_local_spm_units(result: AcsMultispineResult) -> dict[str, object]:
    """Gate the ACS adult-nonrelative SPM units; return the summary entries.

    ``build_optional_acs_multispine(split_adult_nonrelative_spm_units=True)``
    splits the loader frame's household SPM units and records the receipt in
    its provenance. The gate must pass before the staging H5 is written, and
    the release tool refuses a staging summary without both entries
    (``acs_local_spm_units`` and ``acs_local_spm_units_gate``).
    """

    receipt = result.provenance.get("acs_local_spm_units")
    if not isinstance(receipt, dict):
        raise SystemExit(
            "ACS multispine recorded no SPM-unit receipt "
            f"({ACS_LOCAL_SPM_UNIT_ISSUE}); the ACS rows' adult roommates and "
            "other nonrelatives would share the reference person's SPM unit."
        )
    gate = acs_local_spm_unit_signal_gate(result.frame, receipt=receipt)
    if not gate.passed:
        raise SystemExit(
            "Local staging SPM-unit gate failed: " + "; ".join(gate.failures)
        )
    return {
        "acs_local_spm_units": receipt,
        "acs_local_spm_units_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_income_donor(base: Frame) -> None:
    """Refuse, before any fetch or fit, a donor the income pass can't use."""

    try:
        require_acs_local_income_donor(base)
    except ValueError as exc:
        raise SystemExit(
            "Dense ASEC-by-PUF donor cannot seed the ACS local income transfer "
            f"({ACS_LOCAL_INCOME_TRANSFER_ISSUE}): {exc}"
        ) from exc


def _local_start_receipts(frame: Frame) -> dict[str, Any]:
    """The start receipts by spine and state (microcosm#2022).

    Recorded, never graded, and never required by the release. A receipt
    must not cost a staging build: an error is recorded in the block's
    place and the build goes on.
    """

    try:
        return acs_local_start_receipts(
            person=frame.table("person"),
            tax_unit=frame.table("tax_unit"),
            household=frame.table("household"),
            household_weights=frame.weights_for("household").values,
        )
    except Exception as error:  # noqa: BLE001 - recorded, never raised
        return {
            "issue": ACS_LOCAL_START_RECEIPTS_ISSUE,
            "status": "error",
            "graded": False,
            "required_by_release": False,
            "error": f"{type(error).__name__}: {error}",
        }


def _require_local_income_transfer(result: AcsMultispineResult) -> dict[str, object]:
    """Gate the ACS local income transfer; return the summary entries.

    ``build_optional_acs_multispine(income_transfer=True)`` runs the separate
    ASEC-channel pass and records its receipt in its provenance. The gate must
    pass before the staging H5 is written, and the release tool refuses a
    staging summary without both entries (``acs_local_income_transfer`` and
    ``acs_local_income_transfer_gate``).
    """

    receipt = result.provenance.get("acs_local_income_transfer")
    if not isinstance(receipt, dict):
        raise SystemExit(
            "ACS multispine recorded no local income transfer receipt "
            f"({ACS_LOCAL_INCOME_TRANSFER_ISSUE}); the ACS rows' child support, "
            "workers' compensation, disability benefits and retirement "
            "distributions would be default-filled zeros."
        )
    gate = acs_local_income_transfer_signal_gate(result.frame, receipt=receipt)
    if not gate.passed:
        raise SystemExit(
            "Local staging income transfer gate failed: " + "; ".join(gate.failures)
        )
    return {
        "acs_local_income_transfer": receipt,
        "acs_local_income_transfer_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_local_dependent_income(result: AcsMultispineResult) -> dict[str, object]:
    """Check dependents on the finished staging frame before writing it."""
    receipt = result.provenance.get(ACS_LOCAL_DEPENDENT_INCOME_KEY)
    if not isinstance(receipt, dict):
        raise SystemExit("ACS multispine recorded no dependent income receipt.")
    gate = acs_local_dependent_income_signal_gate(
        result.frame, acs_rows=_acs_person_rows(result.frame), receipt=receipt
    )
    if not gate.passed:
        raise SystemExit(
            "Local staging dependent income gate failed: " + "; ".join(gate.failures)
        )
    return {
        ACS_LOCAL_DEPENDENT_INCOME_KEY: receipt,
        f"{ACS_LOCAL_DEPENDENT_INCOME_KEY}_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_local_farm_rent_holders(result: AcsMultispineResult) -> dict[str, object]:
    """Count farm rent holders on the finished staging frame before writing it."""
    receipt = result.provenance.get(ACS_LOCAL_FARM_RENT_HOLDERS_KEY)
    if not isinstance(receipt, dict):
        raise SystemExit("ACS multispine recorded no farm rent holder receipt.")
    gate = acs_local_farm_rent_holders_signal_gate(
        result.frame, acs_rows=_acs_person_rows(result.frame), receipt=receipt
    )
    if not gate.passed:
        raise SystemExit(
            "Local staging farm rent holder gate failed: " + "; ".join(gate.failures)
        )
    return {
        ACS_LOCAL_FARM_RENT_HOLDERS_KEY: receipt,
        f"{ACS_LOCAL_FARM_RENT_HOLDERS_KEY}_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_local_tax_scale_predictors(
    result: AcsMultispineResult, *, plan: TargetFamilies
) -> dict[str, object]:
    """Gate the shared transfer's tax-scale predictors; return the summary entries.

    ``build_optional_acs_multispine(tax_scale_predictors=True)`` records the
    alignment's receipt in its provenance. The gate refuses a structural
    break (a reporter lost, a sign changed, a blank filled, a value not from
    the donor, a temporary column left on the frame) and other extension
    definitions than the reviewed ones; shares and distances are recorded,
    never graded. R2 requires neither entry.
    """

    receipt = result.provenance.get(ACS_LOCAL_TAX_SCALE_PREDICTORS_KEY)
    if not isinstance(receipt, dict):
        raise SystemExit(
            "ACS multispine recorded no tax-scale predictor receipt "
            f"({ACS_LOCAL_TAX_SCALE_PREDICTORS_ISSUE}); the shared transfer read "
            "the ACS answers on the survey's scale."
        )
    gate = acs_local_tax_scale_predictor_signal_gate(
        result.frame, receipt=receipt, target_families=plan
    )
    if not gate.passed:
        raise SystemExit(
            "Local staging tax-scale predictor gate failed: " + "; ".join(gate.failures)
        )
    return {
        ACS_LOCAL_TAX_SCALE_PREDICTORS_KEY: receipt,
        f"{ACS_LOCAL_TAX_SCALE_PREDICTORS_KEY}_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_snap_asset_donor(base: Frame) -> None:
    """Refuse, before any fetch or fit, a donor without readable SNAP receipt."""

    try:
        require_acs_snap_asset_donor(base)
    except ValueError as exc:
        raise SystemExit(
            "Dense ASEC-by-PUF donor cannot give the ACS local asset call its "
            f"SNAP receipt predictor ({ACS_LOCAL_SNAP_ASSET_PREDICTORS_ISSUE}): {exc}"
        ) from exc


def _require_local_snap_asset_predictors(
    result: AcsMultispineResult, *, plan: TargetFamilies
) -> dict[str, object]:
    """Gate the asset call's SNAP receipt predictor; return the summary entries.

    ``build_optional_acs_multispine(snap_asset_predictors=True)`` records the
    asset call's receipt in its provenance. The gate refuses a structural
    break (an asset not drawn again on every ACS person, other donor rows
    than the shared call's, a predictor constant on either side, other
    extensions than the reviewed ones, a temporary column left on the
    frame); the liquid-asset shares are recorded, never graded. R2 requires
    neither entry.
    """

    receipt = result.provenance.get(ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY)
    if not isinstance(receipt, dict):
        raise SystemExit(
            "ACS multispine recorded no SNAP asset predictor receipt "
            f"({ACS_LOCAL_SNAP_ASSET_PREDICTORS_ISSUE}); the ACS rows' liquid "
            "assets were drawn without household SNAP receipt."
        )
    gate = acs_local_snap_asset_predictor_signal_gate(
        result.frame, receipt=receipt, target_families=plan
    )
    if not gate.passed:
        raise SystemExit(
            "Local staging SNAP asset predictor gate failed: "
            + "; ".join(gate.failures)
        )
    return {
        ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY: receipt,
        f"{ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY}_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_ssi_disability_donor(base: Frame) -> None:
    """Refuse, before any fetch or fit, a donor without the SSI criteria."""

    try:
        require_acs_local_ssi_disability_donor(base)
    except ValueError as exc:
        raise SystemExit(
            "Dense ASEC-by-PUF donor cannot anchor the ACS local SSI "
            f"disability-criteria stage ({ACS_LOCAL_SSI_DISABILITY_ISSUE}): {exc}"
        ) from exc


def _load_ssi_disability_donor(
    path: Path | None, *, period: int
) -> tuple[pd.DataFrame, dict[str, object]]:
    """The verified SIPP training frame and the identity its receipt pins.

    ``path`` is ``--sipp-donor``; without it the pinned file is resolved
    through the canonical cache the fiscal lane's SIPP stages share,
    downloading it on first use. Either way the byte length and sha-256 are
    verified before the training frame is built.
    """

    try:
        resolved = path if path is not None else fetch_sipp_2023_ssi_disability_donor()
        return load_acs_local_ssi_disability_donor(resolved, time_period=period)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            "The pinned full SIPP 2023 donor for the ACS local SSI disability "
            f"criteria ({ACS_LOCAL_SSI_DISABILITY_ISSUE}) is unavailable: {exc} "
            "Pass --sipp-donor with a local pu2023.csv (sha256 "
            f"{SIPP_2023_SSI_DISABILITY_DONOR_SHA256}) or allow the pinned "
            "download."
        ) from exc


def _with_local_ssi_disability(
    result: AcsMultispineResult,
    *,
    sipp_donor: pd.DataFrame,
    donor_identity: dict[str, object],
    seed: int,
) -> tuple[AcsMultispineResult, dict[str, object]]:
    """Run and gate the ACS local SSI disability stage; return the summary entries.

    The stage fills only missing ACS-row ``meets_ssi_disability_criteria``;
    its gate must pass before the staging H5 is written, and the release tool
    refuses a staging summary without both entries
    (``acs_local_ssi_disability`` and ``acs_local_ssi_disability_gate``).
    """

    try:
        frame, receipt = with_acs_local_ssi_disability_criteria(
            result.frame,
            sipp_donor=sipp_donor,
            donor_identity=donor_identity,
            seed=seed,
        )
    except ValueError as exc:
        raise SystemExit(
            "ACS local SSI disability-criteria stage failed "
            f"({ACS_LOCAL_SSI_DISABILITY_ISSUE}): {exc}"
        ) from exc
    gate = acs_local_ssi_disability_signal_gate(frame, receipt=receipt)
    if not gate.passed:
        raise SystemExit(
            "Local staging SSI disability-criteria gate failed: "
            + "; ".join(gate.failures)
        )
    return replace(result, frame=frame), {
        "acs_local_ssi_disability": receipt,
        "acs_local_ssi_disability_gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _load_voluntary_filing_donor(
    ssi_identity: Mapping[str, object],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """The SIPP filing donor, from the file the SSI loader resolved.

    The SSI disability loader has resolved (and, on first use, downloaded)
    the pinned full SIPP 2023 file; this reads the same path, checking its
    length and sha-256 again (microcosm#1720).
    """

    try:
        return load_acs_local_voluntary_filing_donor(Path(str(ssi_identity["path"])))
    except (KeyError, OSError, ValueError) as exc:
        raise SystemExit(
            "The pinned full SIPP 2023 donor for the ACS local voluntary-filing "
            f"model ({ACS_LOCAL_VOLUNTARY_FILING_ISSUE}) is unavailable: {exc}"
        ) from exc


#: The staging summary entries of the three OBBBA input stages
#: (microcosm#1720), copied from the multispine provenance.
_OBBBA_INPUT_RECEIPTS: tuple[str, ...] = (
    "acs_local_tips",
    "acs_local_overtime",
    "acs_local_auto_loans",
)


def _load_obbba_input_donors(args: argparse.Namespace) -> dict[str, AcsLocalDonor]:
    """The tip, overtime and car-loan donors, as multispine keyword arguments.

    Each is the donor release's own file read through its own loader and
    checked against its pins (microcosm#1720): the SIPP 2023 tip extract, the
    2024 CPS ORG wage donor and the SCF 2022 summary and full extracts. A path
    given on the command line is read as given; otherwise the canonical cache
    is read, fetching the file there on first use.
    """

    loaders = (
        (
            "tips_donor",
            "SIPP 2023 tip extract (--sipp-tip-donor)",
            lambda: load_acs_local_tips_donor(args.sipp_tip_donor),
        ),
        (
            "overtime_donor",
            "2024 CPS ORG wage donor (--org-wages-donor)",
            lambda: load_acs_local_overtime_donor(args.org_wages_donor),
        ),
        (
            "auto_loans_donor",
            "SCF 2022 extracts (--scf-summary-extract, --scf-full-extract)",
            lambda: load_acs_local_auto_loans_donor(
                args.scf_summary_extract, args.scf_full_extract
            ),
        ),
    )
    donors: dict[str, AcsLocalDonor] = {}
    for keyword, label, load in loaders:
        try:
            donors[keyword] = load()
        except (OSError, ValueError) as exc:
            raise SystemExit(
                f"The pinned {label} for the ACS local OBBBA inputs "
                f"({ACS_LOCAL_OBBBA_INPUTS_ISSUE}) is unavailable: {exc}"
            ) from exc
    return donors


def _with_local_voluntary_filing(
    result: AcsMultispineResult,
    *,
    sipp_donor: pd.DataFrame,
    donor_identity: dict[str, object],
    seed: int,
) -> tuple[AcsMultispineResult, dict[str, object]]:
    """Run the ACS local voluntary-filing stage; return the summary entry.

    It fills only missing ACS-unit ``would_file_taxes_voluntarily`` and
    records a receipt (``acs_local_voluntary_filing``); nothing is graded.
    """

    try:
        frame, receipt = with_acs_local_voluntary_filing(
            result.frame,
            sipp_donor=sipp_donor,
            donor_identity=donor_identity,
            seed=seed,
        )
    except ValueError as exc:
        raise SystemExit(
            "ACS local voluntary-filing stage failed "
            f"({ACS_LOCAL_VOLUNTARY_FILING_ISSUE}): {exc}"
        ) from exc
    return replace(result, frame=frame), {"acs_local_voluntary_filing": receipt}


def _require_donor_spm_independence_role(base: Frame) -> None:
    """Fail before any fit unless the donor delivers the source SPM role.

    The engine declares ``is_spm_independent_minor_role`` a dataset source
    input that may not be defaulted, and the ACS spine derives it only to
    match a donor that carries it; a role-free donor would leave the staging
    column absent or half-filled.
    """

    person = base.table("person")
    if NATIVE_SPM_ROLE not in person:
        raise SystemExit(
            f"Dense ASEC-by-PUF donor carries no {NATIVE_SPM_ROLE}. The engine "
            "declares it a dataset source input that may not be defaulted; build "
            "the donor through the spm_independence_role stage (or the Build P "
            "SPM role enrichment) first."
        )
    failure = _spm_role_column_failure(person[NATIVE_SPM_ROLE])
    if failure is not None:
        raise SystemExit(f"Dense ASEC-by-PUF donor {NATIVE_SPM_ROLE} {failure}")


def _require_donor_work_experience(base: Frame) -> None:
    """Keep historical donors from leaving ASEC job inputs null after pooling.

    The local lane appends the donor's original rows to native ACS rows; it
    never runs the fiscal ORG carry on those donor rows. The donor must
    already carry the canonical occupation, industry and working inputs.
    """

    try:
        require_us_occupation_and_work_experience_inputs(
            base.table("person"), label="Dense ASEC-by-PUF donor"
        )
    except ValueError as error:
        raise SystemExit(
            f"{error} Build a fresh donor through the exact ASEC "
            "WEIND/WEMIND restoration and fiscal org_wages carry first; "
            "the ACS local lane preserves donor rows and cannot default these inputs."
        ) from error


def _drop_acs_group_quarters_children(engine_variables=None) -> bool:
    """Whether to drop the ACS group-quarters children (microcosm#1263, d1484).

    A group-quarters child under 15 can have no classified SPM adult. An
    engine that does not scope SPM by measurement universe measures every
    unit, so it refuses every SPM measurement on a population that keeps one;
    the release's SPM measurement gate refuses to package such a population.
    Drop them exactly while the installed engine (the release's built-with
    engine) does not scope: once it does, they stay, declared outside the
    universe, as the source rules.
    """

    if engine_variables is None:
        from microcosm.data import stored_inputs

        engine_variables = stored_inputs.installed_us_engine().variables
    return not engine_scopes_spm_universe(engine_variables)


def _require_pooled_spm_independence_role(
    result: AcsMultispineResult,
) -> dict[str, object]:
    """Prove the staged role is complete, Boolean, and derived for the ACS rows."""

    receipt = result.provenance.get("spm_independence_role")
    if not isinstance(receipt, dict):
        raise SystemExit(
            "ACS multispine derived no SPM independence role for the ACS spine; "
            f"refusing to stage {NATIVE_SPM_ROLE} as a reviewed null."
        )
    person = result.frame.table("person")
    if NATIVE_SPM_ROLE not in person:
        raise SystemExit(f"Combined multispine frame lost {NATIVE_SPM_ROLE}.")
    column = person[NATIVE_SPM_ROLE]
    missing = column.isna()
    if missing.any():
        tag = spine_column("person")
        by_spine = (
            {
                str(spine): int(count)
                for spine, count in person.loc[missing, tag]
                .astype(str)
                .value_counts()
                .sort_index()
                .items()
            }
            if tag in person
            else {}
        )
        raise SystemExit(
            f"Combined multispine frame leaves {NATIVE_SPM_ROLE} null on "
            f"{int(missing.sum())} person row(s) (by spine {by_spine}); the "
            "engine forbids a default for a declared dataset source input."
        )
    failure = _spm_role_column_failure(column)
    if failure is not None:
        raise SystemExit(f"Combined multispine frame {NATIVE_SPM_ROLE} {failure}")
    tag = spine_column("person")
    acs_rows = int(person[tag].eq(ACS_2024_1YR_SPINE).sum()) if tag in person else 0
    if receipt.get("persons") != acs_rows:
        raise SystemExit(
            f"ACS SPM independence role receipt covers {receipt.get('persons')!r} "
            f"person(s), but the combined frame holds {acs_rows} ACS person row(s)."
        )
    return receipt


def _spm_role_column_failure(column: pd.Series) -> str | None:
    if column.isna().any():
        return f"is null on {int(column.isna().sum())} person row(s)."
    if pd.api.types.infer_dtype(column, skipna=False) != "boolean":
        return f"must be Boolean; found dtype {column.dtype}."
    return None


def _require_dense_donor_coverage(
    base: Frame,
    engine: Any | None = None,
    *,
    donor_channel: str | None = ACS_DONOR_CHANNEL_AUTO,
    target_families: TargetFamilies | None = None,
    allowed_default_columns: Mapping[str, str] | None = None,
) -> dict[str, dict[str, object]]:
    """Fail unless every column consumed by the QRF plan has donor signal.

    ``allowed_default_columns`` (``--allow-default-donor-column``) maps a
    column to the reason it may carry only the engine default. For those
    columns the gate skips only the "every observed donor value equals the
    engine default" failure. It still refuses a listed column that is absent
    or has no observed value, one that is not transfer-consumed, one the
    engine has no default for, and one with donor signal (a stale
    allowance). Returns the applied allowances: column -> entity, engine
    default and reason; empty without allowances.
    """

    if engine is None:
        from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

        engine = PolicyEngineUSEngine()
    selected, resolved_channel = _coverage_donor_channel(base, donor_channel)
    plan = target_families or declared_acs_transfer_target_families()
    try:
        requirements = acs_transfer_donor_requirements(selected, plan)
    except ValueError as exc:
        raise SystemExit(
            "Dense ASEC-by-PUF donor has an invalid ACS transfer feature "
            f"surface; selected channel={resolved_channel!r}: {exc}."
        ) from exc

    failures: list[str] = []
    allowances = dict(allowed_default_columns or {})
    present_values: dict[str, Any] = {}
    owners: dict[str, str] = {}
    consumed = {column for columns in requirements.values() for column in columns}
    allowance_defaults = engine.default_values(sorted(allowances)) if allowances else {}
    for column in allowances:
        if column not in consumed:
            failures.append(
                f"--allow-default-donor-column {column}: not a transfer-consumed "
                "donor column of this plan, so there is nothing to allow."
            )
        elif column not in allowance_defaults:
            failures.append(
                f"--allow-default-donor-column {column}: the engine reports no "
                "default for it (unknown, formula-owned or a declared source "
                "input)."
            )
    for entity, columns in requirements.items():
        if entity not in selected.entities:
            failures.extend(
                f"{entity}.{column}: transfer-consumed column is absent "
                "because the donor entity is missing."
                for column in columns
            )
            continue
        table = selected.table(entity)
        for column in columns:
            if column not in table.columns:
                actual_owner = _column_owner(selected, column)
                location = (
                    f"; found on entity {actual_owner!r}"
                    if actual_owner is not None
                    else ""
                )
                failures.append(
                    f"{entity}.{column}: transfer-consumed column is absent{location}."
                )
                continue
            values = table[column].to_numpy()
            if not pd.notna(values).any():
                failures.append(
                    f"{entity}.{column}: transfer-consumed column has no "
                    "observed donor values."
                )
                continue
            present_values[column] = values
            owners[column] = entity

    defaults = engine.default_values(sorted(present_values))
    default_gate = default_valued_columns_gate(present_values, defaults)
    default_valued = default_gate.details["default_valued_columns"]
    allowed: dict[str, dict[str, object]] = {}
    for column, default in sorted(default_valued.items()):
        if column in allowances:
            allowed[column] = {
                "entity": owners[column],
                "engine_default": _json_scalar(default),
                "reason": allowances[column],
            }
            continue
        failures.append(
            f"{owners[column]}.{column}: every observed donor value equals "
            f"the engine default ({default!r}); QRF transfer requires usable "
            "target/predictor signal."
        )
    for column in sorted(set(allowances) & set(present_values) - set(default_valued)):
        if column in allowance_defaults:
            failures.append(
                f"--allow-default-donor-column {column}: the donor has values "
                "other than the engine default, so the allowance is stale."
            )

    if failures:
        raise SystemExit(
            "Dense ASEC-by-PUF donor failed the hard ACS transfer-consumption "
            f"gate; selected channel={resolved_channel!r}:\n  " + "\n  ".join(failures)
        )
    return allowed


def _require_dense_donor_coverage_by_call(
    base: Frame,
    engine: Any | None = None,
    *,
    donor_channel: str | None,
    target_families: TargetFamilies,
    allowed_default_columns: Mapping[str, str] | None = None,
) -> dict[str, dict[str, object]]:
    """:func:`_require_dense_donor_coverage` on each call of the shared plan.

    Under the tax-scale predictors (microcosm#2022) the shared plan's tax
    families fit on every donor row and the rest on ``donor_channel``
    (:func:`acs_local_tax_scale_transfer_calls`), so each call's consumed
    columns are graded on the rows that call fits. A plan with one call is
    graded once, on that call's rows; an empty plan once, as before. With two
    calls, an allowance goes to each call whose plan consumes the column, and
    one that neither consumes goes to the last call, which refuses it. A
    column that one call allows and whose donor rows for the other call carry
    signal is refused there as stale: an allowance is reviewed for the
    donor, not for one call. Returns the applied allowances of every call.
    """

    calls = (
        acs_local_tax_scale_transfer_calls(target_families, donor_channel=donor_channel)
        if target_families
        else ()
    )
    allowances = dict(allowed_default_columns or {})
    if len(calls) < 2:
        channel = calls[0].donor_channel if calls else donor_channel
        options: dict[str, Any] = {} if engine is None else {"engine": engine}
        if allowances:
            options["allowed_default_columns"] = allowances
        return (
            _require_dense_donor_coverage(
                base,
                donor_channel=channel,
                target_families=target_families,
                **options,
            )
            or {}
        )
    if engine is None:
        from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

        engine = PolicyEngineUSEngine()
    shares: list[dict[str, str]] = [{} for _ in calls]
    if allowances:
        claimed: set[str] = set()
        for call, share in zip(calls, shares, strict=True):
            selected, _ = _coverage_donor_channel(base, call.donor_channel)
            try:
                requirements = acs_transfer_donor_requirements(
                    selected, call.target_families
                )
            except ValueError:
                # The gate below refuses this call with its own message.
                requirements = {}
            del selected
            consumed = {
                column for columns in requirements.values() for column in columns
            }
            share.update(
                (column, reason)
                for column, reason in allowances.items()
                if column in consumed
            )
            claimed.update(share)
        shares[-1].update(
            (column, reason)
            for column, reason in allowances.items()
            if column not in claimed
        )
    allowed: dict[str, dict[str, object]] = {}
    for call, share in zip(calls, shares, strict=True):
        allowance_options = {"allowed_default_columns": share} if share else {}
        allowed.update(
            _require_dense_donor_coverage(
                base,
                engine=engine,
                donor_channel=call.donor_channel,
                target_families=call.target_families,
                **allowance_options,
            )
            or {}
        )
    return allowed


def _json_scalar(value: object) -> object:
    """A NumPy scalar as its Python value, for the JSON summary."""

    return value.item() if isinstance(value, np.generic) else value


def _default_donor_column_limitation(
    allowed: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    """The reviewed limitation for ``--allow-default-donor-column`` columns."""

    return {
        "id": DEFAULT_DONOR_COLUMN_LIMITATION,
        "status": "reviewed_default_valued_donor_columns",
        "issue": DEFAULT_DONOR_COLUMN_ISSUE,
        "affected_spines": [ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE],
        "columns": {column: dict(record) for column, record in allowed.items()},
        "reason": (
            "The dense-donor coverage gate accepted these transfer-consumed "
            "donor columns although every donor value equals the engine "
            "default (--allow-default-donor-column, with the reason recorded "
            "for each column)."
        ),
        "treatment": (
            "Donor rows keep the engine default in these columns. The QRF "
            "transfer has no donor signal for them, so the ACS rows' values "
            "carry no information from the donor either."
        ),
        "calibration_blocker": False,
    }


def _column_owner(frame: Frame, column: str) -> str | None:
    try:
        return frame.column_entity(column)
    except ValueError:
        return None


def _coverage_donor_channel(
    base: Frame,
    requested: str | None,
) -> tuple[Frame, str | None]:
    try:
        return resolve_acs_donor_channel(base, requested)
    except ValueError as exc:
        raise SystemExit(f"Invalid ACS transfer donor support metadata: {exc}") from exc


def _require_benefit_participation_transfer(result: AcsMultispineResult) -> None:
    imputed = result.provenance.get("imputed_inputs", [])
    transferred = isinstance(imputed, list) and any(
        isinstance(item, dict)
        and isinstance(item.get("family"), str)
        and item["family"].split("__batch_", 1)[0] == "benefit_participation"
        and isinstance(item.get("column"), str)
        and item["column"].startswith("takes_up_")
        for item in imputed
    )
    if not transferred:
        raise SystemExit(
            "ACS default transfer produced no takes_up_* benefit-participation "
            "input. Refusing to report a complete multispine base."
        )


def _acs_person_rows(frame: Frame) -> np.ndarray:
    person = frame.table("person")
    tag = spine_column("person")
    if tag not in person.columns:
        raise SystemExit(
            f"Combined multispine frame has no {tag}; cannot select the ACS rows."
        )
    return (
        person[tag]
        .astype("string")
        .eq(ACS_2024_1YR_SPINE)
        .fillna(False)
        .to_numpy(dtype=bool)
    )


def _require_acs_self_employment_identity(frame: Frame) -> GateResult:
    """Refuse staging whose ACS self-employment double-counts SEMP (#1380, #1387)."""

    gate = acs_self_employment_identity_gate(
        frame.table("person"), rows=_acs_person_rows(frame)
    )
    if not gate.passed:
        raise SystemExit(
            "ACS self-employment identity failed: " + "; ".join(gate.failures)
        )
    return gate


def _require_puma_ladder_assignment(result: AcsMultispineResult) -> None:
    """Fail unless the enabled multispine resolved launch geography inputs."""

    raw = result.provenance.get("geography_ladder")
    if not isinstance(raw, dict) or raw.get("applied") is not True:
        raise SystemExit(
            "ACS multispine did not apply the required PUMA geography ladder."
        )
    household = result.frame.table("household")
    required = ("puma", "congressional_district_geoid", "county_fips")
    missing = [column for column in required if column not in household]
    if missing:
        raise SystemExit(
            f"PUMA geography assignment omitted household column(s): {missing}."
        )
    nulls = {
        column: int(household[column].isna().sum())
        for column in required
        if household[column].isna().any()
    }
    if nulls:
        raise SystemExit(
            f"PUMA geography assignment left null household values: {nulls}."
        )
    deferred = result.provenance.get("deferred_inputs", [])
    still_deferred = sorted(
        {"congressional_district_geoid", "county_fips"}.intersection(deferred)
        if isinstance(deferred, list)
        else {"congressional_district_geoid", "county_fips"}
    )
    if still_deferred:
        raise SystemExit(
            "PUMA geography assignment still reports resolved input(s) as "
            f"deferred: {still_deferred}."
        )


def _require_block_location(
    result: AcsMultispineResult, block_ladder: UsLocationLadder
) -> GateResult:
    """Hard-gate a ``block_v1`` pool: every geography is its block's lookup."""

    household = result.frame.table("household")
    columns = location_geography_columns(block_ladder)
    missing = [column for column in columns if column not in household]
    if missing:
        raise SystemExit(f"Block location omitted household column(s): {missing}.")
    nulls = {
        column: int(household[column].isna().sum())
        for column in columns
        if household[column].isna().any()
    }
    if nulls:
        raise SystemExit(f"Block location left null household values: {nulls}.")
    if not isinstance(result.provenance.get("household_location"), dict):
        raise SystemExit(
            "ACS multispine did not record the block_v1 household location."
        )
    gate = us_block_location_gate(household, block_ladder)
    if not gate.passed:
        raise SystemExit("Block location gate failed: " + "; ".join(gate.failures))
    return gate


def _block_puma_ladder_agreement(
    block_ladder: UsLocationLadder, puma_ladder: UsPumaLadder
) -> dict[str, object]:
    """Refuse a block/PUMA ladder pair that is not the same 2020 geography.

    Under ``block_v1`` each household's PUMA and congressional district come
    from the block ladder, while the local release still takes its state and
    CD population targets from the PUMA ladder
    (``tools/build_us_acs_local_release.py:ladder_population``). The pair
    must therefore carry the same PUMAs, the same districts and the same CD
    vintage; that is checked here, before the transfer runs. The largest
    per-state and per-district population differences are recorded, not
    refused.
    """

    assert block_ladder.puma is not None  # checked when the ladder is loaded
    plan = block_ladder.primary_congressional_district_plan
    puma_cd_vintage = puma_ladder.layer_vintages["congressional_district"]
    if plan != puma_cd_vintage:
        raise SystemExit(
            f"--block-ladder assigns {plan!r} congressional districts but "
            f"--puma-ladder's population targets use {puma_cd_vintage!r}."
        )
    population = np.asarray(block_ladder.population, dtype=np.float64)
    block_state = block_ladder.block_geoid // 10**13
    block_cd = np.asarray(
        block_ladder.congressional_district_plans[plan], dtype=np.int64
    )
    puma_state = np.asarray(puma_ladder.puma, dtype=np.int64) // 100_000
    comparisons = {
        "pumas": (
            pd.Series(population).groupby(block_ladder.puma).sum(),
            pd.Series(np.asarray(puma_ladder.puma_population, dtype=np.float64))
            .groupby(np.asarray(puma_ladder.puma, dtype=np.int64))
            .sum(),
        ),
        "states": (
            pd.Series(population).groupby(block_state).sum(),
            pd.Series(np.asarray(puma_ladder.puma_population, dtype=np.float64))
            .groupby(puma_state)
            .sum(),
        ),
        "congressional_districts": (
            pd.Series(population).groupby(block_cd).sum(),
            pd.Series(np.asarray(puma_ladder.cd_overlap_population, dtype=np.float64))
            .groupby(np.asarray(puma_ladder.cd_overlap_cd, dtype=np.int64))
            .sum(),
        ),
    }
    record: dict[str, object] = {"congressional_district_plan": plan}
    mismatched: list[str] = []
    for name, (block_totals, puma_totals) in comparisons.items():
        only_block = sorted(set(block_totals.index) - set(puma_totals.index))
        only_puma = sorted(set(puma_totals.index) - set(block_totals.index))
        shared = block_totals.index.intersection(puma_totals.index)
        difference = (block_totals[shared] - puma_totals[shared]).abs()
        record[name] = {
            "block_ladder": int(len(block_totals)),
            "puma_ladder": int(len(puma_totals)),
            "only_in_block_ladder": [int(value) for value in only_block[:10]],
            "only_in_puma_ladder": [int(value) for value in only_puma[:10]],
            "max_abs_population_difference": (
                float(difference.max()) if len(difference) else 0.0
            ),
        }
        if only_block or only_puma:
            mismatched.append(
                f"{name}: {len(only_block)} only in --block-ladder "
                f"(e.g. {only_block[:3]}), {len(only_puma)} only in "
                f"--puma-ladder (e.g. {only_puma[:3]})"
            )
    if mismatched:
        raise SystemExit(
            "--block-ladder and --puma-ladder are not the same 2020 geography: "
            + "; ".join(mismatched)
            + "."
        )
    return record


def location_root_attributes(
    *,
    location_rule: str,
    location_seed: int,
    location_clones: int,
    block_ladder_sha256: str,
    block_ladder_vintages: Mapping[str, str],
    puma_ladder_sha256: str,
    puma_ladder_vintages: Mapping[str, str],
) -> dict[str, str]:
    """H5 root attributes recording a ``block_v1`` location step.

    The block ladder located every household; the PUMA ladder is still pinned
    because the local release draws its state and CD population targets from
    it. ``tools/build_us_acs_local_release.py`` writes the same attributes on
    the calibrated artifact from the staging summary.
    """

    return {
        LOCATION_RULE_ATTR: location_rule,
        LOCATION_SEED_ATTR: str(int(location_seed)),
        LOCATION_CLONES_ATTR: str(int(location_clones)),
        LOCATION_BLOCK_LADDER_SHA256_ATTR: str(block_ladder_sha256),
        LOCATION_BLOCK_LADDER_VINTAGES_ATTR: json.dumps(
            dict(block_ladder_vintages), sort_keys=True
        ),
        PUMA_LADDER_ARTIFACT_SHA256_ATTR: str(puma_ladder_sha256),
        PUMA_LADDER_VINTAGES_ATTR: json.dumps(
            dict(puma_ladder_vintages), sort_keys=True
        ),
    }


def _household_location_summary(
    args: argparse.Namespace,
    result: AcsMultispineResult,
    *,
    block_ladder: UsLocationLadder,
    puma_ladder_sha256: str,
    base_location: dict[str, object] | None,
    ladder_agreement: dict[str, object] | None,
    gate: GateResult,
) -> dict[str, object]:
    """The staging summary's ``household_location`` block (``block_v1`` only)."""

    record = result.provenance["household_location"]
    assert isinstance(record, dict)
    return {
        **record,
        "block_ladder_path": str(args.block_ladder.resolve()),
        "puma_ladder": {
            "path": str(args.puma_ladder.resolve()),
            "sha256": puma_ladder_sha256,
            "role": (
                "coverage summary and downstream state/CD population targets; "
                "not used to assign geography under block_v1"
            ),
        },
        "donor_base_location": base_location,
        "ladder_agreement": ladder_agreement,
        "gate": {
            "name": gate.name,
            "passed": gate.passed,
            "failures": list(gate.failures),
            "details": dict(gate.details),
        },
    }


def _require_default_transfer_coverage(
    result: AcsMultispineResult,
    donor: Frame,
    *,
    target_families: TargetFamilies | None = None,
) -> dict[str, object]:
    """Prove every planned target is present and complete on its ACS universe."""

    expected: dict[str, str] = {}
    plan = target_families or default_acs_transfer_target_families(donor)
    for entity, entity_families in plan.items():
        for targets in entity_families.values():
            for target in targets:
                expected[target] = entity
    # Deterministically derived columns are as load-bearing as fitted ones:
    # a plan carrying the CGD parents owes the derived memo leg too.
    expected.update(acs_derived_transfer_expectations(plan))
    raw_imputed = result.provenance.get("imputed_inputs", [])
    if not isinstance(raw_imputed, list):
        raise SystemExit("ACS imputed-input provenance must be a JSON list.")
    entries = {
        item["column"]: item
        for item in raw_imputed
        if isinstance(item, dict) and isinstance(item.get("column"), str)
    }
    if len(entries) != len(
        [item for item in raw_imputed if isinstance(item, dict) and "column" in item]
    ):
        raise SystemExit("ACS imputed-input provenance contains duplicate columns.")
    # WKHP plus an explicitly recorded completion can legitimately need no
    # fit. Keep this exception narrow: other default targets still require
    # transfer receipts; any remaining hours gaps require a fallback receipt.
    native_hours_column = "weekly_hours_worked_before_lsr"
    native_inputs = result.provenance.get("native_inputs", {})
    native_hours = (
        native_inputs.get(native_hours_column, {})
        if isinstance(native_inputs, dict)
        else {}
    )
    modeled = result.provenance.get("hours_modeled_completion")
    modeled_rows = 0
    if modeled is not None:
        if not (
            isinstance(modeled, dict)
            and modeled.get("policy") == ACS_UNDER15_ZERO_POLICY
            and modeled.get("version") == 1
            and modeled.get("provenance") == "modeled_assumption"
            and modeled.get("column") == native_hours_column
            and type(modeled.get("modeled_rows")) is int
            and modeled["modeled_rows"] >= 0
        ):
            raise SystemExit("Invalid ACS modeled hours completion receipt.")
        modeled_rows = modeled["modeled_rows"]
    native_complete: dict[str, dict] = {}
    if (
        native_hours_column in expected
        and isinstance(native_hours, dict)
        and native_hours.get("entity") == "person"
        and native_hours.get("provenance") == "acs_2024_1yr_native"
        and isinstance(native_hours.get("source_columns"), list)
        and "WKHP" in native_hours["source_columns"]
        and type(native_hours.get("missing_rows")) is int
        and native_hours["missing_rows"] == modeled_rows
    ):
        native_complete[native_hours_column] = native_hours
    # microcosm#1021: the local lane maps is_disabled/is_blind natively on
    # every ACS row (the six difficulty items, plus SSIP for is_disabled), so
    # the null-only transfer has nothing to fit. Accept only an exact,
    # complete native receipt; a partial or non-native one still needs a fit.
    native_modeled_rows = {native_hours_column: modeled_rows}
    for column in ACS_LOCAL_DISABILITY_COLUMNS:
        native_flag = (
            native_inputs.get(column) if isinstance(native_inputs, dict) else None
        )
        if (
            column in expected
            and isinstance(native_flag, dict)
            and native_flag.get("entity") == "person"
            and native_flag.get("provenance") == ACS_NATIVE_PROVENANCE
            and isinstance(native_flag.get("source_columns"), list)
            and set(_NATIVE_DISABILITY_SOURCES[column]).issubset(
                native_flag["source_columns"]
            )
            and type(native_flag.get("missing_rows")) is int
            and native_flag["missing_rows"] == 0
        ):
            native_complete[column] = native_flag
            native_modeled_rows[column] = 0
    missing = sorted(set(expected) - set(entries) - set(native_complete))
    if missing:
        raise SystemExit(
            "ACS default transfer omitted donor-observed model input(s): "
            f"{missing}. Refusing to report a complete multispine base."
        )

    structural_pending: list[dict[str, object]] = []
    for column, entity in sorted(expected.items()):
        table = result.frame.table(entity)
        if column not in table:
            raise SystemExit(
                f"ACS transfer registered {column!r} but the combined {entity!r} "
                "table does not contain it."
            )
        tag = spine_column(entity)
        if tag not in table:
            raise SystemExit(
                f"Combined staging frame lacks ACS spine tag {tag!r} on {entity!r}."
            )
        acs_mask = table[tag].eq(ACS_2024_1YR_SPINE)
        if not acs_mask.any():
            raise SystemExit(f"Combined staging frame has no ACS rows on {entity!r}.")
        missing_mask = table[column].isna() & acs_mask
        missing_rows = int(missing_mask.sum())
        if column in entries:
            raw_unmodeled = entries[column].get("unmodeled_recipient_rows", 0)
        else:
            receipt = native_complete[column]
            native_modeled = native_modeled_rows[column]
            if type(receipt.get("observed_rows")) is not int or receipt[
                "observed_rows"
            ] + native_modeled != int(acs_mask.sum()):
                label = "hours" if column == native_hours_column else column
                raise SystemExit(
                    f"ACS native {label} receipt has incorrect row coverage."
                )
            raw_unmodeled = receipt["missing_rows"] - native_modeled
        if type(raw_unmodeled) is not int or raw_unmodeled < 0:
            raise SystemExit(
                f"ACS imputation provenance for {column!r} has invalid "
                f"unmodeled_recipient_rows={raw_unmodeled!r}."
            )
        if missing_rows != raw_unmodeled:
            raise SystemExit(
                f"ACS transfer provenance for {column!r} reports "
                f"{raw_unmodeled} unmodeled row(s), but the combined ACS spine "
                f"contains {missing_rows} missing row(s)."
            )
        if missing_rows == 0:
            continue
        if column != "pre_subsidy_rent" or entity != "person":
            raise SystemExit(
                f"ACS default transfer left {missing_rows} unmodeled row(s) in "
                f"required input {column!r}."
            )
        gq_mask = _acs_group_quarters_person_mask(result.frame)
        if not missing_mask.equals(gq_mask):
            raise SystemExit(
                "ACS pre_subsidy_rent may remain absent only for native "
                "group-quarters rows."
            )
        structural_pending.append(
            {
                "column": column,
                "entity": entity,
                "rows": missing_rows,
                "reason": "ACS group-quarters rows are outside the housing-tenure universe",
            }
        )

    coverage = {
        "expected_inputs": sorted(expected),
        "registered_inputs": sorted(entries),
        "structural_pending": structural_pending,
    }
    if native_complete:
        coverage["native_registered_inputs"] = sorted(native_complete)
    if modeled is not None:
        coverage["modeled_hours_rows"] = modeled_rows
    return coverage


def _acs_group_quarters_person_mask(frame: Frame) -> pd.Series:
    household = frame.table("household")
    person = frame.table("person")
    required = {"household_id", "TYPEHUGQ", spine_column("household")}
    missing = sorted(required - set(household.columns))
    if missing:
        raise SystemExit(
            "Cannot validate ACS group-quarters transfer gaps; household table "
            f"lacks {missing}."
        )
    kind = pd.to_numeric(household["TYPEHUGQ"], errors="coerce")
    gq_households = household.loc[
        household[spine_column("household")].eq(ACS_2024_1YR_SPINE) & kind.isin([2, 3]),
        "household_id",
    ]
    return person[spine_column("person")].eq(ACS_2024_1YR_SPINE) & person[
        "person_household_id"
    ].isin(gq_households)


def _reviewed_limitations(
    result: AcsMultispineResult,
    *,
    transfer_coverage: dict[str, object],
    input_null_audit: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Document accepted source-universe and geographic precision limits."""

    geography = result.provenance["geography_ladder"]
    if not isinstance(geography, dict):  # guarded by _require_puma_ladder_assignment
        raise TypeError("geography_ladder provenance must be a mapping.")

    acs_nulls = [
        entry
        for entry in input_null_audit
        if isinstance(entry.get("missing_rows_by_spine"), dict)
        and int(entry["missing_rows_by_spine"].get(ACS_2024_1YR_SPINE, 0)) > 0
    ]
    gq_counts = _acs_group_quarters_counts(result.frame)
    gq_entity_by_column = {
        "pre_subsidy_rent": "person",
        "spm_unit_tenure_type": "spm_unit",
        "tenure_type": "household",
    }

    def is_exact_gq_null(entry: dict[str, object]) -> bool:
        column = entry.get("column")
        entity = gq_entity_by_column.get(column)
        missing_by_spine = entry.get("missing_rows_by_spine")
        return (
            entity is not None
            and entry.get("entity") == entity
            and isinstance(missing_by_spine, dict)
            and int(missing_by_spine.get(ACS_2024_1YR_SPINE, 0)) == gq_counts[entity]
        )

    gq_nulls = [entry for entry in acs_nulls if is_exact_gq_null(entry)]
    other_native_nulls = [entry for entry in acs_nulls if not is_exact_gq_null(entry)]
    structural_pending = transfer_coverage.get("structural_pending", [])
    if not isinstance(structural_pending, list):
        raise TypeError("transfer_coverage.structural_pending must be a list.")

    limitations = [
        {
            "id": "acs_group_quarters_housing_universe",
            "status": "reviewed_structural_absence",
            "affected_spine": ACS_2024_1YR_SPINE,
            "affected_rows": gq_counts,
            "affected_columns": {
                "household": [
                    "tenure_type",
                    "acs_monthly_contract_rent",
                    "acs_monthly_gross_rent",
                    "acs_annual_property_tax",
                ],
                "spm_unit": ["spm_unit_tenure_type"],
                "person": ["pre_subsidy_rent", "real_estate_taxes"],
            },
            "reason": (
                "ACS PUMS housing-unit tenure, rent, and property-tax fields "
                "are outside the TYPEHUGQ 2/3 group-quarters universe."
            ),
            "treatment": (
                "Preserve those values as structural nulls; filling them with "
                "zero or donor housing values would synthesize an unobserved "
                "housing unit."
            ),
            "engine_input_nulls": gq_nulls,
            "transfer_evidence": structural_pending,
            "calibration_blocker": False,
        },
        {
            "id": "native_acs_source_universe_blanks",
            "status": "reviewed_source_missingness",
            "affected_spine": ACS_2024_1YR_SPINE,
            "reason": (
                "Native ACS inputs retain official blank universes; the ACS "
                "mapping contract forbids inventing zeros or component splits."
            ),
            "treatment": (
                "Preserve nullable source semantics after transferring every "
                "donor-observed model-required input with an eligible fit."
            ),
            "engine_input_nulls_excluding_group_quarters_housing": (other_native_nulls),
            "calibration_blocker": False,
        },
        (
            _block_v1_sub_puma_limitation(geography)
            if geography.get("location_rule") == US_LOCATION_RULE_BLOCK_V1
            else {
                "id": "sub_puma_geographic_precision",
                "status": "reviewed_probabilistic_assignment",
                "observed_geography": {
                    "acs_2024_1yr": ["state_fips", "puma"],
                    "asec_puf": (
                        [
                            "state_fips",
                            "tract_geoid",
                            "congressional_district_geoid",
                            "county_fips",
                        ]
                        if geography.get("donor_geography") == "preserved_assigned"
                        else ["state_fips"]
                    ),
                },
                "assigned_geography": [
                    "puma",
                    "congressional_district_geoid",
                    "county_fips",
                ],
                "donor_geography": geography.get("donor_geography"),
                "unavailable_exact_geography": list(
                    geography.get(
                        "unresolved_sub_puma_inputs",
                        ["block_geoid", "tract_geoid"],
                    )
                ),
                "unavailable_exact_geography_scope": (
                    "acs_2024_1yr"
                    if geography.get("donor_geography") == "preserved_assigned"
                    else "acs_2024_1yr,asec_puf"
                ),
                "reason": (
                    "ACS PUMS identifies residence only through state and 2020 "
                    "PUMA; exact block, tract, county, and congressional district "
                    "cannot be recovered for a source microrecord."
                ),
                "treatment": (
                    (
                        "Retain each ACS record's observed PUMA and assign its "
                        "119th-CD/county from official population-weighted PUMA "
                        "overlaps using the recorded seed. Donor records keep "
                        "their certified block-ladder district/county, with PUMA "
                        "derived exactly from the assigned 2020 tract. Do not "
                        "synthesize ACS block or tract."
                    )
                    if geography.get("donor_geography") == "preserved_assigned"
                    else (
                        "Retain each ACS record's observed PUMA, draw ASEC PUMA "
                        "within native state, and assign 119th-CD/county from "
                        "official population-weighted PUMA overlaps using the "
                        "recorded seed. Do not synthesize block or tract."
                    )
                ),
                "assignment_seed": geography.get("seed"),
                "layer_vintages": geography.get("layer_vintages", {}),
                "calibration_blocker": False,
            }
        ),
    ]
    spm_role = result.provenance.get("spm_independence_role")
    if isinstance(spm_role, dict):
        limitations.append(_spm_role_limitation(spm_role))
    dropped = result.provenance.get("acs_group_quarters_children")
    if isinstance(dropped, dict):
        limitations.append(_group_quarters_children_limitation(dropped))
    withheld = result.provenance.get("withheld_native_inputs")
    if isinstance(withheld, dict) and withheld:
        limitation = _withheld_native_inputs_limitation(withheld)
        if limitation is not None:
            limitations.append(limitation)
    return limitations


def _withheld_native_inputs_limitation(
    withheld: Mapping[str, object],
) -> dict[str, object] | None:
    """Disclose withheld native inputs when the donor base lacks them."""

    if "is_unmarried_partner_of_household_head" not in withheld:
        return None
    return {
        "id": "acs_unmarried_partner_flag_withheld",
        "status": "reviewed_inherited_absence",
        "issue": "microcosm#38",
        "column": "is_unmarried_partner_of_household_head",
        "affected_spines": ["asec_puf", ACS_2024_1YR_SPINE],
        "withheld_native_inputs": dict(withheld),
        "reason": (
            "The donor base carries no is_unmarried_partner_of_household_head "
            "column (built before microcosm#38), so ACS staging withholds its "
            "native RELSHIPP 22/24 unmarried-partner flag and leaves the "
            "column off both spines. Consumer simulations therefore take the "
            "engine default False across both spines, affecting "
            "spm_unit_head_spouse_earned_cap and unmarried-partner head/spouse "
            "checks."
        ),
        "treatment": (
            "Recorded in orchestration.provenance.withheld_native_inputs and "
            "withheld_native_inputs when present. Re-staging against a "
            "post-#38 donor base restores Census PERRP / ACS RELSHIPP."
        ),
        "calibration_blocker": False,
    }


def _group_quarters_children_limitation(
    receipt: dict[str, object],
) -> dict[str, object]:
    """Disclose the interim drop of ACS group-quarters children (d1484)."""

    return {
        "id": "acs_group_quarters_children_outside_spm_universe",
        "status": "reviewed_interim_exclusion",
        "affected_spine": ACS_2024_1YR_SPINE,
        "rule": receipt.get("rule"),
        "authority": receipt.get("authority"),
        "decision": receipt.get("decision"),
        "reason": (
            "A group-quarters person under 15 is a one-person SPM unit with no "
            "classified adult under any role, and the built-with engine measures "
            "every SPM unit, so one such unit refuses every SPM measurement on "
            "the release. The source places ACS group quarters outside the SPM "
            "universe."
        ),
        "treatment": (
            "Remove these records from the staged population before the "
            "transfer. They leave every fiscal total as well as SPM "
            "measurement; calibration to the state and district population "
            "marginals re-spreads their weight. Every other group-quarters "
            "record stays."
        ),
        "flip_condition": receipt.get("flip_condition"),
        "counts": {
            key: receipt.get(key)
            for key in (
                "group_quarters_households",
                "households_dropped",
                "persons_dropped",
                "household_weight_share_dropped",
            )
        },
        "calibration_blocker": False,
    }


_SPM_ROLE_GROUP_QUARTERS_CHILDREN = (
    "Group-quarters persons under 15 have no classified adult under any role; "
    "the source places group quarters outside the ACS SPM universe. When the "
    "staging drops them, the acs_group_quarters_children_outside_spm_universe "
    "limitation records it."
)


def _spm_role_limitation(receipt: dict[str, object]) -> dict[str, object]:
    """Document the ACS arm of the SPM independence role and what it cannot see.

    A receipt that counts split-off SPM units was derived on the local lane's
    split partition (microcosm#1023); any other, on the household partition.
    """

    counts = [
        "persons",
        "role_true_persons",
        "independent_minor_persons",
        "housing_units_classified_only_by_role",
        "group_quarters_units_without_classified_adult",
    ]
    split = "split_off_spm_units" in receipt
    if split:
        counts += ["split_off_spm_units", "split_off_persons_aged_15_to_17"]
        reason = (
            "ACS PUMS carries no Census SPM fields and no SPM_ID. The staging "
            "splits each ACS household's SPM unit: adult roommates and other "
            "nonrelatives (RELSHIPP 34 or 36, aged 15 or over) head one-person "
            f"units of their own ({ACS_LOCAL_SPM_UNIT_ISSUE}), and everyone else "
            "stays in the reference person's unit. There the ASEC rule's unit "
            "head is the reference person and its family branch is the "
            "reference person's spouse; a split-off unit's head is its only "
            "person, as is a group-quarters record's."
        )
        treatment = (
            "Derive the role from RELSHIPP and the split; never default it. A "
            "split-off person holds the role as their unit's head, so a "
            "split-off 15-to-17-year-old is an independent minor. The ASEC "
            "rule's unrelated-subfamily branch has no ACS counterpart. "
            + _SPM_ROLE_GROUP_QUARTERS_CHILDREN
        )
    else:
        reason = (
            "ACS PUMS carries no Census SPM fields and no SPM_ID, so each ACS "
            "household is one SPM unit. On that partition the ASEC rule's unit "
            "head is the reference person (or a group-quarters record's sole "
            "person) and its family branch is the reference person's spouse."
        )
        treatment = (
            "Derive the role from RELSHIPP on the household partition; never "
            "default it. The ASEC rule's unrelated-subfamily branch has no ACS "
            "counterpart, and a household unit cannot see a teen who would head "
            "a separate Census SPM unit. " + _SPM_ROLE_GROUP_QUARTERS_CHILDREN
        )
    limitation: dict[str, object] = {
        "id": (
            "acs_spm_independence_role_split_partition"
            if split
            else "acs_spm_independence_role_household_partition"
        ),
        "status": "reviewed_source_derivation",
        "affected_spine": ACS_2024_1YR_SPINE,
        "affected_columns": {"person": [NATIVE_SPM_ROLE]},
        "rule": receipt.get("rule"),
        "partition": receipt.get("partition"),
        "asec_rule": receipt.get("asec_rule"),
        "reason": reason,
        "treatment": treatment,
        "counts": {key: receipt.get(key) for key in counts},
        "validation": "experiments/acs-spm-role-asec-validation.md",
        "calibration_blocker": False,
    }
    if split:
        limitation["split_validation"] = (
            "experiments/acs-spm-role-split-heads-receipt.json"
        )
    return limitation


def _block_v1_sub_puma_limitation(geography: dict[str, object]) -> dict[str, object]:
    """The ``sub_puma_geographic_precision`` limitation under ``block_v1``.

    Every household carries one 2020 block and every geography derived from
    it; what stays unknowable is which block inside the source geography a
    record's respondent actually lives in.
    """

    donor_geography = geography.get("donor_geography")
    columns = list(geography.get("resolved_model_inputs", []))
    if donor_geography != DONOR_BLOCK_PRESERVED:
        raise ValueError(
            "A block_v1 pool keeps every donor's block, so its donor geography "
            f"must be {DONOR_BLOCK_PRESERVED!r}, not {donor_geography!r}."
        )
    donor_observed = ["state_fips", "block_geoid"]
    donor_reason = (
        "An ASEC-by-PUF donor's block is the one its block_v1 base-H5 build "
        "drew within the donor's CPS source geography: its identified county, "
        "else its state outside the counties that year's file identifies "
        "(donor_base_location in the staging summary's household_location "
        "records that build's rule). This stage keeps it rather than "
        "redrawing it, and refuses a base located under any other rule."
    )
    return {
        "id": "sub_puma_geographic_precision",
        "status": "reviewed_probabilistic_assignment",
        "location_rule": US_LOCATION_RULE_BLOCK_V1,
        "assignment_rule": geography.get("assignment_rule"),
        "observed_geography": {
            "acs_2024_1yr": ["state_fips", "puma"],
            "asec_puf": donor_observed,
        },
        "assigned_geography": columns,
        "donor_geography": donor_geography,
        "unavailable_exact_geography": [],
        "unavailable_exact_geography_scope": None,
        "reason": (
            "ACS PUMS identifies residence only through state and 2020 PUMA, "
            "so the block an ACS household occupies cannot be recovered for "
            "a source microrecord; it is drawn. " + donor_reason
        ),
        "treatment": (
            "Give each ACS household one 2020 census block drawn with "
            "probability proportional to 2020 block population within its "
            "observed PUMA, keep the block each donor's block_v1 base drew "
            "within its CPS source geography, and derive block, tract, "
            "county, place, SLDU/SLDL, CBSA, PUMA and congressional district "
            "from the block through the block ladder. ACS rows therefore now "
            "carry block/tract/place/SLD/CBSA, and no household's geographies "
            "contradict each other."
        ),
        "assignment_seed": geography.get("seed"),
        "layer_vintages": geography.get("block_layer_vintages", {}),
        "calibration_blocker": False,
    }


def _acs_group_quarters_counts(frame: Frame) -> dict[str, int]:
    household = frame.table("household")
    person = frame.table("person")
    household_tag = spine_column("household")
    required_household = {"household_id", "TYPEHUGQ", household_tag}
    required_person = {
        "person_household_id",
        "person_spm_unit_id",
        spine_column("person"),
    }
    missing = sorted(
        (required_household - set(household.columns))
        | (required_person - set(person.columns))
    )
    if missing:
        raise SystemExit(
            "Cannot summarize reviewed ACS group-quarters limitations; "
            f"combined frame lacks {missing}."
        )
    kind = pd.to_numeric(household["TYPEHUGQ"], errors="coerce")
    household_mask = household[household_tag].eq(ACS_2024_1YR_SPINE) & kind.isin([2, 3])
    household_ids = household.loc[household_mask, "household_id"]
    person_mask = person[spine_column("person")].eq(ACS_2024_1YR_SPINE) & person[
        "person_household_id"
    ].isin(household_ids)
    return {
        "household": int(household_mask.sum()),
        "person": int(person_mask.sum()),
        "spm_unit": int(person.loc[person_mask, "person_spm_unit_id"].nunique()),
    }


def _family_links_summary(
    args: argparse.Namespace, result: AcsMultispineResult
) -> dict[str, object]:
    if not args.acs_family_links:
        return {"enabled": False}
    return {"enabled": True, **result.provenance["loader"]["family_links"]}


def _build_summary(
    *,
    args: argparse.Namespace,
    summary_path: Path,
    manifest: acs_sources.AcsSourceManifest,
    source: AcsPumsSource,
    base_rows: dict[str, int],
    base_mass: float,
    base_sha256: str,
    donor_release: dict[str, object] | None,
    base_location: dict[str, object],
    manifest_sha256: str,
    result: AcsMultispineResult,
    weights_audit: dict[str, object],
    transfer_coverage: dict[str, object],
    input_null_audit: list[dict[str, object]],
    staging_export_peak_bytes: int,
    puma_ladder: UsPumaLadder,
    puma_ladder_sha256: str,
) -> dict[str, object]:
    output_rows = _row_counts(result.frame)
    output_mass = float(result.frame.weights_for("household").total)
    block_location = args.location_rule != US_LOCATION_RULE_LEGACY
    geography_ladder: dict[str, object] = {
        "path": str(args.puma_ladder.resolve()),
        "sha256": puma_ladder_sha256,
        "pumas": len(puma_ladder),
        "layer_vintages": puma_ladder.layer_vintages,
        "seed": args.geography_seed,
        "assignment": result.provenance["geography_ladder"],
    }
    orchestration: dict[str, object] = {
        "chunksize": args.chunksize,
        "acs_share": args.acs_share,
        "max_households": args.max_households,
        "seed": args.seed,
        "geography_seed": args.geography_seed,
        "n_estimators": args.n_estimators,
        "max_targets_per_fit": args.max_targets_per_fit,
        "donor_channel": args.donor_channel,
        "allow_esi_premium_gaps": bool(args.allow_esi_premium_gaps),
        "provenance": result.provenance,
    }
    if block_location:
        # The PUMA ladder no longer assigns geography; its sha stays pinned
        # (population targets) and the block ladder's is recorded beside it.
        household_location = result.provenance["household_location"]
        assert isinstance(household_location, dict)
        geography_ladder.update(
            {
                "seed": args.location_seed,
                "location_rule": args.location_rule,
                "block_ladder": {
                    "path": str(args.block_ladder.resolve()),
                    **dict(household_location["block_ladder"]),
                },
            }
        )
        orchestration.update(
            {
                "location_rule": args.location_rule,
                "location_seed": args.location_seed,
                "location_clones": args.location_clones,
                "block_ladder_sha256": household_location["block_ladder"]["sha256"],
            }
        )
    return {
        "version": 1,
        "stage": "acs_2024_1yr_multispine_base",
        "artifact_kind": "nullable_precalibration_staging_h5",
        "calibration_applied": False,
        "simulation_ready": False,
        "simulation_ready_except_calibration": True,
        "simulation_readiness_blockers": ["calibration_not_applied"],
        "reviewed_limitations": _reviewed_limitations(
            result,
            transfer_coverage=transfer_coverage,
            input_null_audit=input_null_audit,
        ),
        "period": args.period,
        "base": {
            "path": str(args.base_h5.resolve()),
            "sha256": base_sha256,
            "rows": base_rows,
            "household_weight_total": base_mass,
            "donor_release": donor_release,
            "location": base_location,
        },
        "engine_versions": _engine_versions(),
        "acs_family_links": _family_links_summary(args, result),
        "acs_sources": _source_provenance(
            manifest,
            source,
            manifest_path=args.source_manifest,
            manifest_sha256=manifest_sha256,
        ),
        "geography_ladder": geography_ladder,
        "orchestration": orchestration,
        "weights_audit": weights_audit,
        "transfer_coverage": transfer_coverage,
        "reviewed_engine_input_nulls": input_null_audit,
        "staging_export_peak_estimate_bytes": staging_export_peak_bytes,
        "rows": {
            "base": base_rows,
            "combined": output_rows,
        },
        "household_weight_totals": {
            "base": base_mass,
            "combined": output_mass,
        },
        "spine_totals": _spine_totals(result.frame),
        "output": {
            "path": str(args.out_h5.resolve()),
            "sha256": _sha256(args.out_h5),
            "summary_path": str(summary_path.resolve()),
            "rows": output_rows,
            "household_weight_total": output_mass,
        },
    }


def _source_provenance(
    manifest: acs_sources.AcsSourceManifest,
    source: AcsPumsSource,
    *,
    manifest_path: Path | None,
    manifest_sha256: str,
) -> dict[str, object]:
    resolved_manifest_path = _manifest_file(manifest_path)
    local_paths = {
        "household": source.household_zip.resolve(),
        "person": source.person_zip.resolve(),
    }
    return {
        "manifest": (
            str(resolved_manifest_path)
            if manifest_path is not None
            else _PACKAGED_MANIFEST_REFERENCE
        ),
        "manifest_sha256": manifest_sha256,
        "version": manifest.version,
        "spine": manifest.spine,
        "vintage": manifest.vintage,
        "verified_on": manifest.verified_on,
        "source_directory": manifest.source_directory,
        "artifacts": [
            {
                "role": artifact.role,
                "filename": artifact.filename,
                "url": artifact.url,
                "sha256": artifact.sha256,
                "size_bytes": artifact.size_bytes,
                "local_path": str(local_paths[artifact.role]),
            }
            for artifact in manifest.artifacts
        ],
    }


def _manifest_file(override: Path | None) -> Path:
    if override is not None:
        return override.resolve()
    return Path(acs_sources.__file__).with_name("acs_2024_1yr_sources.json")


def _validate_artifact_paths(
    args: argparse.Namespace,
    *,
    summary_path: Path,
) -> None:
    base = args.base_h5.resolve()
    output = args.out_h5.resolve()
    summary = summary_path.resolve()
    if args.out_h5.suffix != ".h5":
        raise SystemExit(f"--out-h5 must end with .h5, got {args.out_h5.name!r}.")
    if base == output:
        raise SystemExit("--out-h5 must differ from --base-h5.")
    if summary in {base, output}:
        raise SystemExit("--summary must differ from both --base-h5 and --out-h5.")
    ladder = args.puma_ladder.resolve()
    if ladder == output:
        raise SystemExit("--puma-ladder must differ from --out-h5.")
    block_ladder = getattr(args, "block_ladder", None)
    if block_ladder is not None and block_ladder.resolve() in {output, summary}:
        raise SystemExit("--block-ladder must differ from --out-h5 and --summary.")


def _spine_totals(frame: Frame) -> dict[str, dict[str, Any]]:
    spine_values: set[str] = set()
    for entity in frame.entities:
        column = spine_column(entity)
        table = frame.table(entity)
        if column not in table:
            raise ValueError(f"Combined ACS base lacks required spine tag {column!r}.")
        if table[column].isna().any():
            raise ValueError(
                f"Combined ACS base carries missing values in spine tag {column!r}."
            )
        spine_values.update(map(str, table[column].dropna().unique()))

    household = frame.table("household")
    household_spine = household[spine_column("household")]
    weights = pd.Series(
        frame.weights_for("household").values,
        index=household.index,
    )
    return {
        spine: {
            "rows": {
                entity: int(frame.table(entity)[spine_column(entity)].eq(spine).sum())
                for entity in frame.entities
            },
            "household_weight_total": float(
                weights.loc[household_spine.eq(spine)].sum()
            ),
        }
        for spine in sorted(spine_values)
    }


def _load_base_frame(path: Path) -> Frame:
    """Load the dense donor H5 without importing PolicyEngine-US at tool import."""
    consumer = "legacy ACS multispine base --base-h5 loader (_load_base_frame)"
    sha256 = refuse_denied_pool_h5(path, consumer=consumer)

    with pd.HDFStore(path, mode="r") as store:
        tables = {
            entity: read_frame_table(store, entity) for entity in US_SCHEMA.entities
        }
    household_weights = (
        tables["household"].pop("household_weight").to_numpy(dtype=np.float64)
    )
    assert_h5_unchanged(path, sha256, consumer=consumer)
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
    refuse_denied_frame(frame, consumer=consumer)
    return frame


def _write_dataset(
    frame: Frame,
    path: Path,
    *,
    period: int,
    artifact_kind: str = "nullable_precalibration_staging_h5",
    root_attributes: dict[str, str] | None = None,
) -> None:
    """Write the staging H5 a row range at a time, then check every stored value.

    Each entity table is stored as ``put_frame_table`` stores it: pandas'
    fixed format, a nullable Boolean column as NumPy Booleans, or as an object
    column with ``pd.NA`` named in the codec attribute when values are missing.
    The household table gains ``household_weight`` as its last column.
    ``write_streamed_nullable_us_h5`` writes each number and Boolean array
    ``_STAGING_EXPORT_RANGE_BYTES`` at a time and each string column and the
    object array whole, without copying a table, then reopens the file and
    compares every stored value with the frame before it replaces ``path``
    (tracker task 2.5 · 3). The decoded tables, ``_time_period``, the metadata
    row and the root attributes are the ones the whole-table write stored;
    only the numbering of a table's arrays inside the file can differ.

    ``root_attributes`` (text values) are set on the HDF5 root node and
    checked; the default writes none. Any earlier file at ``path`` is removed
    first, and a failed write leaves no file there.
    """

    frame.check_shared_columns()
    output = Path(path)
    output.unlink(missing_ok=True)
    tables = _staging_export_tables(frame)
    write_streamed_nullable_us_h5(
        tables,
        output,
        period=int(period),
        artifact_kind=artifact_kind,
        household_weight_kind=frame.weights_for("household").kind.value,
        chunk_rows=_staging_export_chunk_rows(tables),
        root_attributes=(
            {key: str(value) for key, value in root_attributes.items()}
            if root_attributes
            else None
        ),
    )


def _staging_export_tables(frame: Frame) -> dict[str, StreamedEntityTable]:
    """Every nonempty entity table, as ``_write_dataset`` writes it."""

    return {
        entity: _staging_export_table(frame, entity)
        for entity in frame.entities
        if len(frame.table(entity))
    }


def _staging_export_sources(
    frame: Frame, entity: str
) -> dict[str, pd.Series | np.ndarray]:
    """One entity table's stored columns in order, each the frame's own values.

    The household table's ``household_weight`` comes last, from the frame's
    household weights. Nothing is copied.
    """

    table = frame.table(entity)
    if not table.columns.is_unique:
        raise ValueError(
            f"Staging table {entity!r} repeats a column name; pandas' fixed "
            "format stores each column once."
        )
    sources: dict[str, pd.Series | np.ndarray] = {
        column: table[column] for column in table.columns
    }
    if entity == "household":
        if "household_weight" in sources:
            raise RuntimeError(
                "The staging frame's household table already carries "
                "'household_weight'; the staging H5 stores the frame's "
                "household weights under that name."
            )
        sources["household_weight"] = np.asarray(frame.weights_for("household").values)
    return sources


def _staging_stored_dtype(
    entity: str, column: str, values: pd.Series | np.ndarray
) -> object:
    """The dtype ``put_frame_table`` stores one staging column as.

    Raises ``TypeError`` for a column the row-range write does not store:
    dates and times (which the staging readers refuse as well), complex
    numbers (which no staging column holds), a string column whose missing
    values are ``pd.NA``, and other extension dtypes. pandas refuses masked
    integers, floats and categoricals itself.
    """

    dtype = values.dtype
    if isinstance(dtype, pd.BooleanDtype):
        # materialize_nullable_booleans_for_pytables: NumPy Booleans when no
        # value is missing, otherwise Python Booleans and pd.NA in an object
        # column.
        return np.dtype(object) if bool(values.isna().any()) else np.dtype(np.bool_)
    if isinstance(dtype, pd.StringDtype) and dtype.na_value is not pd.NA:
        # pandas stores any such column as the same pickled array with the
        # value type "str", which the canonical dtype reproduces.
        return CANONICAL_STRING_DTYPE
    if isinstance(dtype, np.dtype) and (
        dtype.kind in "biuf" or dtype == np.dtype(object)
    ):
        return dtype
    raise TypeError(
        f"Staging column {entity}.{column} has dtype {dtype}, which the "
        "row-range staging write does not store: it stores NumPy integer, "
        "float, Boolean and object columns, nullable Booleans and strings with "
        "NaN for missing values."
    )


def _staging_export_table(frame: Frame, entity: str) -> StreamedEntityTable:
    """One entity table for ``write_streamed_nullable_us_h5``.

    Number and Boolean columns are handed over a row range at a time as views
    of the frame's arrays (a complete nullable Boolean column as a converted
    range); string columns and object columns are handed over whole.
    """

    sources = _staging_export_sources(frame, entity)
    columns = tuple(
        (column, _staging_stored_dtype(entity, column, values))
        for column, values in sources.items()
    )
    nullable_boolean_columns = tuple(
        column
        for column, stored in columns
        if isinstance(sources[column].dtype, pd.BooleanDtype)
        and stored == np.dtype(object)
    )

    def row_values(names, start: int, stop: int) -> dict[str, np.ndarray]:
        return {name: _staging_row_range(sources[name], start, stop) for name in names}

    def whole_columns(names) -> dict[str, object]:
        return {name: _staging_whole_column(sources[name]) for name in names}

    table = frame.table(entity)
    return StreamedEntityTable(
        columns=columns,
        index=table.index,
        row_values=row_values,
        whole_columns=whole_columns,
        nullable_boolean_columns=nullable_boolean_columns,
        columns_name=table.columns.name,
    )


def _staging_row_range(
    values: pd.Series | np.ndarray, start: int, stop: int
) -> np.ndarray:
    if isinstance(values, np.ndarray):
        return values[start:stop]
    if isinstance(values.dtype, pd.BooleanDtype):
        return values.array[start:stop].to_numpy(dtype=np.bool_)
    return values.to_numpy()[start:stop]


def _staging_whole_column(values: pd.Series) -> object:
    if isinstance(values.dtype, pd.BooleanDtype):
        # As materialize_nullable_booleans_for_pytables stores a column with
        # missing values.
        bits, missing = nullable_boolean_values_and_mask(values)
        stored = bits.astype(object)
        stored[missing] = pd.NA
        return stored
    if isinstance(values.dtype, pd.StringDtype):
        return values.astype(CANONICAL_STRING_DTYPE)
    return values


def _staging_export_row_bytes(columns) -> int:
    """Bytes per row of the widest number or Boolean array pandas makes from
    ``columns`` (one array per NumPy dtype)."""

    by_dtype: dict[str, int] = {}
    for _, stored in columns:
        if isinstance(stored, np.dtype) and stored.kind in "biuf":
            by_dtype[stored.name] = by_dtype.get(stored.name, 0) + stored.itemsize
    return max(by_dtype.values(), default=0)


def _staging_export_chunk_rows(tables: Mapping[str, StreamedEntityTable]) -> int:
    """Rows per range, so that a range of the widest array holds at most
    ``_STAGING_EXPORT_RANGE_BYTES`` (one row when a row is wider)."""

    widest = max(
        (_staging_export_row_bytes(table.columns) for table in tables.values()),
        default=0,
    )
    return max(1, _STAGING_EXPORT_RANGE_BYTES // max(1, widest))


def _staging_whole_column_bytes(values: pd.Series, stored: object) -> int:
    """Bytes of one column written whole, as Python objects.

    A string column is held as Python strings while it is written and
    checked, whatever its storage in the frame.
    """

    if isinstance(values.dtype, pd.BooleanDtype):
        return 8 * len(values)
    resident = int(values.memory_usage(index=False, deep=True))
    if not isinstance(stored, pd.StringDtype):
        return resident
    present = values.notna()
    characters = int(values[present].str.len().sum())
    as_python = 8 * len(values) + sys.getsizeof("") * int(present.sum()) + characters
    return max(resident, as_python)


def _engine_input_null_audit(
    frame: Frame,
    engine: Any | None = None,
) -> list[dict[str, object]]:
    """Inventory nullable engine inputs for the reviewed-limitations summary.

    Every entry becomes ``reviewed_engine_input_nulls``, which the local
    release fills with the engine default. A declared dataset source input
    (``policyengine_us.spm.DATASET_SOURCE_INPUTS``) may not be defaulted, so a
    null one refuses the staging build instead of entering the register.
    """

    if engine is None:
        from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

        engine = PolicyEngineUSEngine()
    input_names = set(engine.variables())
    entries: list[dict[str, object]] = []
    for entity in frame.entities:
        table = frame.table(entity)
        tag = spine_column(entity)
        for column in sorted(set(table.columns).intersection(input_names)):
            missing = table[column].isna()
            if not missing.any():
                continue
            by_spine: dict[str, int] = {}
            if tag in table:
                by_spine = {
                    str(spine): int((missing & table[tag].eq(spine)).sum())
                    for spine in sorted(map(str, table[tag].dropna().unique()))
                    if int((missing & table[tag].eq(spine)).sum())
                }
            entries.append(
                {
                    "entity": entity,
                    "column": column,
                    "dtype": engine.variable_metadata(column).dtype,
                    "missing_rows": int(missing.sum()),
                    "rows": len(table),
                    "missing_rows_by_spine": by_spine,
                }
            )
    declared = us_declared_dataset_source_inputs(engine)
    refused = [entry for entry in entries if entry["column"] in declared]
    if refused:
        detail = "; ".join(
            f"{entry['entity']}.{entry['column']} ({entry['missing_rows']} null "
            f"rows, by spine {entry['missing_rows_by_spine']})"
            for entry in refused
        )
        raise SystemExit(
            "Declared dataset source input(s) carry nulls and may not enter "
            "reviewed_engine_input_nulls: policyengine_us.spm says the "
            "declaration 'does not permit synthesizing a default value when "
            f"data are absent'. {detail}"
        )
    return entries


def _preflight_staging_export(
    frame: Frame,
    *,
    max_peak_bytes: int = DEFAULT_STAGING_EXPORT_PEAK_LIMIT_BYTES,
) -> int:
    """Estimate the staging write's peak memory; refuse it above ``max_peak_bytes``.

    The estimate is the frame's resident bytes plus what ``_write_dataset``
    holds on top of it (tracker task 2.5 · 3): two row ranges of the widest
    number or Boolean array (writing holds one; checking the file holds a
    stored range and the frame's range it is compared with),
    ``_STAGING_EXPORT_WHOLE_COLUMN_COPIES`` copies of the largest column
    written whole (one string column, or a table's object columns together),
    and a fixed allowance, which also covers a third range that a table whose
    widest array is one column holds briefly. A column type the write does
    not store is refused here, before the write starts.
    """

    if type(max_peak_bytes) is not int or max_peak_bytes <= 0:
        raise ValueError("max_peak_bytes must be a positive integer.")
    resident = sum(
        int(frame.table(entity).memory_usage(index=True, deep=True).sum())
        for entity in frame.entities
    )
    resident += sum(
        frame.weights_for(entity).values.nbytes for entity in frame.weighted_entities
    )
    resident += int(frame.strata.memory_usage(index=True, deep=True))
    tables = _staging_export_tables(frame)
    chunk_rows = _staging_export_chunk_rows(tables)
    range_bytes = 0
    whole_column_bytes = 0
    for entity, table in tables.items():
        range_bytes = max(
            range_bytes,
            min(chunk_rows, len(table.index))
            * _staging_export_row_bytes(table.columns),
        )
        sources = _staging_export_sources(frame, entity)
        object_bytes = 0
        for column, stored in table.columns:
            if isinstance(stored, pd.StringDtype):
                whole_column_bytes = max(
                    whole_column_bytes,
                    _staging_whole_column_bytes(sources[column], stored),
                )
            elif stored == np.dtype(object):
                object_bytes += _staging_whole_column_bytes(sources[column], stored)
        whole_column_bytes = max(whole_column_bytes, object_bytes)
    estimate = int(
        resident
        + 2 * range_bytes
        + _STAGING_EXPORT_WHOLE_COLUMN_COPIES * whole_column_bytes
        + _STAGING_EXPORT_FIXED_OVERHEAD_BYTES
    )
    if estimate > max_peak_bytes:
        raise MemoryError(
            "Nullable ACS staging export is estimated to require "
            f"{estimate / 1_000_000_000:.2f} GB, above the "
            f"{max_peak_bytes / 1_000_000_000:.2f} GB limit."
        )
    return estimate


def _row_counts(frame: Frame) -> dict[str, int]:
    return {entity: frame.n(entity) for entity in frame.entities}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _open_unit_interval(value: str) -> float:
    parsed = float(value)
    if not 0.0 < parsed < 1.0:
        raise argparse.ArgumentTypeError("must be strictly between 0 and 1")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
