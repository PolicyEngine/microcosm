"""Materialize, calibrate, finalize, and package the US ACS local-area release.

The committed successor of the Build L runtime chain
(`national_combined_calibrate.py` + `materialize_admin.py` +
`finalize_artifact.py` + `package_release.py`), so a lineage refresh is one
command instead of a hand-carried script directory. Input: the multispine
staging H5 from ``tools/build_us_acs_multispine_base.py`` (donor spine +
ACS 2024 1-year spine, nullable, simulation-ready except calibration).

Stages (``--stage all`` runs materialize -> calibrate -> qa -> finalize ->
package; each is separately resumable):

  materialize : compile the administrative surface from the Ledger feed
                exactly like the production path
                (``compile_us_fiscal_target_registry`` -> RI Medicaid
                substitution -> state {usda_snap, cms_medicaid[enrollment],
                irs_soi} and, with the default ``age`` family, the Census
                Vintage 2025 state age groups for July 1, 2024
                (microcosm#1528); ``--soi-mode state`` by default -- Build O's
                state-geography SOI contract -- with ``full`` and
                ``state_cd`` (district SOI rows, one vintage per state
                concept) as explicit opt-ins), refuse a staging run that
                records no passing ACS local immigration stage
                (microcosm#1020), no passing native ACS work/disability
                stage (microcosm#1021), no passing ACS local income
                transfer or no passing ACS local SSI disability-criteria
                stage (microcosm#1022), seed ACS-row SNAP/TANF take-up on
                the full staging frame (microcosm#1019; the SNAP draw is a
                first value, for the SNAP pre-pass below) and fill the ACS
                rows' discretionary ABAWD exemption (a cap-based
                upper-bound proxy), housing-assistance receipt, Medicare
                take-up and Head Start take-up without the engine (native
                VEH is recorded as vehicle availability only)
                (microcosm#1022; the consumer export re-derives the same
                values), assign the
                ACS rows' SSI and Medicaid take-up after a
                household-batched engine pre-pass over the drawn rung's
                ACS households (microcosm#1022), their ACA take-up after
                one more (microcosm#1720), and their SNAP take-up with the
                national state stage, per-state recalibrated to the FNS
                households the donor rows leave, after one more
                (``--donor-snap-take-up`` gives the donor's liquid-asset
                factors; microcosm#1712 part B) (the consumer export
                applies each recorded assignment), run the
                household-chunked
                engine pass under the nullable-artifact contract (input-schema
                projection + reviewed-null fill), add the population
                marginals (state and congressional district, and county when
                ``--geographies`` names it: each state at the sum of its
                Census Vintage 2025 age groups, with or without ``age``, each
                district at the sum of its ACS age bands nested in them
                (microcosm#2036), and each county at the PUMA ladder's share
                of its state; decision 4 of microcosm#1760), assign the CD
                holdout, and write the lean checkpoint: a structure-only H5,
                target_registry.json, a sparse (targets x households) float32
                CSR target matrix row-aligned with it (target_matrix.npz) and
                target_roles.json. ``--sample-fraction`` draws a development
                rung.
                Heavy stage; a crash in calibrate never re-runs the microsim.
  calibrate   : epoch-batched warm-start calibrate on the checkpoint's
                training targets (adam, mass conserved, hard weight-ratio cap,
                optional L2 penalty --l2-lambda of form --l2-basis under
                --mass-parametrization; resumable with --resume; each
                target's loss weighted with the national release's formula
                under the ACS local row mapping, by
                ``microcosm.build.us_runtime.target_loss_weights``, with
                ``--target-family-loss-multiplier``), score the held-out
                district targets against the pro-rata baseline, record ESS
                over rows and distinct households, and write the calibrated
                weights onto a copy of the staging H5.
  qa          : chunked engine probe of the calibrated artifact recording
                per-spine SSI incidence and intensity (the microcosm#403
                signature, measured rather than assumed) and an
                informational December-eligible SNAP take-up snapshot
                (unit- and person-weighted; not the FNS fiscal-year
                participation rate).
  finalize    : release-style gate report (PUMA-ladder gate, calibration
                gate, district ESS collapse gate -- report-only unless
                ``--district-ess-gate-blocking`` --, both ESI employer-premium
                gates on the calibrated artifact (microcosm#454),
                spine-composition evidence) + the reviewed-limitations
                register for this lineage (inherited #507 SSI aged-band
                collapse, #393 miscellaneous-income defect, CD marginal
                vintage, ESS concentration, sparse-selection donor, mixed
                sub-PUMA coverage), grade the reviewed default fills both
                engine passes applied against their means-tested consumer
                register (microcosm#1022,
                ``acs_local_reviewed_fill_consumers.yaml``), and flip the
                summary simulation-ready.
  package     : refuse a calibrated H5 that stores a model input the
                installed policyengine-us does not define (microcosm#1026;
                ``microcosm.data.stored_inputs``) or on which that engine's
                SPM measurement would refuse a unit with no classified adult
                (microcosm#1263;
                ``microcosm.build.us_runtime.spm_measurement_gate``), or that
                lacks complete occupation, industry and worked-last-year
                inputs on any person (microcosm#719), refuse ACS persons
                made SSI-criteria-positive while the run records no SSI
                take-up handling for ACS rows (the SSI take-up release
                block, microcosm#1022), re-grade the packaged fill manifests
                against the reviewed-fill consumer register (microcosm#1022),
                then
                assemble releases/microcosm-us-2024-local/, a build of the
                US local-area release in the build-folder layout
                (microcosm#1570): the non-default local-area manifest shape
                (dataset_role ``non_default_local_area``, namespace
                ``buildo_acs_local``, donor identity chain, the one-command
                refresh recipe), both manifests naming the release and the
                build (``populace-us-2024-buildo-acs-local-<sha>-<timestamp>``),
                the dataset ``microcosm_us_2024_acs_local.h5``, no revision
                on any artifact, + sha256sums. Publication stays a separate
                reviewed step: the printed ``microcosm-publish-release-build``
                command publishes the build through the emitter without
                making it current, and the promotion command makes it the
                release's current build; this tool never uploads.

Telemetry: after parsing its arguments the tool starts the emitter
(``microcosm.build.program_telemetry``, pipeline ``us_acs_local_release``),
records each stage it runs and then completion, or failure with the error.
The event that ends each stage carries the stage's memory footprint and CPU
time over the tool's process tree (``microcosm.build.stage_resource_use``),
which the checkpoint's ``stage_resource_use.json`` keeps until ``package``
writes them to both manifests.
With ``MICROCOSM_TELEMETRY_REQUIRED=1``, which the Modal stage runner sets, an
emitter that cannot be used stops the tool before any stage. The runner also
names the telemetry run (``MICROCOSM_TELEMETRY_RUN_ID``); run by hand, the tool
makes its own attempt ID.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    # The one thread setting, MICROCOSM_THREADS, fills the OpenMP, BLAS,
    # numexpr and joblib thread variables, and the libraries read those when
    # they load, so this comes before numpy
    # (tools/us_build_thread_environment.py). Without the setting nothing is
    # set here; the release tool, imported later, fills what is still unset
    # with its own default, as before. This runs only for the command: tests
    # import this file. The helper is loaded from this file's folder, which is
    # not on the import path under ``python -m`` or ``python -P``. E402 is
    # ignored for this file in pyproject for this block.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from us_build_thread_environment import (
        apply_resource_options,
        release_default_thread_count,
        set_build_thread_environment,
    )

    del sys.path[0]
    # --memory-budget and --max-cores reach MICROCOSM_MEMORY_BUDGET and
    # MICROCOSM_MAX_CORES first, so every thread count, and every child
    # process, is held to them (tracker task 1.8 · 1). Under a cap that binds,
    # this start-up fills the release default, held to the cap, rather than
    # the cap itself: the release tool this command imports later fills only
    # what is still unset, so filling the cap here would keep the libraries it
    # loads above the release default.
    apply_resource_options(sys.argv[1:])
    set_build_thread_environment(capped_default_count=release_default_thread_count())

import argparse
import dataclasses
import functools
import gc
import hashlib
import itertools
import json
import math
import os
import pickle
import resource
import shlex
import shutil
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from microcosm.build import host_resources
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
from microcosm.build.gate_battery import EvidenceContext, ReducedBuild
from microcosm.build.gates import GateResult
from microcosm.build.pool_planner import (
    LOCAL_AREA_STAGES,
    PooledStagePlan,
    PoolPlanError,
    requested_workers,
)
from microcosm.build.program_telemetry import program_telemetry
from microcosm.build.resource_plan import (
    BatchSize,
    HouseholdLimit,
    InvocationPlans,
    SampleSize,
    invocation_plans,
    read_invocation_plans,
    resource_plan,
)
from microcosm.build.stage_cost_model import (
    StageCostModel,
    StageCostModelError,
    load_stage_cost_model,
)
from microcosm.build.stage_resource_use import (
    StageResourceFile,
    stage_resource_use_block,
)
from microcosm.build.us_runtime import target_loss_weights as loss_weighting
from microcosm.build.us_runtime.acs_inputs import acs_self_employment_identity_gate
from microcosm.build.us_runtime.acs_local_aca_take_up import (
    ACS_LOCAL_ACA_TAKE_UP_COLUMN,
    ACS_LOCAL_ACA_TAKE_UP_COLUMNS,
    ACS_LOCAL_ACA_TAKE_UP_GATE_NAME,
    ACS_LOCAL_ACA_TAKE_UP_ISSUE,
    ACS_LOCAL_ACA_TAKE_UP_METHOD,
    ACS_LOCAL_ACA_UNSUBSIDIZED_TAKE_UP_COLUMN,
    acs_local_aca_take_up_assignment,
    acs_local_aca_take_up_reads,
    acs_local_aca_take_up_signal_gate,
    with_acs_local_aca_take_up,
    with_recorded_acs_local_aca_take_up,
)
from microcosm.build.us_runtime.acs_local_auto_loans import (
    ACS_LOCAL_AUTO_LOANS_COLUMNS,
    ACS_LOCAL_AUTO_LOANS_ISSUE,
)
from microcosm.build.us_runtime.acs_local_coverage_anchors import (
    ACS_LOCAL_COVERAGE_ANCHOR_COLUMNS,
)
from microcosm.build.us_runtime.acs_local_dependent_income import (
    ACS_LOCAL_DEPENDENT_INCOME_COLUMNS,
    ACS_LOCAL_DEPENDENT_INCOME_KEY,
    acs_local_dependent_income_record_failures,
)
from microcosm.build.us_runtime.acs_local_esi_premiums import (
    ACS_LOCAL_ESI_PREMIUM_GATE_HOUSEHOLD_COLUMNS,
    ACS_LOCAL_ESI_PREMIUM_GATE_PERSON_COLUMNS,
    acs_local_esi_premium_anchor_gate,
    acs_local_esi_premium_gate_payload,
    acs_local_esi_premium_signal_gate,
)
from microcosm.build.us_runtime.acs_local_farm_rent_holders import (
    ACS_LOCAL_FARM_RENT_HOLDERS_KEY,
    acs_local_farm_rent_holders_record_failures,
)
from microcosm.build.us_runtime.acs_local_hours import acs_local_hours_signal_gate
from microcosm.build.us_runtime.acs_local_immigration import (
    ACS_LOCAL_IMMIGRATION_COLUMNS,
    ACS_LOCAL_IMMIGRATION_GATE_NAME,
    ACS_LOCAL_IMMIGRATION_ISSUE,
    acs_local_immigration_receipt_failures,
    acs_local_immigration_signal_gate,
)
from microcosm.build.us_runtime.acs_local_income import (
    ACS_LOCAL_INCOME_DONOR_CHANNEL,
    ACS_LOCAL_INCOME_SHARED_RETIREMENT_COMPONENTS,
    ACS_LOCAL_INCOME_TRANSFER_COLUMNS,
    ACS_LOCAL_INCOME_TRANSFER_GATE_NAME,
    ACS_LOCAL_INCOME_TRANSFER_ISSUE,
    ACS_LOCAL_INCOME_TRANSFER_METHOD,
    acs_local_income_transfer_signal_gate,
)
from microcosm.build.us_runtime.acs_local_overtime import (
    ACS_LOCAL_OVERTIME_COLUMNS,
    ACS_LOCAL_OVERTIME_ISSUE,
)
from microcosm.build.us_runtime.acs_local_receipt_anchors import (
    ACS_LOCAL_RECEIPT_ANCHOR_GATE_NAME,
    ACS_LOCAL_RECEIPT_ANCHOR_ISSUE,
    ACS_LOCAL_RECEIPT_ANCHOR_METHOD,
    acs_local_receipt_anchor_signal_gate,
)
from microcosm.build.us_runtime.acs_local_reviewed_fill_consumers import (
    ACS_LOCAL_REVIEWED_FILL_CONSUMER_GATE_NAME,
    ACS_LOCAL_REVIEWED_FILL_CONSUMERS_ISSUE,
    acs_local_reviewed_fill_consumer_gate,
    load_reviewed_fill_consumer_register,
    reviewed_fill_register_summary,
)
from microcosm.build.us_runtime.acs_local_se_health_premiums import (
    ACS_LOCAL_SE_HEALTH_PREMIUM_COLUMNS,
    ACS_LOCAL_SE_HEALTH_PREMIUMS_ISSUE,
)
from microcosm.build.us_runtime.acs_local_snap_take_up import (
    ACS_LOCAL_SNAP_TAKE_UP_COLUMN,
    ACS_LOCAL_SNAP_TAKE_UP_GATE_NAME,
    ACS_LOCAL_SNAP_TAKE_UP_ISSUE,
    ACS_LOCAL_SNAP_TAKE_UP_METHOD,
    acs_local_snap_take_up_assignment,
    acs_local_snap_take_up_signal_gate,
    with_acs_local_snap_take_up,
    with_recorded_acs_local_snap_take_up,
)
from microcosm.build.us_runtime.acs_local_spm_units import (
    ACS_LOCAL_SPM_UNIT_GATE_NAME,
    ACS_LOCAL_SPM_UNIT_ISSUE,
    ACS_LOCAL_SPM_UNIT_METHOD,
    acs_local_spm_unit_signal_gate,
)
from microcosm.build.us_runtime.acs_local_ssi_disability import (
    ACS_LOCAL_SSI_DISABILITY_COLUMN,
    ACS_LOCAL_SSI_DISABILITY_GATE_NAME,
    ACS_LOCAL_SSI_DISABILITY_ISSUE,
    ACS_LOCAL_SSI_DISABILITY_METHOD,
    acs_local_ssi_disability_signal_gate,
)
from microcosm.build.us_runtime.acs_local_ssi_medicaid_take_up import (
    ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS,
    ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME,
    ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE,
    ACS_LOCAL_SSI_MEDICAID_TAKE_UP_METHOD,
    ACS_LOCAL_SSI_MEDICAID_TAKE_UP_READS,
    acs_local_ssi_medicaid_take_up_assignment,
    acs_local_ssi_medicaid_take_up_signal_gate,
    with_acs_local_ssi_medicaid_take_up,
    with_recorded_acs_local_ssi_medicaid_take_up,
)
from microcosm.build.us_runtime.acs_local_status_inputs import (
    ACS_LOCAL_STATUS_INPUTS_COLUMNS,
    ACS_LOCAL_STATUS_INPUTS_ISSUE,
)
from microcosm.build.us_runtime.acs_local_take_up import (
    ACS_LOCAL_EITC_TAKE_UP_ISSUE,
    ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS,
    ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE,
    ACS_LOCAL_TAKE_UP_COLUMNS,
    ACS_LOCAL_TAKE_UP_GATE_NAME,
    ACS_VEHICLES_AVAILABLE_RECEIPT,
    US_EITC_TAKE_UP_OUTPUT_COLUMN,
    acs_local_take_up_signal_gate,
    with_acs_local_take_up_inputs,
)
from microcosm.build.us_runtime.acs_local_tips import (
    ACS_LOCAL_TIPS_COLUMNS,
    ACS_LOCAL_TIPS_ISSUE,
)
from microcosm.build.us_runtime.acs_local_vehicles_head_start import (
    US_HEAD_START_TAKE_UP_COLUMN,
    US_VEHICLES_OWNED_COLUMN,
    US_VEHICLES_VALUE_COLUMN,
)
from microcosm.build.us_runtime.acs_local_voluntary_filing import (
    ACS_LOCAL_VOLUNTARY_FILING_COLUMN,
    ACS_LOCAL_VOLUNTARY_FILING_ISSUE,
)
from microcosm.build.us_runtime.acs_local_weeks_deferrals import (
    ACS_LOCAL_WEEKS_DEFERRALS_COLUMNS,
    ACS_LOCAL_WEEKS_DEFERRALS_ISSUE,
)
from microcosm.build.us_runtime.acs_local_wic_take_up import (
    ACS_LOCAL_WIC_TAKE_UP_ISSUE,
    US_WIC_TAKE_UP_COLUMN,
)
from microcosm.build.us_runtime.acs_local_work_disability import (
    ACS_LOCAL_DISABILITY_COLUMNS,
    ACS_LOCAL_WORK_DISABILITY_GATE_NAME,
    ACS_LOCAL_WORK_DISABILITY_ISSUE,
    ACS_NATIVE_PROVENANCE,
    WEEKS_WORKED_INPUT_CHANGE,
    acs_local_work_disability_signal_gate,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import (
    ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS,
)
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.battery_bindings import (
    us_declared_thresholds,
    us_part_manifest,
)
from microcosm.build.us_runtime.esi_premiums import (
    US_ESI_PREMIUMS_OUTPUT_COLUMNS,
    refuse_us_esi_premium_nulls,
)
from microcosm.build.us_runtime.hours_worked import (
    US_HOURS_WORKED_POOL_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.household_batch_files import (
    HouseholdBatchFileError,
    HouseholdBatchFiles,
    new_household_batch_directory,
    remove_household_batch_directory,
    remove_leftover_batch_directories,
)
from microcosm.build.us_runtime.household_batches import (
    INPUT_PASS_POPULATION_AGGREGATE_REMEDY,
    assert_group_entities_nest_in_households,
    assert_medicaid_claiming_tax_units_local,
    automatic_gc_suspended,
    checked_batch_engine,
    household_batch_plan,
    household_position_batches,
    select_households_by_position,
)
from microcosm.build.us_runtime.input_run_pool import (
    ACA_SOURCE_INPUT_RUN,
    DECEMBER_SSI_RUN,
    INPUT_RUN_LABELS,
    MEDICAID_ELIGIBILITY_RUN,
    SNAP_ELIGIBILITY_RUN,
    InputRunUnit,
)
from microcosm.build.us_runtime.local_engine import checked_core
from microcosm.build.us_runtime.medicare_take_up import (
    US_MEDICARE_TAKE_UP_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.org_wages import (
    US_ORG_OCCUPATION_AND_WORK_EXPERIENCE_OUTPUT_COLUMNS,
    require_us_occupation_and_work_experience_inputs,
)
from microcosm.build.us_runtime.retired_stored_inputs import (
    LIVE_WIC_INPUT,
    RETIRED_PART_B_INPUT,
    RETIRED_WIC_INPUT,
)
from microcosm.build.us_runtime.snap_caseload_composition_holdout import (
    SNAP_CASELOAD_COMPOSITION_HOLDOUT_VARIABLES,
    SNAP_SATURATION_THRESHOLD,
    snap_caseload_composition_holdout_payload,
    snap_caseload_composition_holdout_unavailable,
)
from microcosm.build.us_runtime.snap_discretionary_exemption import (
    US_SNAP_DISCRETIONARY_EXEMPTION_OUTPUT_COLUMN,
)
from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SNAP_FILL_LIQUID_ASSET_COLUMNS,
    SNAP_FILL_NULL_AS_DEFAULT_COLUMNS,
    SNAP_FILL_PERSON_INPUT_COLUMNS,
    SnapFillAssetPropensity,
    snap_fill_asset_propensity_from_record,
)
from microcosm.build.us_runtime.ssi_disability_criteria import (
    SIPP_2023_SSI_DISABILITY_DONOR_SHA256,
)
from microcosm.build.us_runtime.take_up_engine_view import take_up_engine_view
from microcosm.calibrate import StoredTargetRows
from microcosm.calibrate.target_rows import household_values
from microcosm.data import build_checks
from microcosm.data.build_folder_manifests import (
    publication_commands,
    rewrite_release_dir,
)
from microcosm.data.contract import (
    US_EVIDENCE_RELEASE_ID,
    US_LOCAL_AREA_SPM_MEASUREMENT_STAGE,
    US_LOCAL_AREA_STORED_INPUTS_STAGE,
    US_LOCAL_RELEASE_ID,
    US_NATIONAL_RELEASE_ID,
    US_RELEASE_DATASET_FILES,
    US_SPM_MEASUREMENT_EVIDENCE_KEY,
    US_STORED_INPUTS_EVIDENCE_KEY,
    us_engine_scopes_spm_universe,
)
from microcosm.data.us_engine_variables import (
    ACA_PRICE_RESPONSE_INPUTS,
    SOI_FILER_INPUTS,
    SOI_FILER_VARIABLE,
    require_soi_filer_inputs,
)
from microcosm.frame.adapters.engine_release import (
    collect_batch_garbage,
    collect_pass_garbage,
)

if TYPE_CHECKING:
    from types import ModuleType

    from microcosm.build.us_runtime.h5_io import LegacyCalibratedUSH5Households
    from microcosm.build.us_runtime.local_materialize_pool import (
        LocalMaterializeChunkResult,
    )
    from microcosm.build.worker_pool import WorkerPoolSettings
    from microcosm.calibrate.registry import TargetSpec
    from microcosm.frame import Frame

_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
if str(_TOOLS_DIR) not in sys.path:
    # The chunked materializer reuses the production target-frame seam from
    # the sibling release tool rather than forking it.
    sys.path.insert(0, str(_TOOLS_DIR))

import us_acs_local_cd_surface as cd_surface  # noqa: E402 - needs tools/ on sys.path
import us_acs_local_county_surface as county_surface  # noqa: E402

PERIOD = 2024
RELEASE_NAMESPACE = "buildo_acs_local"
#: Every build's ID starts with this; the build is published into a folder of
#: the US local-area release, ``US_LOCAL_RELEASE_ID`` (microcosm#1570).
RELEASE_ID_PREFIX = "populace-us-2024-buildo-acs-local"
#: The dataset file a build of the local-area release declares, and its key.
ARTIFACT_FILENAME = US_RELEASE_DATASET_FILES[US_LOCAL_RELEASE_ID]
ARTIFACT_NAME = Path(ARTIFACT_FILENAME).stem
HF_REPO_ID = "policyengine/populace-us"
#: The release directory the package stage writes under ``--out``.
RELEASE_DIR_PARTS = ("releases", US_LOCAL_RELEASE_ID)
LEGACY_STAGING_REFRESH_RECIPE = (
    "uv run tools/build_us_acs_multispine_base.py "
    "--base-h5 <next-certified-release>.h5 "
    "--donor-release-manifest <release_manifest.json> "
    "--out-h5 <run>/acs_multispine_staging.h5 "
    "--inputs-dir <acs-archive-cache> "
    "--puma-ladder build/us/us_puma_ladder_2020.npz"
)

#: ``--soi-mode`` values for the state-level ``irs_soi`` surface.
#:
#: ``state`` (the default; Max's ruling of 2026-09-22) is the SOI contract every
#: earlier ACS local-area release was calibrated to, Build O's and Build P's:
#: every ``irs_soi`` spec at state geography whose Ledger record set is not a
#: congressional-district file -- on the pinned feed, the three TY2022 Historic
#: Table 2 state tables (broad totals, AGI bands, EITC by qualifying
#: children). Build O selected it as ``full`` with congressional-district
#: targets switched off (``include_congressional_district_targets=False`` at
#: microcosm@77e2061); commit b7922b089 removed that switch, so no mode
#: reproduced it until this one.
#:
#: ``full`` (explicit opt-in) keeps every state-bearing spec, including the
#: congressional-district file; its district rows nest in the Historic Table 2
#: state row, as in ``state_cd`` (the parent of a district row is that row on
#: every surface, microcosm#1760).
#:
#: There is no ``totals`` mode (microcosm#1994). It kept the specs whose
#: ``target_role`` is not ``soi_fiscal_distribution``, and on the pinned feed
#: those were only the SOI premium tax credit rows, which the CMS 2024 ACA
#: rows supersede (microcosm#1720), so it kept no SOI row.
#:
#: ``state_cd`` (explicit opt-in) binds the congressional-district file's
#: district rows on top of ``state``, keeping one vintage per state concept:
#: Historic Table 2 gives a state concept's level, the district file only
#: each district's share of it (the compile nests them,
#: ``target_nesting.nest_soi_levels``).
#: A hash-assigned block of its district targets is held out of calibration
#: and scored against a pro-rata baseline. The target matrix is sparse in
#: every mode. docs/us-acs-local-soi-target-surface.md has the surfaces.
SOI_MODE_STATE = "state"
SOI_MODE_FULL = "full"
SOI_MODE_STATE_CD = "state_cd"
SOI_MODE_STATE_COUNTY = county_surface.SOI_MODE
SOI_MODES = (
    SOI_MODE_STATE,
    SOI_MODE_FULL,
    SOI_MODE_STATE_CD,
    SOI_MODE_STATE_COUNTY,
)
DEFAULT_SOI_MODE = SOI_MODE_STATE
#: Ledger record-set specs from a congressional-district file start with this;
#: ``state`` mode excludes them, which is what Build O's switch did.
CONGRESSIONAL_DISTRICT_RECORD_SET_SPEC_PREFIX = "irs_soi.congressional_district_"

#: The ``--families`` member that binds the Census Vintage 2025 state age
#: groups (microcosm#1528): single years 0 to 5, then 6 to 11, 12 to 17, 18 to
#: 24, ten-year groups to 64, 65 to 74, and 75 and over, in every state and DC
#: at July 1, 2024; in ``full`` and ``state_cd`` it also turns on the ACS
#: district age bands (``FAMILY_OF_CLAUSE``, microcosm#1731). Each state's
#: population target is the same estimates' state total, and each of its
#: districts' is the sum of the district's ACS age bands nested in those groups,
#: with or without the family (decision 4 of microcosm#1760, microcosm#2036),
#: so a state's age groups, its total and its districts agree.
AGE_FAMILY = "age"
#: The ``--families`` member that binds the CMS 2024 Marketplace open
#: enrollment APTC recipients of each state and DC (microcosm#1994): the
#: counts the ACS ACA take-up stage aims at before the solve
#: (:func:`acs_local_aca_take_up_targets`), so the solve targets them too,
#: also where the stage misses one.
ACA_FAMILY = "aca"
#: The ``--families`` member that binds SSA's state rows of SSI recipients and
#: federal SSI payments (microcosm#1973). Not in the default: a run asks for
#: it, as the County Files runbook does.
SSA_FAMILY = "ssa"
DEFAULT_FAMILIES = f"snap,medicaid,soi,{AGE_FAMILY},{ACA_FAMILY}"
#: The families every build used before microcosm#1528 added ``age``: the
#: parser default from microcosm#528 until then. A record that names no
#: families was built with these.
LEGACY_FAMILIES = "snap,medicaid,soi"
STATE_AGE_STATE_COUNT = 51
STATE_AGE_GROUPS_PER_STATE = 15
#: The ``source`` of the population targets of a run before the compile made
#: them (microcosm#1528 receipts): the PUMA ladder's 2020 counts.
LADDER_POPULATION_SOURCE = "US Census Bureau 2020 PUMA population ladder"
#: What the ``district_source`` of a run between decision 4 of microcosm#1760
#: and microcosm#2036 says: its district rows were the PUMA ladder's shares of
#: the state's Census estimate.
LADDER_DISTRICT_SHARE_SOURCE = "PUMA ladder district share"

#: The kernel's ``l2_basis`` and ``mass_parametrization`` values
#: (``microcosm.calibrate.L2_BASES`` / ``MASS_PARAMETRIZATIONS``), spelled here
#: so parsing arguments never imports torch; a test pins them equal.
L2_BASIS_CHOICES = ("chi_square", "record")
MASS_PARAMETRIZATION_CHOICES = ("projection", "softmax")
#: The kernel's ``l2_anchor`` presets (``microcosm.calibrate.calibrate``): the
#: weights the ``--l2-lambda`` penalty pulls toward. ``initial`` is each
#: record's own starting weight and what every solve has used; ``uniform`` is
#: the mean starting weight. With ``--l2-anchor-weights`` the anchor is the
#: vector in that file and ``--l2-anchor`` names it (microcosm#1729).
L2_ANCHOR_INITIAL = "initial"
L2_ANCHOR_PRESETS = (L2_ANCHOR_INITIAL, "uniform")
#: What ``--max-weight-ratio`` multiplies for each household (microcosm#1729):
#: the declared reference of the weight bound. ``own`` is the household's own
#: starting weight, the bound every solve has used. The others are shared
#: weights (``microcosm.calibrate.weight_bound.weight_bound_reference``): the
#: mean starting weight, or the mean starting weight of the household's state
#: or district, so that a donor row, which starts about 27 times heavier than
#: an ACS row, gets no larger a bound than the ACS rows beside it.
WEIGHT_BOUND_OWN = "own"
#: Reference name -> (shared reference kind, household column of its groups).
WEIGHT_BOUND_REFERENCES = {
    WEIGHT_BOUND_OWN: ("own", None),
    "mean": ("mean", None),
    "state_mean": ("group_mean", "state_fips"),
    "district_mean": ("group_mean", "congressional_district_geoid"),
}
#: The penalty settings every solve had before they were options: a solver
#: stamp or summary that lacks them was solved with these.
HISTORICAL_PENALTY = {
    "l2_lambda": 0.0,
    "l2_basis": "record",
    "mass_parametrization": "projection",
}


def _require_soi_mode(soi_mode: str) -> str:
    if soi_mode not in SOI_MODES:
        raise ValueError(
            f"soi_mode must be one of {SOI_MODES}, got {soi_mode!r}; an "
            "unrecognised mode must never fall through to either surface."
        )
    return soi_mode


def release_refresh_recipe(
    soi_mode: str,
    cd_holdout_fraction: float | None = None,
    penalty: dict | None = None,
    target_family_loss_multipliers: dict | None = None,
    families: str | list[str] | tuple[str, ...] | None = None,
) -> str:
    """The one-command release refresh, pinned to the SOI surface it built.

    The recipe names ``--soi-mode`` explicitly so re-running it reproduces
    the recorded surface even if the parser default changes again, and, for
    every ``state_cd`` build, ``--cd-holdout-fraction`` at the recorded value
    (0 included, full precision), since ``state_cd`` otherwise defaults to a
    10% holdout. It names ``--l2-lambda``, ``--l2-basis`` and
    ``--mass-parametrization`` at the recorded ``penalty`` (a legacy summary
    that records none reads as the historical solve) for the same reason: the
    recipe rebuilds the recorded solve even after a default changes. Each
    recorded target family loss multiplier is one
    ``--target-family-loss-multiplier`` (none by default, as recorded). It
    names ``--families`` at the recorded target families too, since
    microcosm#1528 added ``age`` to the default: a record that names none reads
    as ``LEGACY_FAMILIES``, the only default before then.
    """

    _require_soi_mode(soi_mode)
    if families is None:
        families = LEGACY_FAMILIES
    if not isinstance(families, str):
        families = ",".join(families)
    holdout = (
        f"--cd-holdout-fraction {float(cd_holdout_fraction)!r} "
        if soi_mode == SOI_MODE_STATE_CD and cd_holdout_fraction is not None
        else ""
    )
    flags = {
        "l2_lambda": "--l2-lambda",
        "l2_basis": "--l2-basis",
        "mass_parametrization": "--mass-parametrization",
    }
    recorded = {
        key: HISTORICAL_PENALTY[key]
        if (penalty or {}).get(key) is None
        else (penalty or {})[key]
        for key in flags
    }
    solve = "".join(
        f"{flag} {float(recorded[key])!r} "
        if key == "l2_lambda"
        else f"{flag} {recorded[key]} "
        for key, flag in flags.items()
    )
    solve += "".join(
        f"--target-family-loss-multiplier {family}={float(multiplier)!r} "
        for family, multiplier in sorted((target_family_loss_multipliers or {}).items())
    )
    return (
        "uv run tools/build_us_acs_local_release.py --stage all "
        "--staging-h5 <run>/acs_multispine_staging.h5 "
        f"--feed <ledger-facts.jsonl> --feed-sha256 {_main_feed_pin()} "
        "--donor-snap-take-up <us_snap_state_take_up.json> "
        f"--families {shlex.quote(families)} "
        f"--soi-mode {soi_mode} "
        f"{holdout}"
        f"{solve}"
        "--ladder build/us/us_puma_ladder_2020.npz "
        "--checkpoint-dir <run>/checkpoints "
        "--out-h5 <run>/populace_us_2024_acs_local.h5 "
        "--out <run>/release"
    )


#: The staging summary's ``orchestration.location_rule`` value that marks a
#: ``block_v1`` staging run (``tools/_legacy/build_us_acs_multispine_base.py
#: --location-rule block_v1``). A summary without the key is a legacy run.
BLOCK_V1_LOCATION_RULE = "block_v1"


def staging_location_rule(staging_summary: dict) -> str:
    """The household location rule the staging run recorded (default legacy)."""

    orchestration = staging_summary.get("orchestration")
    if not isinstance(orchestration, dict):
        return "legacy"
    return str(orchestration.get("location_rule", "legacy"))


def staging_household_location(staging_summary: dict) -> dict | None:
    """The ``block_v1`` location record, or ``None`` for a legacy staging run.

    A summary that says ``block_v1`` but lacks the record (or its block-ladder
    path and sha) is refused: finalize could not re-run the block gate.
    """

    rule = staging_location_rule(staging_summary)
    if rule == "legacy":
        return None
    if rule != BLOCK_V1_LOCATION_RULE:
        raise SystemExit(
            f"The staging summary records an unknown location_rule {rule!r}."
        )
    record = staging_summary.get("household_location")
    ladder = record.get("block_ladder") if isinstance(record, dict) else None
    if (
        not isinstance(record, dict)
        or not isinstance(ladder, dict)
        or not ladder.get("sha256")
        or not record.get("block_ladder_path")
    ):
        raise SystemExit(
            "The staging summary records location_rule block_v1 but no "
            "household_location block-ladder path and sha256; re-run staging "
            "with the current builder."
        )
    return record


def staging_refresh_recipe(staging_summary: dict) -> str:
    """Replay the recorded staging mix, hours completion and location rule."""

    orchestration = staging_summary.get("orchestration") or {}
    recipe = LEGACY_STAGING_REFRESH_RECIPE
    for key in (
        "acs_share",
        "seed",
        "geography_seed",
        "chunksize",
        "n_estimators",
        "max_targets_per_fit",
        "donor_channel",
    ):
        if orchestration.get(key) is not None:
            recipe += (
                f" --{key.replace('_', '-')} {shlex.quote(str(orchestration[key]))}"
            )
    provenance = orchestration.get("provenance") or {}
    hours = provenance.get("hours_modeled_completion")
    if hours is not None:
        recipe += f" --hours-under15-policy {shlex.quote(hours['policy'])}"
    # Without these flags a refresh would drop the rules and say nothing.
    rules = staging_summary.get("acs_family_rules") or {}
    if rules.get("student_rule"):
        recipe += " --acs-student-rule"
    if rules.get("own_children_from_relationship"):
        recipe += " --acs-own-children"
    if _family_links(staging_summary).get("enabled"):
        recipe += " --acs-family-links"
    if staging_household_location(staging_summary) is None:
        return recipe
    return (
        f"{recipe} "
        f"--location-rule {BLOCK_V1_LOCATION_RULE} "
        f"--location-seed {int(orchestration.get('location_seed', 0))} "
        "--block-ladder <us_block_ladder_2020_puma.npz>"
    )


def calibrated_location_root_attributes(
    staging_summary: dict, *, targets_ladder_sha256: str | None = None
) -> dict | None:
    """H5 root attributes recording a ``block_v1`` staging run's location rule.

    ``None`` for a legacy staging run, whose calibrated artifact is written
    exactly as before. ``targets_ladder_sha256`` is the PUMA ladder the
    population targets were materialized from (run identity
    ``ladder_sha256``); under ``block_v1`` it must be the ladder staging
    recorded, because the attribute names that ladder as the targets' source.
    """

    record = staging_household_location(staging_summary)
    if record is None:
        return None
    from build_us_acs_multispine_base import _legacy

    orchestration = staging_summary["orchestration"]
    geography_ladder = staging_summary.get("geography_ladder") or {}
    if not geography_ladder.get("sha256"):
        raise SystemExit(
            "The block_v1 staging summary records no PUMA-ladder sha256 "
            "(geography_ladder.sha256); refusing to write location attributes "
            "that cannot name it."
        )
    require_block_v1_targets_ladder(staging_summary, targets_ladder_sha256)
    return _legacy.location_root_attributes(
        location_rule=BLOCK_V1_LOCATION_RULE,
        location_seed=int(orchestration.get("location_seed", record.get("seed", 0))),
        location_clones=int(
            orchestration.get("location_clones", record.get("clones", 1))
        ),
        block_ladder_sha256=str(record["block_ladder"]["sha256"]),
        block_ladder_vintages=dict(record["block_ladder"].get("layer_vintages") or {}),
        puma_ladder_sha256=str(geography_ladder["sha256"]),
        puma_ladder_vintages=dict(geography_ladder.get("layer_vintages") or {}),
    )


def require_block_v1_targets_ladder(
    staging_summary: dict, targets_ladder_sha256: str | None
) -> None:
    """Refuse a block_v1 release whose targets ladder is not the staged one.

    Staging checked the block ladder against its ``--puma-ladder``; the
    release's state and CD population targets come from ``--ladder``. Under
    ``block_v1`` they must be the same file, or the recorded ladder agreement
    and ``populace_puma_ladder_artifact_sha256`` would name a ladder the
    calibration never used.
    """

    if staging_household_location(staging_summary) is None:
        return
    staged = (staging_summary.get("geography_ladder") or {}).get("sha256")
    if targets_ladder_sha256 is not None and targets_ladder_sha256 != staged:
        raise SystemExit(
            f"--ladder (sha {str(targets_ladder_sha256)[:12]}…) is not the PUMA "
            f"ladder the block_v1 staging run recorded ({str(staged)[:12]}…); "
            "the calibrated artifact and the ladder-agreement check name that "
            "ladder."
        )


def load_staging_block_ladder(staging_summary: dict, override: Path | None = None):
    """Load the block ladder a ``block_v1`` staging run recorded, sha-verified.

    ``override`` relocates the file (another machine or volume); its sha256
    must still equal the one the staging summary recorded.
    """

    from microcosm.build.us_runtime.block_location import load_us_location_ladder

    record = staging_household_location(staging_summary)
    if record is None:
        if override is not None:
            raise SystemExit(
                "--block-ladder applies only to a block_v1 staging run; this "
                "staging summary records the legacy location rule."
            )
        return None
    path = Path(override or record["block_ladder_path"])
    expected = record["block_ladder"]["sha256"]
    if not path.exists():
        raise SystemExit(
            f"Block ladder {path} (recorded by the block_v1 staging run) is "
            "missing; pass --block-ladder with the same bytes."
        )
    actual = _sha256(path)
    if actual != expected:
        raise SystemExit(
            f"Block ladder {path} has sha256 {actual[:12]}…, not the "
            f"{str(expected)[:12]}… the block_v1 staging run located households "
            "with."
        )
    return load_us_location_ladder(path)


# ---------------------------------------------------------------------------
# Shared telemetry
# ---------------------------------------------------------------------------


def rss() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak * 1024 / 1e9


def log(message: str) -> None:
    print(
        f"[{time.strftime('%H:%M:%S')}] {message} (peakRSS {rss():.2f}GB)",
        flush=True,
    )


class RssSampler(threading.Thread):
    """Sample peak RSS on a fixed cadence for the run's memory ledger."""

    def __init__(self, every: float = 5.0) -> None:
        super().__init__(daemon=True)
        self.every = every
        self._stop = threading.Event()
        self.samples: list[tuple[float, float]] = []

    def run(self) -> None:
        while not self._stop.is_set():
            self.samples.append((round(time.time(), 1), round(rss(), 3)))
            self._stop.wait(self.every)

    def stop(self) -> None:
        self._stop.set()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def _stage_record(path: Path, stage: str) -> dict:
    """Keep missing-file diagnostics at the caller and explain unreadable evidence."""
    try:
        record = _load_json(path)
        if not isinstance(record, dict):
            raise ValueError(type(record).__name__)
        return record
    except (OSError, ValueError) as error:
        raise SystemExit(
            f"{path}: expected a JSON object with engine_versions, found {error}. "
            f"Re-run {stage}."
        ) from error


# ---------------------------------------------------------------------------
# Target surface: state-level administrative families (production compile)
# ---------------------------------------------------------------------------


def soi_surface_predicate(soi_mode: str):
    """The ``irs_soi`` spec filter for one ``--soi-mode``.

    It is the level and metadata tests of the mode's ``soi`` clause in
    ``us/spec/target_sets.yaml``, product ``local`` (microcosm#1728); the caller
    selects the family. A spec's level is its ``ledger_geography_level``
    (else its ``geography_level``), which every compiled spec carries.

    Every mode keeps only specs carrying ``state_fips`` (state rows, and the
    congressional-district rows that also carry their state).

    - ``state`` then keeps a spec only at ``ledger_geography_level ==
      "state"`` whose ``ledger_layout_record_set_spec_id`` is not a
      congressional-district file, of any ``target_role`` (AGI-band rows
      included). A spec missing either key is not selected: the mode cannot
      tell which contract it belongs to.
    - ``full`` keeps them all.
    - ``state_cd`` keeps them all too. The compile has nested each district
      row in its Historic Table 2 state row
      (``target_nesting.nest_soi_levels``, microcosm#1760), so the mode only
      selects.
    - ``state_county`` keeps the ``state`` rows; the county rows split them.
    """

    from microcosm.build.us_runtime.target_sets import (
        LOCAL_PRODUCT,
        us_target_set_declaration,
    )
    from microcosm.calibrate.target_sets import clause_predicate

    _require_soi_mode(soi_mode)
    return clause_predicate(
        us_target_set_declaration(LOCAL_PRODUCT, soi_mode), "soi", test_family=False
    )


def _ledger_feed_facts(feed: str | Path):
    """The ledger feed's facts, read as the compile reads them."""

    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact

    return load_ledger_consumer_artifact(str(feed)).facts


def _compiled_fiscal_registry(
    feed: str | Path,
    *,
    crosswalk=None,
    facts=None,
    county_facts=None,
    population_ladder=None,
):
    """The production compile path and its reviewed substitution records.

    feed -> ``compile_us_fiscal_target_registry(age_targets=True)`` ->
    ``apply_us_medicaid_enrollment_substitutions`` (RI FIPS-44).
    ``crosswalk`` is the congressional-district vintage crosswalk the compile
    reads to nest the district rows; by default the reviewed one.
    :func:`state_admin_surface` passes the one whose sha256 its receipt
    records. ``county_facts`` are the rows of the pinned county facts, which
    a county run passes: the compile then makes the county rows too.
    ``population_ladder`` is the ladder's populations
    (:func:`population_ladder_input`): the compile then makes the population
    rows (microcosm#1760, decision 4). The compile always holds the Census
    Vintage 2025 state age groups (``state_age_band_targets``, microcosm#1528),
    whether or not the mode selects them: they are each state's newest
    estimate, and the population rows' state total is their sum
    (microcosm#1760). It also holds the ACS district age bands as shares of
    them (``district_age_band_targets``, microcosm#1731), which the modes
    ``full`` and ``state_cd`` select with the age clause. ``facts`` are the
    feed's facts, which
    :func:`state_admin_surface` has already loaded; by default this function
    loads them from ``feed``.
    """

    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
    )
    from microcosm.build.us_runtime.fiscal_targets import (
        compile_us_fiscal_target_registry,
    )
    from microcosm.build.us_runtime.medicaid_take_up import (
        apply_us_medicaid_enrollment_substitutions,
    )

    if facts is None:
        facts = _ledger_feed_facts(feed)
    if crosswalk is None:
        crosswalk = load_congressional_district_vintage_crosswalk(
            default_congressional_district_vintage_crosswalk_path()
        )
    # The CMS 2024 ACA rows supersede the TY2022 SOI premium tax credit rows
    # here too, as in the national build (decision d3800, microcosm#1905).
    # The SOI return counts are TY2022 and never aged, so fitting them would
    # pull the takers' weights back toward 2022 enrollment (microcosm#1720,
    # item 15). The ACA take-up stage aims at the CMS 2024 APTC recipients,
    # and with the aca family (in the default --families since microcosm#1994)
    # the solve fits the same state rows.
    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=PERIOD,
        congressional_district_vintage_crosswalk=crosswalk,
        age_targets=True,
        state_age_band_targets=True,
        district_age_band_targets=True,
        county_facts=county_facts,
        population_ladder=population_ladder,
    )
    return apply_us_medicaid_enrollment_substitutions(registry)


def state_admin_specs(
    feed: str | Path, families: list[str], soi_mode: str = DEFAULT_SOI_MODE
):
    """Select the state-level admin surface from the production compile path.

    Returns ``(registry, ri_substitutions)``; :func:`state_admin_surface`
    also returns the SOI surface receipt.
    """

    surface = state_admin_surface(feed, families, soi_mode=soi_mode)
    return surface.registry, surface.ri_substitutions


class AdminSurface:
    """The compiled admin registry plus how its SOI slice was chosen.

    ``levels_left_out`` lists the compiled targets of the selected families
    that the mode does not keep because of their level: one record for each
    family and level, with the number of targets. ``compiled_registry`` is the
    whole compiled registry the surface was selected from, so that a later
    step reads it rather than compiling the feed again (microcosm#1760).
    ``county_facts`` are the county facts that the compile read, and
    ``county_receipts`` the compile's receipts of its county rows (``soi``
    and ``households``), for a mode that selects county rows.
    ``population_specs`` are the population rows that the mode selects for
    the run's geographies, apart from ``registry``: no engine materializes
    them, and the run builds their matrix rows from household sizes
    (:func:`population_targets`). ``populations`` are the values of every
    compiled population row, by ``--geographies`` level and code
    (:func:`compiled_populations`): the run's other steps read them.

    With the ``age`` family it also carries a receipt of the age surface
    (``age_receipt``, microcosm#1528); it is ``None`` without it.
    """

    def __init__(
        self,
        registry,
        ri_substitutions,
        soi_receipt: dict,
        levels_left_out: list[dict] | None = None,
        compiled_registry=None,
        county_facts=None,
        county_receipts: dict | None = None,
        population_specs=(),
        populations: dict | None = None,
        age_receipt: dict | None = None,
    ) -> None:
        self.registry = registry
        self.ri_substitutions = ri_substitutions
        self.soi_receipt = soi_receipt
        self.levels_left_out = list(levels_left_out or [])
        self.compiled_registry = compiled_registry
        self.county_facts = county_facts
        self.county_receipts = dict(county_receipts or {})
        self.population_specs = tuple(population_specs)
        self.populations = dict(populations or {})
        self.age_receipt = age_receipt


#: The compiled clauses of a local mode that ``--families`` turns on by id.
#: A mode's other compiled clauses are always on: the county rows of
#: ``state_county`` (microcosm#1760), and the population clauses of the
#: run's geographies.
FAMILY_CLAUSES = ("snap", "medicaid", "soi", AGE_FAMILY, ACA_FAMILY, SSA_FAMILY)
#: The compiled clauses that ``--families`` turns on with another clause's
#: id: the district age bands of ``full`` and ``state_cd`` go with ``age``
#: (microcosm#1731).
FAMILY_OF_CLAUSE = {"age_cd": AGE_FAMILY}
#: The population clause of each ``--geographies`` level: a run with the
#: ladder turns on the clauses of its geographies (microcosm#1760).
POPULATION_CLAUSES = {
    "state": "population_state",
    "cd": "population_cd",
    "county": "population_county",
}


def state_admin_surface(
    feed: str | Path,
    families: list[str],
    soi_mode: str = DEFAULT_SOI_MODE,
    county_facts=None,
    population_ladder=None,
    geographies=(),
) -> AdminSurface:
    """Select the admin surface from the production compile path.

    feed -> ``compile_us_fiscal_target_registry(age_targets=True)`` ->
    ``apply_us_medicaid_enrollment_substitutions`` (RI FIPS-44) -> state-level
    {usda_snap, cms_medicaid[enrollment], irs_soi}, with ``age`` the Census
    Vintage 2025 state age groups, with ``aca`` the CMS 2024 APTC recipients
    (cms_aca[aca_ptc_recipients], microcosm#1994), and with ``ssa`` SSA's
    state SSI rows (microcosm#1973). The clauses ``snap``, ``medicaid``,
    ``soi``, ``age``, ``aca`` and ``ssa`` of the mode's declaration in
    ``us/spec/target_sets.yaml`` (product ``local``, microcosm#1728) pick
    them, in that order; ``families`` turns clauses on by id, and an id that
    names no family clause of the mode is refused before the compile
    (microcosm#1973). The SOI slice follows :func:`soi_surface_predicate`.
    The compile reconciled every level before the mode selects (microcosm#1760): a
    district row that a mode keeps is already nested in its Historic Table 2
    state row, and the SOI receipt of a mode that keeps district rows is the
    compile's receipt of the district surface, with the counts of the mode's
    own rows. The surface also lists the compiled targets of those families
    that the mode leaves out because of their level (``levels_left_out``); the
    materialize stage writes the list in ``materialize_rss.json``.

    The compile always holds the Census Vintage 2025 state age groups; the
    ``age`` clause selects them, and :func:`state_age_surface` checks them
    against the same estimates' state totals in the feed (microcosm#1528).

    ``county_facts`` are the pinned county facts (``load_us_county_facts``),
    which a mode that selects county rows needs and no other mode takes: the
    compile then makes the county rows in its one call, and the mode selects
    them (microcosm#1760). ``families`` turns on the clauses of
    :data:`FAMILY_CLAUSES`; a mode's other clauses are always on, but for
    the population clauses.

    ``population_ladder`` is the ladder's populations
    (:func:`population_ladder_input`), with which the compile makes each
    state's Census total, its districts' rows as the sums of their nested ACS
    age bands (microcosm#2036), and the ladder's county rows as its shares
    (decision 4 of microcosm#1760). The mode then selects the
    population clauses of ``geographies`` (:data:`POPULATION_CLAUSES`), and
    the surface keeps those rows apart (``population_specs``).
    """

    # Refuse an unknown mode, and a mode without the inputs that it needs,
    # before loading the feed and compiling the registry.
    _require_soi_mode(soi_mode)

    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
        target_nesting,
    )
    from microcosm.build.us_runtime.target_sets import (
        LOCAL_PRODUCT,
        us_target_set_declaration,
    )
    from microcosm.calibrate.registry import TargetRegistry
    from microcosm.calibrate.target_sets import select_target_set

    declaration = us_target_set_declaration(LOCAL_PRODUCT, soi_mode)
    # A --families id that no family clause of the mode has would turn
    # nothing on, and the run would calibrate without the family it names
    # (microcosm#1973).
    family_clauses = [
        clause_id for clause_id in declaration.clause_ids if clause_id in FAMILY_CLAUSES
    ]
    unknown = sorted(set(families) - set(family_clauses))
    if unknown:
        raise ValueError(
            f"--families names {unknown}, which no family clause of --soi-mode "
            f"{soi_mode} has; its family clauses are {family_clauses}."
        )
    population_clauses = (
        set()
        if population_ladder is None
        else {POPULATION_CLAUSES[geography] for geography in geographies}
    )
    undeclared = sorted(population_clauses - set(declaration.clause_ids))
    if undeclared:
        raise ValueError(
            f"--soi-mode {soi_mode} declares no population clause {undeclared} "
            "for the run's geographies."
        )
    clause_ids = [
        clause_id
        for clause_id in declaration.clause_ids
        if (
            FAMILY_OF_CLAUSE.get(clause_id, clause_id) in families
            or FAMILY_OF_CLAUSE.get(clause_id, clause_id) not in FAMILY_CLAUSES
        )
        and (
            clause_id not in POPULATION_CLAUSES.values()
            or clause_id in population_clauses
        )
    ]
    _state_level, county_level = target_nesting.us_pass_grains(
        target_nesting.COUNTY_SOI
    )
    selects_county = any(
        declaration.clause(clause_id).levels is not None
        and county_level in declaration.clause(clause_id).levels
        for clause_id in clause_ids
    )
    if selects_county and county_facts is None:
        raise ValueError(
            f"--soi-mode {soi_mode} selects county rows, which the compile makes "
            "from the pinned county facts (--county-facts, microcosm#922); the "
            "run passed none."
        )
    if county_facts is not None and not selects_county:
        raise ValueError(
            f"--soi-mode {soi_mode} selects no county row; only a mode that "
            "selects county rows takes the county facts."
        )
    if selects_county and "soi" not in clause_ids:
        raise ValueError(
            f"--soi-mode {soi_mode} requires soi in --families: its county SOI "
            "rows divide the state rows of the soi clause."
        )

    crosswalk_path = default_congressional_district_vintage_crosswalk_path()
    crosswalk = load_congressional_district_vintage_crosswalk(crosswalk_path)
    facts = _ledger_feed_facts(feed)
    with target_nesting.nesting_record() as receipts:
        registry, ri_substitutions = _compiled_fiscal_registry(
            feed,
            facts=facts,
            crosswalk=crosswalk,
            county_facts=None if county_facts is None else county_facts.rows,
            population_ladder=population_ladder,
        )
        district_surface = target_nesting.last_pass_receipt(
            receipts, target_nesting.DISTRICT_SOI
        )
        county_receipts = {
            "soi": target_nesting.last_pass_receipt(
                receipts, target_nesting.COUNTY_SOI
            ),
            "households": target_nesting.last_pass_receipt(
                receipts, target_nesting.COUNTY_ACS_HOUSEHOLDS
            ),
        }

    selection = select_target_set(declaration, registry.specs, clause_ids=clause_ids)
    population_specs = [spec for spec in selection.specs if _is_population_total(spec)]
    selected = [spec for spec in selection.specs if not _is_population_total(spec)]
    soi_receipt: dict = {"soi_mode": soi_mode}
    soi_specs = [spec for spec in selection.specs if spec.family == "irs_soi"]
    _state_level, district_level = target_nesting.us_pass_grains(
        target_nesting.DISTRICT_SOI
    )
    if district_surface is not None and any(
        spec.metadata.get("ledger_geography_level") == district_level
        for spec in soi_specs
    ):
        soi_receipt.update(district_surface)
        soi_receipt["counts"] = target_nesting.soi_surface_counts(
            soi_specs, state_surface_predicate=soi_surface_predicate(SOI_MODE_STATE)
        )
        soi_receipt["sigma"] = target_nesting.soi_surface_sigma(soi_specs)
        soi_receipt["crosswalk"] = {
            **district_surface["crosswalk"],
            "sha256": _sha256(crosswalk_path),
        }
    elif "soi" in selection.clause_counts:
        soi_receipt["counts"] = {"total": selection.clause_counts["soi"]}
    age_receipt = None
    if AGE_FAMILY in clause_ids:
        # The age clause has already picked the groups; this checks them
        # against the same estimates' state totals in the feed, and refuses a
        # surface the two do not agree on (microcosm#1528).
        _age_specs, _totals, age_receipt = state_age_surface(
            TargetRegistry(selected, country="us"), facts, soi_mode=soi_mode
        )
    return AdminSurface(
        TargetRegistry(selected, country="us"),
        ri_substitutions,
        soi_receipt,
        [
            {"family": family, "geography_level": level, "targets": count}
            for (family, level), count in selection.left_out_by_level.items()
        ],
        compiled_registry=registry,
        county_facts=county_facts,
        county_receipts=county_receipts if county_facts is not None else None,
        population_specs=population_specs,
        populations=compiled_populations(registry.specs),
        age_receipt=age_receipt,
    )


def state_age_predicate(soi_mode: str = DEFAULT_SOI_MODE):
    """The spec test of the ``age`` clause for one ``--soi-mode``.

    It is the family, level and metadata tests of the mode's ``age`` clause in
    ``us/spec/target_sets.yaml``, product ``local`` (microcosm#1728): a compiled
    ``census_population`` target at state level, of the Census Vintage 2025
    state age-group record set. Every local mode declares the same clause.
    """

    from microcosm.build.us_runtime.target_sets import (
        LOCAL_PRODUCT,
        us_target_set_declaration,
    )
    from microcosm.calibrate.target_sets import clause_predicate

    _require_soi_mode(soi_mode)
    return clause_predicate(
        us_target_set_declaration(LOCAL_PRODUCT, soi_mode), AGE_FAMILY
    )


def state_age_surface(
    registry,
    facts,
    *,
    period: int | str = PERIOD,
    soi_mode: str = DEFAULT_SOI_MODE,
):
    """The Census Vintage 2025 state age-group targets and their state totals.

    Takes the targets of ``registry`` that the mode's declared ``age`` clause
    accepts (:func:`state_age_predicate`): the compiled ``census_population``
    targets of the Vintage 2025 state age-group package
    (PolicyEngine/chronicle#417). Reads each state's all-ages total from the
    same package in ``facts``, and refuses a surface that
    :func:`state_age_surface_problems` faults. Returns ``(specs, totals by
    integer state FIPS, receipt)``.
    """

    from microcosm.build.us_runtime.fiscal_targets import (
        US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
        us_state_age_band_population_totals,
    )

    accepted = state_age_predicate(soi_mode)
    specs = tuple(spec for spec in registry.specs if accepted(spec))
    try:
        totals = us_state_age_band_population_totals(facts, period=period)
    except ValueError as error:
        raise SystemExit(
            f"The ledger feed's Census Vintage 2025 state totals are unusable "
            f"(microcosm#1528): {error}"
        ) from error
    problems = state_age_surface_problems(specs, totals, period=period)
    if problems:
        shown = "; ".join(problems[:10])
        more = f"; and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise SystemExit(
            "The ledger feed cannot supply the Census Vintage 2025 state age "
            f"surface (microcosm#1528): {shown}{more}."
        )
    receipt = {
        "record_set_spec_id": US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
        "period": str(period),
        "states": len(totals),
        "age_groups_per_state": STATE_AGE_GROUPS_PER_STATE,
        "targets": len(specs),
        "population": math.fsum(totals.values()),
    }
    return (
        tuple(specs),
        {int(state): total for state, total in sorted(totals.items())},
        receipt,
    )


def _is_population_total(spec) -> bool:
    """A population row of the compile's population tier (microcosm#1760)."""

    from microcosm.build.us_runtime.target_nesting import (
        POPULATION_FAMILY,
        POPULATION_TOTAL_ROLE,
    )

    return (
        spec.family == POPULATION_FAMILY
        and spec.metadata.get("target_role") == POPULATION_TOTAL_ROLE
    )


def state_age_surface_problems(specs, totals, *, period: int | str = PERIOD):
    """Why ``specs`` cannot be the state age surface for ``totals``.

    ``totals`` maps two-digit state FIPS codes to all-ages populations. It
    must name the 50 states and DC; each of them needs exactly fifteen age
    groups from ``period``, whose ``[lower, upper)`` age bounds tile
    ``[0, inf)`` with no gap or overlap and whose values sum to the state's
    total; and no age group may name a state outside ``totals``. Returns the
    problems found, empty when there are none.
    """

    def bound(spec, key: str) -> float:
        try:
            return float(spec.metadata.get(key, "nan"))
        except (TypeError, ValueError):
            return math.nan

    problems: list[str] = []
    if len(totals) != STATE_AGE_STATE_COUNT:
        problems.append(
            f"{len(totals)} state totals, not {STATE_AGE_STATE_COUNT} (50 states "
            "and DC)"
        )
    by_state: dict[str, list] = defaultdict(list)
    for spec in specs:
        by_state[str(spec.metadata.get("state_fips", ""))].append(spec)
    for state in sorted(set(by_state) - set(totals)):
        problems.append(f"age groups name state {state!r}, which has no total")
    for state, total in sorted(totals.items()):
        group = by_state.get(state, [])
        if len(group) != STATE_AGE_GROUPS_PER_STATE:
            problems.append(
                f"state {state} has {len(group)} age groups, not "
                f"{STATE_AGE_GROUPS_PER_STATE}"
            )
            continue
        stale = sorted(
            {
                str(spec.metadata.get("source_period"))
                for spec in group
                if str(spec.metadata.get("source_period")) != str(period)
            }
        )
        if stale:
            problems.append(f"state {state} has age groups from {stale}, not {period}")
        bounds = sorted(
            (bound(spec, "age_lower_bound"), bound(spec, "age_upper_bound"))
            for spec in group
        )
        tiles = (
            bounds[0][0] == 0
            and bounds[-1][1] == math.inf
            and all(lower < upper for lower, upper in bounds)
            and all(
                bounds[index][1] == bounds[index + 1][0]
                for index in range(len(bounds) - 1)
            )
        )
        if not tiles:
            problems.append(f"state {state}'s age groups {bounds} do not tile [0, inf)")
        group_total = math.fsum(float(spec.value) for spec in group)
        if group_total != total:
            problems.append(
                f"state {state}'s age groups sum to {group_total:,.0f}, but its "
                f"total is {total:,.0f}"
            )
    return problems


def state_population_receipt(surface: AdminSurface) -> dict:
    """Where a run's state, district and county population levels come from.

    The compile's population rows name it (decision 4 of microcosm#1760): each
    state's total is the newest Census estimate that the feed gives, each of
    its districts' is the sum of the district's ACS age bands nested in the
    estimate's age groups (microcosm#2036), and its counties are the 2020
    PUMA ladder's shares of it. The receipt adds the age surface's receipt
    (microcosm#1528). A run without the ladder has no population rows, and
    its receipt names no source.
    """

    compiled = (
        () if surface.compiled_registry is None else surface.compiled_registry.specs
    )
    specs = [
        spec
        for spec in (*surface.population_specs, *compiled)
        if _is_population_total(spec)
    ]
    sources: dict[str, set[str]] = {}
    for spec in specs:
        sources.setdefault(spec.metadata["geography_level"], set()).add(spec.source)
    several = {
        level: sorted(found) for level, found in sources.items() if len(found) > 1
    }
    if several:
        raise ValueError(
            f"The compiled population rows of one level name several sources: "
            f"{several}."
        )
    receipt = {
        key: next(iter(sources[level]))
        for key, level in (
            ("source", "state"),
            ("district_source", "congressional_district"),
            ("county_source", "county"),
        )
        if level in sources
    }
    return {**receipt, **(surface.age_receipt or {})}


def acs_local_ssi_medicaid_take_up_targets(
    feed: str | Path, *, compiled: tuple | None = None
) -> dict[str, object]:
    """The counts the ACS SSI/Medicaid take-up stage scales (microcosm#1022).

    Read before the staging frame is loaded, exactly as the fiscal lane's
    take-up stages read them: the SSA age-band SSI recipient counts, and the
    post-substitution CMS state Medicaid enrollment table with its reviewed
    substitution records. ``compiled`` is the compile of ``feed``
    (:func:`_compiled_fiscal_registry`) when the caller already holds it:
    the stage passes the registry it compiled for its admin surface
    (:attr:`AdminSurface.compiled_registry`), so it compiles the feed once
    and the nesting receipts record each pass once (microcosm#1760).
    """

    import build_us_fiscal_refresh_release as release_tool

    registry, substitutions = (
        _compiled_fiscal_registry(feed) if compiled is None else compiled
    )
    try:
        ssi = release_tool._ssi_take_up_band_targets_from_registry(registry.specs)
        medicaid = release_tool._medicaid_source_target_table(registry.specs)
    except RuntimeError as exc:
        raise SystemExit(
            "The ledger feed cannot supply the ACS local SSI/Medicaid take-up "
            f"counts ({ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE}): {exc}"
        ) from exc
    return {
        "ssi_band_targets": ssi,
        "medicaid_state_targets": medicaid,
        "medicaid_substitutions": [dict(record) for record in substitutions],
    }


def acs_local_aca_take_up_targets(
    feed: str | Path, *, compiled: tuple | None = None
) -> dict[str, object]:
    """The state tables the ACS ACA take-up stage scales (microcosm#1720).

    Read from the registry :func:`acs_local_ssi_medicaid_take_up_targets`
    compiles (``compiled``; materialize passes it, so the feed is not
    compiled a third time) exactly as the fiscal lane's ACA stage reads them
    (``_aca_source_target_tables``): each state table by ``target_role``,
    the CMS 2024 APTC recipients and the CMS bronze consumers where the feed
    carries them. The stage reads no IRS SOI premium tax credit table: the
    donor's stage retired its SOI joint step (microcosm#1905, decision
    d3800). Like the fiscal lane, the stage needs the APTC-recipient table:
    its FPL-band propensity, rate and calibration read it.
    """

    import build_us_fiscal_refresh_release as release_tool

    registry, _substitutions = (
        _compiled_fiscal_registry(feed) if compiled is None else compiled
    )
    tables = release_tool._aca_source_target_tables(tuple(registry.specs))
    if release_tool.US_ACA_APTC_TARGET_TABLE not in tables:
        raise SystemExit(
            "The ledger feed cannot supply the ACS local ACA take-up counts "
            f"({ACS_LOCAL_ACA_TAKE_UP_ISSUE}): no "
            f"{release_tool.US_ACA_APTC_TARGET_TABLE} table. The fiscal lane's "
            "ACA stage needs it too."
        )
    return {"target_tables": tables}


def _donor_build_records(path: Path, name: str) -> list[Path]:
    """The build records that belong to a donor's report, or where one should lie.

    A record lies above the nearest ``releases/`` folder or beside the report.
    The path as given comes first, because a download cache's links lead to
    files stored elsewhere. The path that the links lead to comes second.
    """
    given, stored = Path(os.path.abspath(path)), Path(os.path.realpath(path))
    # After a link to a folder, ".." leads elsewhere than in the shortened path.
    if not (given.exists() and stored.exists() and given.samefile(stored)):
        given = stored
    wanted = []
    for report in (given, stored):
        root = next(
            (folder.parent for folder in report.parents if folder.name == "releases"),
            report.parent,
        )
        places = list(dict.fromkeys([root / name, report.with_name(name)]))
        if found := [place for place in places if place.exists()]:
            return found
        wanted += places
    return wanted[:1]


def _require_donor_snap_origin(
    path: Path, payload: dict, staged_donor: tuple[Path, dict] | None
) -> None:
    """Bind certification's complete SNAP report to the H5 R1 read.

    The national manifest omits this diagnostic. Certification writes
    take_up.snap_state verbatim from the same record that pins the H5.
    Keep that record beside a copied report or use the national layout.
    """
    import re

    import build_us_fiscal_refresh_release as national

    summary, base = staged_donor or ("staging summary", None)
    expected = base.get("sha256") if isinstance(base, dict) else None
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise SystemExit(
            f"{summary}: expected base.sha256 for {path}, found {expected!r}. "
            "Rerun staging and materialize."
        )
    source, *others = _donor_build_records(path, national.US_BUILD_RECORD_FILENAME)
    try:
        record = json.loads(source.read_text())
        for sibling in others:
            try:
                other = json.loads(sibling.read_text())
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot verify {sibling}: {exc}") from exc
            if national._canonical_json(record) != national._canonical_json(other):
                raise ValueError(f"conflicting build records {source} and {sibling}")
        if not isinstance(record, dict):
            raise ValueError(f"expected an object, found {type(record).__name__}")
        if record.get("kind") != national.US_BUILD_RECORD_KIND:
            raise ValueError(f"found kind {record.get('kind')!r}")
        digest = national._us_build_record_digest(record)
        if record.get("record_sha256") != digest:
            raise ValueError(
                f"expected record_sha256 {digest}, found {record.get('record_sha256')!r}"
            )
        build = record.get("build")
        if not isinstance(build, str) or not build.strip():
            raise ValueError(f"expected a build ID, found {build!r}")
        release = base.get("donor_release")
        if release is not None:
            staged = _donor_build_id(release) if isinstance(release, dict) else None
            if staged != build:
                raise ValueError(
                    f"expected build {staged!r} from {summary}, found {build!r}"
                )
        actual = record["files"]["dataset"]["sha256"]
        if actual != expected:
            raise ValueError(
                f"expected {summary} base.sha256 {expected}, found {actual!r}"
            )
        snap = record["take_up"]["snap_state"]
        if national._canonical_json(snap) != national._canonical_json(payload):
            raise ValueError(
                f"expected take_up.snap_state of build {build}, found a different report"
            )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(
            f"{path}: expected matching national build record {source} with "
            "files.dataset.sha256 and take_up.snap_state, found invalid evidence "
            f"({exc}). Restore the donor's report and record, as copies in one "
            "folder, and rerun materialize."
        ) from exc


def acs_local_snap_take_up_targets(
    feed: str | Path,
    *,
    donor_snap_take_up: str | Path | None,
    staged_donor: tuple[Path, dict] | None = None,
    compiled: tuple | None = None,
) -> dict[str, object]:
    """What the ACS SNAP take-up stage reads (microcosm#1712 part B).

    Two things, both read before the staging frame is loaded:

    - each state's FNS FY2024 average-monthly households, from the registry
      :func:`acs_local_ssi_medicaid_take_up_targets` compiles (``compiled``),
      exactly as the fiscal lane's SNAP stage reads them
      (``_snap_state_target_table``: the ``snap_households`` rows at state
      level, the rows the release calibrates to);
    - the fill propensity the donor release's SNAP stage divided its draws
      by (its joint income-by-asset table, or the asset-only factors of a
      donor built before it): the ``fill_propensity`` record of the donor's
      ``us_snap_state_take_up.json`` (``--donor-snap-take-up``), with the
      file's name and sha256 for the receipt.

    A feed without the rows, or a file without the record, stops
    materialize: the ACS rows would keep the engine-free stage's
    national-rate draw.
    """

    import build_us_fiscal_refresh_release as release_tool

    if donor_snap_take_up is None:
        raise SystemExit(
            "--donor-snap-take-up is required for materialize "
            f"({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): the ACS rows' SNAP take-up "
            "divides its draws by the fill factors the donor release "
            "measured, from the fill_propensity record of its "
            "us_snap_state_take_up.json. No path supplied. Rerun materialize."
        )
    registry, _substitutions = (
        _compiled_fiscal_registry(feed) if compiled is None else compiled
    )
    try:
        table = release_tool._snap_state_target_table(tuple(registry.specs))
    except RuntimeError as exc:
        raise SystemExit(
            "The ledger feed cannot supply the ACS local SNAP take-up counts "
            f"({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): {exc}"
        ) from exc
    if table.empty:
        raise SystemExit(
            "The ledger feed cannot supply the ACS local SNAP take-up counts "
            f"({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): it holds no state "
            f"{release_tool.US_SNAP_HOUSEHOLDS_TARGET_ROLE} rows. The fiscal "
            "lane's SNAP stage needs them too."
        )
    path = Path(donor_snap_take_up)
    try:
        report = path.read_bytes()
        payload = json.loads(report)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"Cannot read the donor's SNAP take-up file {path} "
            f"({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): expected JSON, found {exc}. Rerun materialize."
        ) from exc
    record = payload.get("fill_propensity") if isinstance(payload, dict) else None
    if record is None:
        raise SystemExit(
            f"{path} holds no fill_propensity record "
            f"({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): it is not a donor release's "
            "us_snap_state_take_up.json, or the donor was built before its SNAP "
            "stage ordered the fill by household liquid assets. The ACS rows' "
            "SNAP take-up needs the factors that donor measured. Rerun materialize."
        )
    try:
        propensity = snap_fill_asset_propensity_from_record(record)
    except ValueError as exc:
        raise SystemExit(
            f"{path}'s fill_propensity record cannot be read "
            f"({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): {exc}. Rerun materialize."
        ) from exc
    _require_donor_snap_origin(path, payload, staged_donor)
    return {
        "state_targets": table,
        "fill_propensity": propensity,
        "fill_propensity_source": {
            "name": path.name,
            "sha256": hashlib.sha256(report).hexdigest(),
            "entry": "fill_propensity",
        },
    }


# ---------------------------------------------------------------------------
# Engine pass under the nullable-artifact contract
# ---------------------------------------------------------------------------


class UnregisteredNullError(ValueError):
    """NaN in an engine-input column NOT in reviewed_engine_input_nulls."""


class DeniedDefaultFillError(ValueError):
    """NaN in an engine input whose engine default must never be the fill."""


#: Why each runtime-owned input must never take its engine default, and what
#: fills it instead. A missing cell is a build defect even when the staging
#: register lists the column.
_NEVER_DEFAULT_FILLED_REASONS: dict[tuple[str, str], str] = {
    # microcosm#1019: the take-up default, True, is universal take-up; this
    # tool's ACS take-up stage fills them first.
    **{
        ("spm_unit", column): (
            "the engine default is universal take-up (microcosm#1019); run the "
            "ACS local take-up stage first"
        )
        for column in ACS_LOCAL_TAKE_UP_COLUMNS
    },
    # microcosm#1675: likewise EITC take-up, which the ACS take-up stage draws
    # from the take-up contract on ACS tax units.
    ("tax_unit", US_EITC_TAKE_UP_OUTPUT_COLUMN): (
        "the engine default is universal EITC take-up "
        f"({ACS_LOCAL_EITC_TAKE_UP_ISSUE}); run the ACS local take-up stage "
        "first"
    ),
    # microcosm#1020: the immigration defaults are a citizen with a valid SSN
    # and 5 years since entry; staging's ACS local immigration stage fills
    # them.
    **{
        ("person", column): (
            "the engine default is a citizen with a valid SSN, 5 years since "
            f"entry ({ACS_LOCAL_IMMIGRATION_ISSUE}); re-run staging with the "
            "current builder"
        )
        for column in ACS_LOCAL_IMMIGRATION_COLUMNS
    },
    # microcosm#1021: the disability default, False, removes every disability
    # exemption; staging maps ACS rows natively and the donor release carries
    # its own, so neither spine should ever reach the fill.
    **{
        ("person", column): (
            "the engine default False removes every disability exemption "
            f"({ACS_LOCAL_WORK_DISABILITY_ISSUE}); re-run staging with the "
            "current builder"
        )
        for column in ACS_LOCAL_DISABILITY_COLUMNS
    },
    # microcosm#1022: the first three defaults bias SNAP on ACS rows and the
    # last ignores donor evidence; this tool's ACS take-up stage fills them
    # first, without the engine. household_vehicles_owned is not one: ACS
    # VEH counts vehicles available, not owned, so the owned count keeps
    # its reviewed default (microcosm#1064 review).
    **{
        key: f"{reason} ({ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE}); run the ACS local "
        "take-up stage first"
        for key, reason in zip(
            ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS,
            (
                "the engine default False switches the cap-based discretionary "
                "ABAWD exemption proxy (drawn at the 8% statutory cap) off for "
                "every ACS adult",
                "the engine default False drops every ACS housing-assistance "
                "recipient the transferred take-up flag records",
                "the engine default True enrolls every Medicare-eligible ACS "
                "person regardless of measured HINS3 coverage",
                "the engine default True enrolls every Head Start-eligible ACS "
                "child aged 3-5",
            ),
            strict=True,
        )
    },
    # microcosm#1022: the income default, 0, drops every ACS recipient's
    # income; staging's separate ASEC-channel pass fills the ACS rows and the
    # donor release carries its own measured or imputed amounts.
    **{
        ("person", column): (
            f"the engine default 0 drops {reason} for every ACS recipient "
            f"({ACS_LOCAL_INCOME_TRANSFER_ISSUE}); re-run staging with the "
            "current builder"
        )
        for column, reason in zip(
            ACS_LOCAL_INCOME_TRANSFER_COLUMNS,
            (
                "child support received, SNAP and SSI unearned income",
                "child support paid, the SNAP child-support deduction",
                "workers' compensation, SNAP and SSI unearned income",
                "non-SSA disability benefits, SNAP and SSI unearned income",
                "401(k) distributions, gross and SNAP unearned income",
                "403(b) distributions, gross and SNAP unearned income",
                "SEP distributions, gross and SNAP unearned income",
                "Keogh distributions, gross and SNAP unearned income",
                "Roth-IRA distributions, SNAP and SSI unearned income",
            ),
            strict=True,
        )
    },
    # microcosm#1022: the SSI disability default, False, fails every ACS
    # person under 65 who is not blind; staging runs the donor's SIPP model on
    # the ACS rows and the donor release carries its own values.
    ("person", ACS_LOCAL_SSI_DISABILITY_COLUMN): (
        "the engine default False fails the SSI disability test for every ACS "
        f"person under 65 who is not blind ({ACS_LOCAL_SSI_DISABILITY_ISSUE}); "
        "re-run staging with the current builder"
    ),
    # microcosm#1022: the SSI and Medicaid take-up default, True, is universal
    # take-up; materialize assigns the ACS rows after an engine pre-pass and
    # the consumer export applies the recorded assignment.
    **{
        ("person", column): (
            f"the engine default is universal {program} take-up "
            f"({ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE}); run the ACS local "
            "SSI/Medicaid take-up stage first"
        )
        for column, program in zip(
            ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS, ("SSI", "Medicaid"), strict=True
        )
    },
    # microcosm#1720: the ACA take-up default, True, is universal take-up of
    # the premium tax credit; the unsubsidized take-up default, True, is
    # universal full-price Marketplace take-up; the plan-ratio default, 1.0,
    # puts every taker on the benchmark plan; and the price-response
    # defaults of policyengine-us 2.180.7 (microcosm#1985) give no price
    # response. Materialize assigns all seven on ACS tax units after an
    # engine pre-pass and the consumer export applies the recorded
    # assignment.
    **{
        ("tax_unit", column): (
            f"the engine default is {meaning} ({ACS_LOCAL_ACA_TAKE_UP_ISSUE}); "
            "run the ACS local ACA take-up stage first"
        )
        for column, meaning in zip(
            ACS_LOCAL_ACA_TAKE_UP_COLUMNS,
            (
                "universal premium tax credit take-up",
                "universal full-price Marketplace take-up where there is no credit",
                "the benchmark plan for every taker",
                "no price response (a draw of -1.0 leaves the take-up flag as it is)",
                "a reference take-up probability of 1",
                "a reference net premium share of 0",
                "a reference co-share of 0",
            ),
            strict=True,
        )
    },
    # microcosm#1154: the WIC take-up default, True, is universal take-up;
    # staging draws the ACS rows' decisions with the national generator and
    # the donor release carries its own.
    ("person", US_WIC_TAKE_UP_COLUMN): (
        "the engine default is universal WIC take-up "
        f"({ACS_LOCAL_WIC_TAKE_UP_ISSUE}); re-run staging with the current "
        "builder"
    ),
    # microcosm#1720: staging maps the ACS rows' marital, military and
    # occupation status from MAR, MIL and OCCP, and the donor release carries
    # its own; the default False would ignore the measured item.
    **{
        ("person", column): (
            "the engine default False ignores the ACS rows' measured MAR, MIL "
            f"or OCCP item ({ACS_LOCAL_STATUS_INPUTS_ISSUE}); re-run staging "
            "with the current builder"
        )
        for column in ACS_LOCAL_STATUS_INPUTS_COLUMNS
    },
    # microcosm#1720: staging runs the donor's self-employed premium
    # attribution on the ACS rows; the defaults (False, 0) deny every ACS
    # person the self-employed health insurance deduction.
    **{
        ("person", column): (
            "the engine default denies every ACS person the self-employed "
            f"health insurance deduction ({ACS_LOCAL_SE_HEALTH_PREMIUMS_ISSUE}); "
            "re-run staging with the current builder"
        )
        for column in ACS_LOCAL_SE_HEALTH_PREMIUM_COLUMNS
    },
    # microcosm#1720: staging draws weeks unemployed and three retirement
    # deferrals on the ACS rows from the donor's ASEC observations.
    **{
        ("person", column): (
            f"the engine default 0 drops {reason} for every ACS person "
            f"({ACS_LOCAL_WEEKS_DEFERRALS_ISSUE}); re-run staging with the "
            "current builder"
        )
        for column, reason in zip(
            ACS_LOCAL_WEEKS_DEFERRALS_COLUMNS,
            (
                "the months of UC receipt (SNAP's work-registration exemption)",
                "traditional 401(k) deferrals, so AGI includes deferred wages",
                "Roth 401(k) deferrals and their saver's credit",
                "Roth IRA contributions and their saver's credit",
            ),
            strict=True,
        )
    },
    # microcosm#1720: staging runs the donor's SIPP voluntary-filing model on
    # the ACS tax units.
    ("tax_unit", ACS_LOCAL_VOLUNTARY_FILING_COLUMN): (
        "the engine default False makes no ACS tax unit a voluntary filer, so "
        "Medicaid's non-filer rules apply to more of them "
        f"({ACS_LOCAL_VOLUNTARY_FILING_ISSUE}); re-run staging with the current "
        "builder"
    ),
    # microcosm#1720: staging runs the donor release's own SIPP tip, CPS ORG
    # wage and SCF car-loan functions on the ACS rows; the defaults deny
    # every ACS worker and household the tip, overtime and car-loan interest
    # deductions (tax years 2025 to 2028) and drop the models' other outputs.
    **{
        ("person", column): (
            f"the engine default {reason} ({ACS_LOCAL_TIPS_ISSUE}); re-run "
            "staging with the current builder"
        )
        for column, reason in zip(
            ACS_LOCAL_TIPS_COLUMNS,
            (
                "0 denies every ACS worker the tip deduction from tax year 2025",
                "0 puts no ACS worker in a Treasury-listed tipped occupation, so "
                "no tips qualify for the deduction",
            ),
            strict=True,
        )
    },
    **{
        ("person", column): (
            f"the engine default {reason} ({ACS_LOCAL_OVERTIME_ISSUE}); re-run "
            "staging with the current builder"
        )
        for column, reason in zip(
            ACS_LOCAL_OVERTIME_COLUMNS,
            (
                "0 ignores the ACS rows' measured race (RAC1P)",
                "False ignores the ACS rows' measured Hispanic origin (HISP)",
                "0 drops the ORG model's hourly wage on every ACS worker",
                "False makes every ACS worker salaried for the overtime "
                "exemption tests",
                "False drops the ORG model's union coverage on every ACS worker",
                "0 denies every ACS worker the overtime deduction from tax year 2025",
            ),
            strict=True,
        )
    },
    **{
        ("household", column): (
            f"the engine default {reason} ({ACS_LOCAL_AUTO_LOANS_ISSUE}); re-run "
            "staging with the current builder"
        )
        for column, reason in zip(
            ACS_LOCAL_AUTO_LOANS_COLUMNS,
            (
                "0 drops the SCF model's car-loan balance on every ACS household",
                "0 drops the SCF model's car-loan interest on every ACS household",
                "0 denies every ACS household the car-loan interest deduction "
                "from tax year 2025",
            ),
            strict=True,
        )
    },
}
NEVER_DEFAULT_FILLED = frozenset(_NEVER_DEFAULT_FILLED_REASONS)

#: The checkpoint file holding the ACS rows' SSI and Medicaid take-up that
#: materialize assigned (microcosm#1022); the consumer export applies it.
ACS_SSI_MEDICAID_TAKE_UP_FILENAME = "acs_local_ssi_medicaid_take_up.npz"
#: Likewise the ACS tax units' ACA take-up and plan ratio (microcosm#1720).
ACS_ACA_TAKE_UP_FILENAME = "acs_local_aca_take_up.npz"
#: Likewise the ACS SPM units' SNAP take-up (microcosm#1712 part B).
ACS_SNAP_TAKE_UP_FILENAME = "acs_local_snap_take_up.npz"


def _formula_owned_columns(base_frame) -> set[str]:
    """The present non-structural columns ``formula_owned_outputs`` classifies
    as engine outputs: what the engine pass holds back."""

    return _formula_owned_column_names(
        {entity: base_frame.table(entity).columns for entity in base_frame.entities}
    )


def _formula_owned_column_names(columns_by_entity) -> set[str]:
    """:func:`_formula_owned_columns` for tables given by their column names."""

    from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

    adapter = PolicyEngineUSEngine()
    structural = set(adapter._structural_columns())
    present = {column for columns in columns_by_entity.values() for column in columns}
    return set(adapter.formula_owned_outputs(present)) - structural


class DeclaredSourceInputNullError(UnregisteredNullError):
    """A declared dataset source input is null or registered for a default fill.

    ``policyengine_us.spm.DATASET_SOURCE_INPUTS`` "does not permit
    synthesizing a default value when data are absent", so no register entry
    can authorize a fill for one.
    """


#: The remedy a staging artifact without the ACS SPM role is told to take.
_DECLARED_SOURCE_INPUT_REMEDY = (
    "Rebuild the ACS multispine staging (tools/build_us_acs_multispine_base.py): "
    "it derives is_spm_independent_minor_role for ACS persons from RELSHIPP on "
    "the staged SPM partition, the household partition with each split-off "
    "adult roommate or other nonrelative heading a unit of their own "
    f"({ACS_LOCAL_SPM_UNIT_ISSUE}) "
    "(microcosm.build.us_runtime.acs_inputs.with_acs_spm_independence_role), "
    "and refuses to register it as a reviewed null. Staging built before that "
    "carries the role only on donor rows."
)


def project_input_only(base_frame, period: int = PERIOD):
    """Hold back every non-input variable so FED SET == ENGINE INPUT SET.

    The multispine pool keeps raw/aggregate source columns alongside leaf
    inputs by design, and pe-core refuses NaN inputs, so every variable that
    is not an engine input is held back from the engine pass using one
    classifier — ``PolicyEngineUSEngine.formula_owned_outputs`` — the same
    complement of ``variables()`` the reviewed-null register is built from.
    Structural columns (ids, membership, weights, geography keys) stay.
    The H5 is never touched. Returns (projected_frame, dropped_by_entity).
    """

    return _without_columns(base_frame, _formula_owned_columns(base_frame))


def _without_columns(base_frame, formula_owned: set[str]):
    """:func:`project_input_only` with the formula-owned columns given.

    Returns (projected_frame, dropped_by_entity): the frame without those of
    ``formula_owned`` its tables hold, and which each table lost.
    """

    from microcosm.frame import copy_for_pandas_writes

    dropped: dict[str, list[str]] = {}
    if not formula_owned:
        return base_frame, dropped
    reduced = {}
    for entity in base_frame.entities:
        table = base_frame.table(entity)
        held = sorted(set(table.columns) & formula_owned)
        if held:
            dropped[entity] = held
            # DataFrame.drop copies each internal block it removes a column
            # from the middle of; deleting from a shallow copy splits the
            # block into views of the same memory instead.
            kept = copy_for_pandas_writes(table)
            for column in held:
                del kept[column]
            reduced[entity] = kept
    # The projection keeps the weights, strata and mass log, but not the metadata.
    projected = base_frame.replace_tables(metadata={}, **reduced)
    return projected, dropped


def _resolve_engine_default(system, column: str):
    """The pe-us variable's own default (never a hardcoded zero)."""

    from enum import Enum

    variable = system.variables.get(column)
    if variable is None:
        raise KeyError(f"{column!r} is not a policyengine-us variable.")
    default = variable.default_value
    if isinstance(default, Enum):
        return default.name, "enum"
    if isinstance(default, (bool, np.bool_)):
        return bool(default), "bool"
    return default, type(default).__name__


def fill_reviewed_nulls(
    frame,
    summary_path: Path,
    manifest_path: Path | None = None,
    period: int = PERIOD,
    *,
    engine=None,
    system=None,
    summary: dict | None = None,
    quiet: bool = False,
):
    """Apply the nullable-artifact contract for the engine pass (H5 untouched).

    Every registered (entity, column) has its NaN filled with the pe-us
    variable's own default; NaN in any engine-input column NOT in the
    register is a hard error with a per-spine diagnostic — an artifact
    defect, surfaced not filled. NaN in a :data:`NEVER_DEFAULT_FILLED`
    column is refused before anything is filled, registered or not. A
    declared dataset source input is never filled: a register that names
    one, or a null one, raises :class:`DeclaredSourceInputNullError`. Nor
    is the ESI employer premium input, registered or not: a null there
    refuses the build. ``engine`` and ``system`` default to the
    PolicyEngine-US adapter and tax-benefit system. ``summary`` is the staging
    summary, if the caller has already read it. ``quiet`` logs nothing,
    for a pass over one household chunk of the frame, whose null counts
    never match the register's.

    Returns the frame with the filled columns, the fills recorded in the
    manifest and the warnings about null counts that differ from the
    register's. ``frame`` itself is unchanged.

    A caller that holds the frame in household batches can run its steps
    itself: read the register and the engine's inputs once
    (:func:`read_reviewed_null_rules`), count the nulls of each table or part
    of one (:func:`count_reviewed_nulls`), decide the fills from all the
    counts (:func:`decide_reviewed_fills`), and fill each table or part
    (:func:`apply_reviewed_fills`), putting each filled table back in its
    frame (``Frame.replace_tables``). Passed the parts in row order, the
    decision raises what the whole-frame fill raises, with the same message.
    A refusal changes no table.
    """

    rules = read_reviewed_null_rules(
        summary_path, engine=engine, system=system, summary=summary
    )
    tables = {entity: frame.table(entity) for entity in frame.entities}
    counts = [
        count_reviewed_nulls(
            entity, table, reviewed_null_origin_tags(entity, table), rules
        )
        for entity, table in tables.items()
    ]
    decision = decide_reviewed_fills(
        counts, rules, manifest_path=manifest_path, period=period, quiet=quiet
    )
    filled_tables = {}
    for entity, table in tables.items():
        fills = decision.fills_of(entity)
        if fills:
            apply_reviewed_fills(table, fills)
            filled_tables[entity] = table
    if filled_tables:
        frame = frame.replace_tables(**filled_tables)
    return frame, decision.entries, decision.drift_warnings


def _refuse_denied_default_fills(null_rows: dict[tuple[str, str], int]) -> None:
    """Refuse nulls in a :data:`NEVER_DEFAULT_FILLED` column, registered or not.

    ``null_rows`` maps (entity, column) pairs to their null counts; it may
    hold other columns, which are left out, and lack a column the tables
    don't hold.
    """

    denied = [
        f"{entity}.{column} ({null_rows[(entity, column)]} null "
        f"rows): {_NEVER_DEFAULT_FILLED_REASONS[(entity, column)]}"
        for entity, column in sorted(NEVER_DEFAULT_FILLED)
        if null_rows.get((entity, column), 0)
    ]
    if denied:
        raise DeniedDefaultFillError(
            f"Refusing to default-fill runtime-owned input(s): {'; '.join(denied)}."
        )


class _ReviewedNullContext:
    """The register, engine inputs and defaults one reviewed-null fill uses."""

    def __init__(self, register, declared, input_names, system) -> None:
        self.register = register
        self.declared = declared
        self.input_names = input_names
        self.system = system


def _default_reviewed_null_engine():
    from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

    return PolicyEngineUSEngine()


def _default_reviewed_null_system():
    from policyengine_us import CountryTaxBenefitSystem

    return CountryTaxBenefitSystem()


def _reviewed_null_context(
    summary_path: Path, *, engine=None, system=None, summary: dict | None = None
) -> _ReviewedNullContext:
    """Read the staging register and the engine's inputs, or refuse.

    ``summary`` is the staging summary, if the caller has already read it.
    Raises ``ValueError`` for a summary without a register and
    :class:`DeclaredSourceInputNullError` for a register naming a declared
    dataset source input.
    """

    from microcosm.build.us_runtime.spm_independence_role import (
        us_declared_dataset_source_inputs,
    )

    if summary is None:
        summary = json.loads(Path(summary_path).read_text())
    register = {
        (entry["entity"], entry["column"]): entry
        for entry in summary.get("reviewed_engine_input_nulls", [])
    }
    if not register:
        raise ValueError(
            f"{summary_path} carries no reviewed_engine_input_nulls register; "
            "cannot apply the nullable-artifact engine-pass contract."
        )
    if engine is None:
        engine = _default_reviewed_null_engine()
    if system is None:
        system = _default_reviewed_null_system()
    declared = us_declared_dataset_source_inputs(engine)
    registered_declared = sorted(
        f"{entity}.{column}" for entity, column in register if column in declared
    )
    if registered_declared:
        raise DeclaredSourceInputNullError(
            f"{summary_path} registers declared dataset source input(s) "
            f"{registered_declared} for a default fill; policyengine_us.spm "
            "forbids synthesizing them. " + _DECLARED_SOURCE_INPUT_REMEDY
        )
    return _ReviewedNullContext(register, declared, set(engine.variables()), system)


class ReviewedNullRules(NamedTuple):
    """What counting reviewed nulls and deciding their fills read.

    ``context`` is the staging register with the engine's inputs, defaults and
    value types. If reading them was refused, it is ``None`` and ``refusal``
    is the exception, which :func:`decide_reviewed_fills` raises after the
    refusals that come before it.
    """

    context: _ReviewedNullContext | None
    refusal: Exception | None


def read_reviewed_null_rules(
    summary_path: Path, *, engine=None, system=None, summary: dict | None = None
) -> ReviewedNullRules:
    """Read the register and the engine's inputs, and refuse nothing yet."""

    try:
        context = _reviewed_null_context(
            summary_path, engine=engine, system=system, summary=summary
        )
    except Exception as refusal:
        return ReviewedNullRules(context=None, refusal=refusal)
    return ReviewedNullRules(context=context, refusal=None)


def reviewed_null_origin_tags(entity: str, table):
    """The table's origin tag column, or ``None`` when it has none."""

    tag = spine_column(entity)
    return table[tag] if tag in table.columns else None


def _missing_rows_by_spine(missing: np.ndarray, tags) -> dict[str, int]:
    """Null rows per origin tag, sorted by tag, nonzero counts only.

    ``missing`` is a Boolean vector aligned with ``tags``, the table's origin
    tag column (``None`` when the table has none).
    """

    if tags is None:
        return {}
    counts = {}
    for spine in sorted(map(str, tags.dropna().unique())):
        # A missing tag never matches, as with pandas' three-valued ``&``.
        matches = tags.eq(spine).fillna(False).to_numpy(dtype=bool)
        count = int((missing & matches).sum())
        if count:
            counts[str(spine)] = count
    return counts


class ReviewedNullCount(NamedTuple):
    """One column's null rows, in one table or summed over parts of it."""

    rows: int
    missing_rows: int
    #: Null rows per origin tag, sorted by tag, nonzero counts only.
    missing_rows_by_spine: dict[str, int]
    #: The first exception that filling the column raised, if any.
    fill_failure: Exception | None

    def plus(self, later: ReviewedNullCount) -> ReviewedNullCount:
        tags = sorted({*self.missing_rows_by_spine, *later.missing_rows_by_spine})
        return ReviewedNullCount(
            rows=self.rows + later.rows,
            missing_rows=self.missing_rows + later.missing_rows,
            missing_rows_by_spine={
                tag: self.missing_rows_by_spine.get(tag, 0)
                + later.missing_rows_by_spine.get(tag, 0)
                for tag in tags
            },
            fill_failure=(
                later.fill_failure if self.fill_failure is None else self.fill_failure
            ),
        )


def count_reviewed_nulls(
    entity: str,
    columns: pd.DataFrame | Mapping[str, object],
    tags,
    rules: ReviewedNullRules,
) -> dict[tuple[str, str], ReviewedNullCount]:
    """Count the nulls of one table, or of some of its rows or columns.

    ``columns`` is a table, or a mapping of column names to values, and
    ``tags`` is the origin tag column for the same rows, or ``None``. Counts
    each column that :func:`decide_reviewed_fills` reads: the engine inputs,
    and the columns whose nulls it refuses before anything else (the
    :data:`NEVER_DEFAULT_FILLED` and ESI premium columns). Each registered
    column's fill is also tried on these rows, whether or not they hold a
    null, because the column is filled on every row once any row of the
    table has one. Changes nothing and refuses nothing.
    """

    context = rules.context
    counts = {}
    for column in columns:
        if not (
            (entity, column) in NEVER_DEFAULT_FILLED
            or (entity == "person" and column in US_ESI_PREMIUMS_OUTPUT_COLUMNS)
            or (context is not None and column in context.input_names)
        ):
            continue
        values = columns[column]
        if not isinstance(values, pd.Series):
            values = pd.Series(values, copy=False)
        missing = values.isna().to_numpy(dtype=bool)
        missing_rows = int(missing.sum())
        counts[(entity, column)] = ReviewedNullCount(
            rows=len(values),
            missing_rows=missing_rows,
            missing_rows_by_spine=(
                _missing_rows_by_spine(missing, tags) if missing_rows else {}
            ),
            fill_failure=_reviewed_fill_failure(entity, column, values, context),
        )
    return counts


def _reviewed_fill_failure(
    entity: str, column: str, values, context: _ReviewedNullContext | None
) -> Exception | None:
    """The exception a registered column's fill raises on ``values``, if any.

    The tracebacks of it and of every exception chained to it are dropped,
    because their frames would keep the rows being counted in memory until
    the decision; a note names the column instead.
    """

    if (
        context is None
        or column not in context.input_names
        or column in context.declared
        or (entity, column) not in context.register
    ):
        return None
    try:
        fill, _kind = _registered_fill(column, context)
        _reviewed_filled_values(values, fill)
    except Exception as error:
        error.add_note(f"Raised by the reviewed-null fill of {entity}.{column}.")
        return _without_tracebacks(error)
    return None


def _without_tracebacks(error: BaseException) -> BaseException:
    """``error``, with its traceback and those of every exception chained to
    it dropped, for an error kept to be raised later: their frames would keep
    what the raising code held in memory until then."""

    pending, seen = [error], set()
    while pending:
        chained = pending.pop()
        if chained is None or id(chained) in seen:
            continue
        seen.add(id(chained))
        chained.__traceback__ = None
        pending += [chained.__cause__, chained.__context__]
    return error


class ReviewedFill(NamedTuple):
    """The engine default a column's nulls take, and the type it is cast to.

    ``value_type`` is ``bool``, ``int``, ``float``, or ``None`` for a variable
    of another type, whose column keeps the type the fill gives it.
    """

    fill_value: object
    value_type: type | None


class ReviewedFillDecision(NamedTuple):
    """The decided fills of every table, and what the manifest records."""

    #: Entity -> column -> fill, for each table with a column to fill.
    fills: dict[str, dict[str, ReviewedFill]]
    entries: list[dict]
    drift_warnings: list[dict]

    def fills_of(self, entity: str) -> Mapping[str, ReviewedFill]:
        """One table's fills, empty for a table with nothing to fill."""

        return self.fills.get(entity, {})


def _registered_fill(
    column: str, context: _ReviewedNullContext
) -> tuple[ReviewedFill, str]:
    """The fill of an engine input, and the kind of its default."""

    fill_value, kind = _resolve_engine_default(context.system, column)
    value_type = getattr(context.system.variables[column], "value_type", None)
    if value_type not in (bool, int, float):
        value_type = None
    return ReviewedFill(fill_value, value_type), kind


def decide_reviewed_fills(
    counts: Iterable[Mapping[tuple[str, str], ReviewedNullCount]],
    rules: ReviewedNullRules,
    *,
    manifest_path: Path | None = None,
    period: int = PERIOD,
    quiet: bool = False,
) -> ReviewedFillDecision:
    """Decide every table's fills at once, or refuse.

    ``counts`` holds what :func:`count_reviewed_nulls` returned for each table
    or part of one; a column's counts are summed here. The tables are taken
    in the order the counts first name them, and each table's columns by
    name. Refuses, in this order: a null in a :data:`NEVER_DEFAULT_FILLED`
    column; an unassigned ESI premium; the error, if any, that reading the
    rules raised (a missing or unreadable summary, a summary without a
    register, a register naming a declared source input, or an engine that
    fails to list its variables); and then, among the registered columns with
    nulls in that order, the first whose variable the tax-benefit system
    lacks (``KeyError``), whose register entry has no ``missing_rows`` that
    converts to an integer (``KeyError`` or ``ValueError``), or whose fill
    fails. Then it writes the manifest, if given a path, and refuses a null in
    an unregistered or declared input.
    """

    totals: dict[tuple[str, str], ReviewedNullCount] = {}
    for part in counts:
        for key, count in part.items():
            totals[key] = totals[key].plus(count) if key in totals else count
    null_rows = {key: count.missing_rows for key, count in totals.items()}

    _refuse_denied_default_fills(null_rows)
    # microcosm#454: the staging build transfers the ESI employer premium onto
    # the ACS spine and holds it to the donor rows' scale, so every row of a
    # current staging frame carries it. A null means a staging H5 built before
    # that, or a diagnostic one that waived it (--allow-esi-premium-gaps).
    # Refuse before any fill: a registered null here would become a silent
    # zero on the ACS spine.
    refuse_us_esi_premium_nulls(
        {
            column: null_rows.get(("person", column), 0)
            for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS
        },
        consumer="ACS local release (fill_reviewed_nulls)",
    )
    if rules.refusal is not None:
        raise rules.refusal

    context = rules.context
    fills: dict[str, dict[str, ReviewedFill]] = {}
    entries, drift_warnings, violations = [], [], []
    for entity in dict.fromkeys(table for table, _column in totals):
        for column in sorted(name for table, name in totals if table == entity):
            count = totals[(entity, column)]
            if column not in context.input_names or not count.missing_rows:
                continue
            declared = column in context.declared
            if declared or (entity, column) not in context.register:
                violations.append(
                    {
                        "entity": entity,
                        "column": column,
                        "missing_rows": count.missing_rows,
                        "rows": count.rows,
                        "missing_rows_by_spine": count.missing_rows_by_spine,
                        "declared_dataset_source_input": declared,
                    }
                )
                continue
            fill, kind = _registered_fill(column, context)
            recorded = int(context.register[(entity, column)]["missing_rows"])
            if count.fill_failure is not None:
                raise count.fill_failure
            fills.setdefault(entity, {})[column] = fill
            entry = {
                "entity": entity,
                "column": column,
                "filled_rows": count.missing_rows,
                "rows": count.rows,
                "fill_value": repr(fill.fill_value),
                "fill_kind": kind,
                "register_missing_rows": recorded,
                "missing_rows_by_spine": count.missing_rows_by_spine,
            }
            entries.append(entry)
            if count.missing_rows != recorded:
                drift_warnings.append(
                    {**entry, "warning": "actual null count differs from register"}
                )
    _finish_reviewed_null_fills(
        entries,
        drift_warnings,
        violations,
        register_entries=len(context.register),
        manifest_path=manifest_path,
        period=period,
        quiet=quiet,
    )
    return ReviewedFillDecision(fills, entries, drift_warnings)


def apply_reviewed_fills(table, fills: Mapping[str, ReviewedFill]) -> None:
    """Fill the decided columns of one table, or of some of its rows, in place.

    ``fills`` is the entity's part of the decision
    (:meth:`ReviewedFillDecision.fills_of`). Each filled column is assigned to
    ``table`` itself. A table taken from a frame (``Frame.table``) is a new
    DataFrame that such an assignment changes without changing the frame, so
    put the filled table back with ``Frame.replace_tables``.
    Each column ends as it does when the whole table is filled, also where
    these rows hold no null (:func:`_reviewed_filled_values`), so that every
    household batch ends with the same values and types.
    """

    for column, fill in fills.items():
        table[column] = _reviewed_filled_values(table[column], fill)


def _reviewed_filled_values(values, fill: ReviewedFill):
    """``values`` filled and converted as in the whole column that holds them.

    Filling a column that holds a null can change its type, for example a
    number column to object for a text or Boolean default, before the
    conversion to the variable's type. Values without a null, such as one
    household batch of that column, first take the type a filled null of the
    column gets, so that they convert, or fail to, as the whole column does.
    NumPy floats converted to a Boolean or float variable skip that step and
    its null check: they give the same values either way, and the object type
    costs about 20 times as much to convert.
    """

    same_either_way = (
        fill.value_type in (bool, float)
        and not isinstance(values.dtype, pd.api.extensions.ExtensionDtype)
        and values.dtype.kind == "f"
    )
    if not same_either_way and not values.isna().any():
        null = values.iloc[:0].reset_index(drop=True).reindex([0])
        filled_type = _filled_values(null, fill.fill_value, None).dtype
        if filled_type != values.dtype:
            values = values.astype(filled_type)
    return _filled_values(values, fill.fill_value, fill.value_type)


def _filled_values(values, fill_value, value_type):
    """``values`` with nulls set to ``fill_value``, cast to the variable's type."""

    if (
        isinstance(fill_value, bool | np.bool_)
        and isinstance(values.dtype, pd.api.extensions.ExtensionDtype)
        and values.dtype.kind in "iuf"
    ):
        # A nullable integer or float column refuses a fill with False or True,
        # so the default fills as the number it equals. The cast to the
        # variable's type below then gives what a NumPy float column gets.
        fill_value = int(fill_value)
    filled = values.fillna(fill_value)
    if value_type is bool:
        filled = filled.astype(bool)
    elif value_type is int:
        filled = filled.astype(np.int64)
    elif value_type is float:
        filled = filled.astype(np.float64)
    return filled


def _finish_reviewed_null_fills(
    fills: list,
    drift_warnings: list,
    violations: list,
    *,
    register_entries: int,
    manifest_path: Path | None,
    period: int,
    quiet: bool = False,
) -> None:
    """Write the fill manifest, log the fills, and refuse any violation.

    ``quiet`` logs nothing; violations are refused either way.
    """

    if manifest_path is not None:
        Path(manifest_path).write_text(
            json.dumps(
                {
                    "period": period,
                    "register_entries": register_entries,
                    "columns_filled": len(fills),
                    "total_values_filled": sum(f["filled_rows"] for f in fills),
                    "count_mismatch_warnings": drift_warnings,
                    "unregistered_violations": violations,
                    "fills": fills,
                },
                indent=2,
            )
        )
    if not quiet:
        log(
            f"reviewed-null fill: {len(fills)} registered column(s), "
            f"{sum(f['filled_rows'] for f in fills):,} values (engine pass only)"
        )
        for drift in drift_warnings:
            log(
                f"  WARNING count drift {drift['entity']}.{drift['column']}: "
                f"actual {drift['filled_rows']} vs register "
                f"{drift['register_missing_rows']}"
            )
    if violations:
        detail = "; ".join(
            f"{v['entity']}.{v['column']} ({v['missing_rows']} null rows, "
            f"by spine {v['missing_rows_by_spine']})"
            for v in violations
        )
        message = (
            f"{len(violations)} engine-input column(s) carry NaN but are NOT "
            "in the reviewed_engine_input_nulls register — artifact defect, "
            f"refusing to fill: {detail}"
        )
        if any(v["declared_dataset_source_input"] for v in violations):
            raise DeclaredSourceInputNullError(
                f"{message}. A declared dataset source input may not be "
                "defaulted. " + _DECLARED_SOURCE_INPUT_REMEDY
            )
        raise UnregisteredNullError(message)


class MaterializedSurface:
    """The sparse admin surface one engine pass produced."""

    def __init__(
        self,
        matrix,
        compiled_specs,
        chunk_stats,
        district_split_check,
        workers: dict[str, object] | None = None,
    ) -> None:
        #: (compiled specs x households) CSR, float32 data, declared order.
        self.matrix = matrix
        self.compiled_specs = compiled_specs
        self.chunk_stats = chunk_stats
        #: The district rows split from their state parents, and the first
        #: chunk's direct check of one district row of each concept.
        self.district_split_check = district_split_check
        #: How the chunks ran: the worker plan's record and, for a pooled
        #: run, the pool's report; ``None`` when no plan was given.
        self.workers = workers

    @property
    def names(self) -> list[str]:
        return [spec.measure for spec in self.compiled_specs]


def _household_codes(release_tool, households, column: str) -> np.ndarray:
    return np.asarray(
        release_tool._integer_geography_codes(
            households[column].to_numpy(), column=column
        ),
        dtype=np.int64,
    )


def _needs_county_soi_support(args, geographies) -> bool:
    """Whether minimum support must give county SOI rows support too.

    Only a county SOI surface (``--soi-mode state_county`` with county
    geography) builds county AGI rows, and ``--county-min-support 0`` turns
    minimum support off altogether (microcosm#1661).
    """

    return (
        getattr(args, "soi_mode", None) == SOI_MODE_STATE_COUNTY
        and "county" in geographies
        and int(getattr(args, "county_min_support", 0) or 0) > 0
    )


def _soi_filed_agi(simulation, period: int) -> tuple[np.ndarray, np.ndarray]:
    """Each tax unit's ID and its AGI where it files a return, 0 where it does
    not, as the state SOI row masks it."""

    tax_unit_ids = np.asarray(simulation.calculate("tax_unit_id", period))
    filers = np.asarray(simulation.calculate(SOI_FILER_VARIABLE, period), dtype=bool)
    agi = np.asarray(
        simulation.calculate("adjusted_gross_income", period), dtype=np.float64
    )
    return tax_unit_ids, agi * filers


def _household_soi_agi(
    frame, tax_unit_ids: np.ndarray, filed_agi: np.ndarray
) -> np.ndarray:
    """Sum each tax unit's filed AGI into its household, as the state SOI row
    does; refuse tax units in another order than the frame's."""

    import build_us_fiscal_refresh_release as fiscal

    if not np.array_equal(
        tax_unit_ids, frame.table("tax_unit")["tax_unit_id"].to_numpy()
    ):
        raise RuntimeError("The AGI pass's tax_unit_id order differs from the frame.")
    return fiscal._collapse_tax_unit(
        filed_agi,
        fiscal._tax_unit_to_household_positions(frame),
        frame.n("household"),
    )


def _soi_agi_by_household(frame, simulation, period: int) -> np.ndarray:
    """Mask each tax unit before the same household sum as the state SOI row."""

    return _household_soi_agi(frame, *_soi_filed_agi(simulation, period))


def _soi_agi_batch(
    part, *, period: int, batch: int, batches: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One household batch of the county AGI pass on policyengine-us.

    Returns the household IDs and tax-unit IDs the engine read, in its order,
    and each tax unit's filed AGI (:func:`_soi_filed_agi`). The engine is
    checked for population aggregates and released before this returns.
    :func:`_chunked_soi_agi` checks both ID orders against the batch frame.
    """

    import build_us_fiscal_refresh_release as fiscal
    from policyengine_us import Microsimulation

    simulation = Microsimulation(
        dataset=fiscal._dataset_from_frame(
            part, assert_no_formula_owned_columns=False, period_only=True
        )
    )
    with checked_batch_engine(
        simulation,
        refuse_population_aggregates=True,
        batch=batch,
        batches=batches,
        work="county SOI AGI",
        remedy=INPUT_PASS_POPULATION_AGGREGATE_REMEDY,
    ):
        household_ids = np.asarray(simulation.calculate("household_id", period))
        tax_unit_ids, filed_agi = _soi_filed_agi(simulation, period)
    return household_ids, tax_unit_ids, filed_agi


def _household_agi(
    frame,
    staging,
    summary_path: Path,
    *,
    staging_h5: Path,
    hh_chunk: int = county_surface.DEFAULT_MATERIALIZE_HH_CHUNK,
    batch: int = county_surface.DEFAULT_MATERIALIZE_BATCH,
    period: int = PERIOD,
    summary: dict | None = None,
) -> np.ndarray:
    """Each household's AGI as the state SOI AGI row stores it, before the
    engine pass (microcosm#1661).

    Sum AGI over filed returns, including PTC-only filers (microcosm#1644).
    ``frame`` holds the columns materialize loads (:func:`_materialize_columns`),
    and ``staging`` is the staging H5 ``staging_h5``, open to be read some
    households at a time (:func:`_open_staging_households`). Each chunk of up
    to ``hh_chunk`` households, in household table order, is given every
    column the file stores for its rows (:func:`_with_stored_columns`,
    tracker task 3.1 · 8), then projected and filled on its own, as the
    engine pass projects and fills it, before its batches are computed.
    ``summary`` is the staging summary, if the caller has already read it.

    Minimum support uses these sums before moving households. The reviewed
    local sales tax and refundable CTC paths through tax liability affect
    units already required to file (acs_local_reviewed_fill_consumers.yaml,
    lines 150–156 and 1035–1045). That does not rule out every change in
    filing. If a move leaves a county SOI row empty, attach_surface refuses it.
    """

    from policyengine_us import CountryTaxBenefitSystem

    from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

    engine = PolicyEngineUSEngine()
    system = CountryTaxBenefitSystem()
    require_soi_filer_inputs(system, frame.table("tax_unit"))

    def prepare(chunk):
        chunk = _with_stored_columns(staging, chunk, staging_h5=staging_h5)
        projected, _held = project_input_only(chunk, period=period)
        del chunk
        projected, _fills, _drift = fill_reviewed_nulls(
            projected,
            summary_path,
            manifest_path=None,
            period=period,
            engine=engine,
            system=system,
            summary=summary,
            quiet=True,
        )
        return projected

    started = time.time()
    agi = _chunked_soi_agi(
        frame, period=period, hh_chunk=hh_chunk, batch=batch, prepare_chunk=prepare
    )
    log(
        f"household AGI for county SOI support: {len(agi)} households, "
        f"{int((agi.astype(np.float32) != 0).sum())} with a nonzero AGI "
        f"({time.time() - started:.1f}s)"
    )
    return agi


def _chunked_soi_agi(frame, *, period, hh_chunk, batch, prepare_chunk=None):
    """Run bounded simulations for R2 or the pre-check's already filled frame.

    Each batch runs in :func:`_soi_agi_batch`; this checks that the engine
    read the batch's households and tax units in the frame's order before
    summing each tax unit's filed AGI into its household.
    """

    if min(hh_chunk, batch) <= 0:
        raise ValueError("--hh-chunk and --batch must be positive for county SOI AGI.")
    household_ids = frame.table("household")["household_id"].to_numpy()
    n_households = len(household_ids)
    positions = pd.Index(household_ids)
    if not positions.is_unique:
        raise ValueError("Household ids must be unique.")
    person_position = positions.get_indexer(
        frame.table("person")["person_household_id"].to_numpy()
    )
    if (person_position < 0).any():
        raise RuntimeError(
            "person rows reference household ids absent from the household "
            "table; frame is invalid."
        )
    if n_households > min(hh_chunk, batch):
        assert_group_entities_nest_in_households(frame)
        assert_medicaid_claiming_tax_units_local(frame, work="county SOI AGI")
    agi = np.zeros(n_households, dtype=np.float64)
    for low in range(0, n_households, hh_chunk):
        high = min(low + hh_chunk, n_households)
        chunk = frame.select((person_position >= low) & (person_position < high))
        if prepare_chunk is not None:
            chunk = prepare_chunk(chunk)
        batches = tuple(household_position_batches(high - low, batch))
        for number, rows in enumerate(batches, start=1):
            part = (
                chunk
                if len(batches) == 1
                else select_households_by_position(chunk, rows)
            )
            batch_household_ids, tax_unit_ids, filed_agi = _soi_agi_batch(
                part, period=period, batch=number, batches=len(batches)
            )
            if not np.array_equal(batch_household_ids, household_ids[low + rows]):
                raise RuntimeError(
                    "The AGI pass's household_id order differs from the frame."
                )
            agi[low + rows] = _household_soi_agi(part, tax_unit_ids, filed_agi)
            del batch_household_ids, tax_unit_ids, filed_agi, part
            collect_batch_garbage()
        del chunk
        collect_pass_garbage()
    return agi


def _check_split_district_rows(
    check_specs,
    compiled,
    plan,
    children,
    split,
    target_rows: StoredTargetRows,
    target_households,
    *,
    index_of,
) -> dict:
    """The first chunk: each district row it materialized directly (its target
    row in ``target_rows``) against the row split from its parent, bit for bit.

    A district row and its parent have one materialization (the compile
    refuses a block otherwise), so they compile together or not at all.
    """

    row_of = {index: row for row, (index, _parent, _district) in enumerate(children)}
    parent_of = {index: parent for index, parent, _district in plan.children}
    n_chunk = split.shape[1]
    checked = []
    for spec in check_specs:
        index = index_of[spec.name]
        parent = plan.declared[parent_of[index]]
        if (spec.name in compiled) != (index in row_of):
            raise RuntimeError(
                f"District row {spec.name} and its parent {parent.name} do not "
                "both materialize; the compile gives them one materialization."
            )
        if index not in row_of:
            continue
        direct = household_values(
            target_rows, spec.measure, household=target_households
        )
        direct32 = direct.astype(np.float32)
        start, end = split.indptr[row_of[index]], split.indptr[row_of[index] + 1]
        stored = np.zeros(n_chunk, dtype=np.float32)
        stored[split.indices[start:end]] = split.data[start:end]
        if not np.array_equal(stored, direct32):
            differing = int((stored != direct32).sum())
            raise RuntimeError(
                f"District row {spec.name} materialized directly differs from "
                f"its parent {parent.name} on the district's households "
                f"({differing} household(s)); the split is not exact for this "
                "surface."
            )
        checked.append(
            {
                "target": spec.name,
                "parent": parent.name,
                "nonzero_households": int(np.count_nonzero(direct)),
            }
        )
    return {
        "checked_district_rows": len(checked),
        "checked_nonzero_households": sum(
            entry["nonzero_households"] for entry in checked
        ),
        "compared": "split CSR row vs direct materialization",
        "all_equal": True,
        "checked": checked,
    }


#: The SHA-256 of the bytes this tool runs. A materialize pool worker loads
#: the tool itself, with the release tools' shared worker loader, and refuses
#: one whose bytes differ (``target_compilation_pool.start_release_tool_worker``).
_LOCAL_TOOL_SHA256 = (
    globals().get("__loaded_sha256__")
    or hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
)


def _different_measure_set(chunk_index: int, compiled, expected) -> str:
    return (
        f"chunk {chunk_index} compiled a different measure set "
        f"({len(compiled)} vs {len(expected)}); refusing to assemble."
    )


def _split_children(plan, compiled_names) -> tuple[tuple[int, int, int], ...]:
    """The district rows on the surface: those whose state parent compiled.

    A district row and its parent have one materialization, so a district row
    whose parent did not compile is left out with it.
    """

    return tuple(
        child
        for child in plan.children
        if plan.declared[child[1]].name in compiled_names
    )


def _materialize_chunk(
    release_tool,
    plan,
    chunk,
    *,
    batch: int,
    refuse_population_aggregates,
    expected_compiled_names=None,
):
    """Run one prepared household chunk through the engine.

    Returns what the chunk adds to the target matrix and to the checks
    (``LocalMaterializeChunkResult``), the same in the materialize process (a
    serial run) and in a pool worker. The chunk's district rows are their
    state parents' stored rows on each district's households
    (``us_acs_local_cd_surface.split_district_rows``, microcosm#1760), and
    chunk 0 also compares one directly materialized district row of each
    concept with its split row.

    ``expected_compiled_names``, chunk 0's compiled targets, refuses a later
    chunk of a serial run that compiled others before its matrix entries are
    built; a pooled run compares them as the results come back.
    """

    from microcosm.build.us_runtime.local_materialize_pool import (
        LocalMaterializeChunkResult,
    )

    started = time.time()
    chunk_index, low = chunk.chunk_index, chunk.low
    n_chunk = len(chunk.household_ids)
    sub_frame = chunk.frame
    chunk_households = sub_frame.table("household")
    district_codes = None
    if plan.children:
        district_codes = _household_codes(
            release_tool, chunk_households, "congressional_district_geoid"
        )
    check_specs = (
        cd_surface.district_check_specs(plan, district_codes)
        if chunk_index == 0 and plan.children
        else ()
    )
    (
        target_frame,
        target_rows,
        compiled_registry,
        _,
    ) = release_tool._materialize_target_frame_and_rows(
        sub_frame,
        plan.engine_specs + check_specs,
        maximum_microsim_batch_size=batch,
        refuse_population_aggregates=refuse_population_aggregates,
    )
    compiled = {spec.name for spec in compiled_registry.specs}
    compiled_names = frozenset(compiled - {spec.name for spec in check_specs})
    if (
        expected_compiled_names is not None
        and compiled_names != expected_compiled_names
    ):
        raise RuntimeError(
            _different_measure_set(chunk_index, compiled_names, expected_compiled_names)
        )
    target_households = target_frame.table("household")
    got_ids = target_households["household_id"].to_numpy()
    if len(got_ids) != n_chunk or not np.array_equal(got_ids, chunk.household_ids):
        raise RuntimeError(
            f"chunk {chunk_index} household order/id mismatch; refusing to assemble."
        )
    children = _split_children(plan, compiled_names)
    parents = sorted({parent for _index, parent, _district in children})
    parent_rows = set(parents)
    stored_parents = {}
    assembler = cd_surface.SparseTargetAssembler(plan.n_rows, low + n_chunk)
    for index, measure in plan.direct_rows:
        if plan.declared[index].name in compiled_names:
            stored = assembler.add_column(
                index,
                low,
                household_values(target_rows, measure, household=target_households),
                name=plan.declared[index].name,
            )
            if index in parent_rows:
                stored_parents[index] = stored
    direct_check = None
    if children:
        split = cd_surface.split_district_rows(
            [plan.declared[parent] for parent in parents],
            cd_surface.stored_rows(
                [stored_parents[parent] for parent in parents], n_chunk
            ),
            [plan.declared[index] for index, _parent, _district in children],
            district_codes,
            household_ids=chunk.household_ids,
        )
        assembler.add_rows(
            split, [index for index, _parent, _district in children], low
        )
        if check_specs:
            direct_check = _check_split_district_rows(
                check_specs,
                compiled,
                plan,
                children,
                split,
                target_rows,
                target_households,
                index_of={spec.name: index for index, spec in enumerate(plan.declared)},
            )
    matrix_parts = assembler.parts()
    del target_frame, target_rows, compiled_registry, target_households
    del sub_frame, assembler
    return LocalMaterializeChunkResult(
        chunk_index=chunk_index,
        households=n_chunk,
        compiled_names=compiled_names,
        matrix_parts=matrix_parts,
        direct_check=direct_check,
        wall_seconds=time.time() - started,
        worker_pid=os.getpid(),
        footprint_bytes=None,
    )


class _ChunkAssembly:
    """The materialize process's side of the chunks: adds each chunk's matrix
    entries and check counts in chunk order, as a serial run always has."""

    def __init__(self, plan, n_households: int, n_chunks: int) -> None:
        self.plan = plan
        self.n_chunks = n_chunks
        self.assembler = cd_surface.SparseTargetAssembler(plan.n_rows, n_households)
        self.compiled_names = None
        self.district_split_check: dict[str, object] = {
            "district_rows": len(plan.children),
            "district_rows_materialized_directly": sum(
                1
                for index, _measure in plan.direct_rows
                if cd_surface.is_cd_soi_spec(plan.declared[index])
            ),
        }
        self.chunk_stats: list[dict[str, object]] = []

    def add(self, result, stat: dict[str, object]) -> None:
        if self.compiled_names is None:
            self.compiled_names = result.compiled_names
        elif result.compiled_names != self.compiled_names:
            raise RuntimeError(
                _different_measure_set(
                    result.chunk_index, result.compiled_names, self.compiled_names
                )
            )
        self.assembler.add_parts(result.matrix_parts)
        if result.direct_check is not None:
            self.district_split_check.update(result.direct_check)
        self.chunk_stats.append(stat)
        log(
            f"materialize chunk {result.chunk_index + 1}/{self.n_chunks}: "
            f"{stat['wall_s']}s"
        )

    def surface(self, workers) -> MaterializedSurface:
        plan = self.plan
        compiled_names = self.compiled_names or frozenset()
        by_name = {spec.name: spec for spec in plan.declared}
        matrix = self.assembler.to_csr()
        children = _split_children(plan, compiled_names)
        split_rows = {index for index, _parent, _district in children}
        self.district_split_check.update(
            {
                "district_rows_split": len(split_rows),
                "parents": len({parent for _index, parent, _district in children}),
            }
        )
        keep = [
            index
            for index, spec in enumerate(plan.declared)
            if spec.name in compiled_names or index in split_rows
        ]
        compiled_specs = [by_name[plan.declared[index].name] for index in keep]
        if len(keep) != plan.n_rows:
            matrix = sparse_rows(matrix, keep)
        return MaterializedSurface(
            matrix,
            compiled_specs,
            self.chunk_stats,
            self.district_split_check,
            workers,
        )


#: The start of the name of each materialize run's chunk directory in the
#: checkpoint directory; the fixed directory of runs before tracker task
#: 3.1 · 4a has this name.
MATERIALIZE_CHUNK_DIRECTORY_PREFIX = "materialize_chunks"
#: How the chunk files name the work and the process that wrote them in a
#: refusal (``HouseholdBatchFiles``).
_MATERIALIZE_CHUNK_FILE_LABEL = "The materialize stage's engine pass"
_MATERIALIZE_CHUNK_FILE_WRITER = "materialize process"


class _MaterializeChunks:
    """The household chunks of one materialize run, in files (tracker task
    3.1 · 8).

    Made by :func:`prepare_materialize_chunks`. A context manager. Entering
    it writes each chunk of up to ``hh_chunk`` of the frame's households,
    with every column the open staging H5 stores for its rows and without
    the formula-owned columns, to a household batch file of its own
    (:class:`_StagingBatchFiles`), in a new directory inside
    ``batch_parent`` whose name starts with
    :data:`MATERIALIZE_CHUNK_DIRECTORY_PREFIX`. The same read counts every
    chunk's nulls in every column and tries each registered column's fill
    on it; then the reviewed-null fills are decided from the summed counts
    (:func:`decide_reviewed_fills`, which writes ``fills_manifest_path`` and
    refuses what the whole-frame fill refused, a fill that fails first, in
    fill order), a refusal of the chunks' nesting checks is raised, and the
    frame and the reader are dropped. :meth:`materialize` then plans the
    chunks' pool, and each chunk, in a pool worker or in this process, is
    read from its file and filled before policyengine-us runs
    (:class:`_LocalMaterializeWorker`). Leaving the context removes the
    directory, also when the run fails, and so does a failure while
    entering it, so a chunk file exists only inside the context.
    (``do_materialize`` removes the directories a killed run left before its
    first step.)
    """

    def __init__(
        self,
        *,
        frame,
        staging,
        staging_h5: Path,
        formula_owned: set[str],
        summary_path: Path,
        summary: dict | None,
        fills_manifest_path: Path | None,
        period: int,
        plan: cd_surface.DistrictSplitPlan,
        specs: Sequence[TargetSpec],
        hh_chunk: int,
        batch: int,
        workers: _LocalPoolPlanning | None,
        batch_parent: Path,
        worker_setup: Callable[[ModuleType], None] | None,
        engine_version: str | tuple[str, str],
        report_pool: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self._frame = frame
        self._staging = staging
        self._staging_h5 = Path(staging_h5)
        self._formula_owned = formula_owned
        self._summary_path = summary_path
        self._summary = summary
        self._fills_manifest_path = fills_manifest_path
        self._period = period
        self._plan = plan
        self._specs = specs
        self._hh_chunk = hh_chunk
        self._batch = batch
        self._workers = workers
        self._batch_parent = Path(batch_parent)
        self._worker_setup = worker_setup
        self._engine_version = engine_version
        self._report_pool = report_pool
        # A copy: a view would keep the frame's household columns in memory
        # after the frame is dropped.
        self._household_ids = frame.table("household")["household_id"].to_numpy().copy()
        self._n_chunks = (len(self._household_ids) + hh_chunk - 1) // hh_chunk
        self._files: HouseholdBatchFiles | None = None
        self._directory: tuple[Path, Path | None] | None = None
        self._fills: dict[str, dict[str, tuple[object, type | None]]] | None = None
        self._refuse: bool | None = None

    def __enter__(self) -> _MaterializeChunks:
        import build_us_fiscal_refresh_release as release_tool

        frame, self._frame = self._frame, None
        staging, self._staging = self._staging, None
        if frame is None:
            raise RuntimeError("A materialize run's chunks are written once.")
        try:
            rules = read_reviewed_null_rules(self._summary_path, summary=self._summary)
            chunk_set = _StagingBatchFiles(
                staging,
                frame,
                staging_h5=self._staging_h5,
                mask=np.ones(frame.n("person"), dtype=bool),
                hh_chunk=self._hh_chunk,
                batch_parent=self._batch_parent,
                formula_owned=self._formula_owned,
                rules=rules,
                work=release_tool.TARGET_MATERIALIZATION_PASS,
                label=_MATERIALIZE_CHUNK_FILE_LABEL,
                writer=_MATERIALIZE_CHUNK_FILE_WRITER,
                directory_prefix=MATERIALIZE_CHUNK_DIRECTORY_PREFIX,
                # As the engine pass has always run its chunks: refusing
                # population aggregates for more than one chunk, and else
                # leaving the chunk's engine batches to decide.
                refuse_population_aggregates=None,
                keep_row_positions=False,
                item=self._chunk,
            )
            del frame, staging
            self._directory = chunk_set.directory
            self._files = chunk_set.files
            written_bytes = sum(
                Path(path).stat().st_size for path, _sha256 in self._files.files
            )
            log(
                f"materialize: wrote {len(self._files)} chunk file(s) of up to "
                f"{self._hh_chunk:,} households, every stored column, "
                f"{written_bytes:,} bytes, to {self._directory[0]}"
            )
            decision = decide_reviewed_fills(
                [
                    table_counts
                    for chunk_counts in chunk_set.counts
                    for table_counts in chunk_counts
                ],
                rules,
                manifest_path=self._fills_manifest_path,
                period=self._period,
            )
            if chunk_set.plan_refusal is not None:
                raise chunk_set.plan_refusal
            self._refuse = True if len(chunk_set.batches) > 1 else None
            self._fills = {
                entity: {
                    column: (fill.fill_value, fill.value_type)
                    for column, fill in table_fills.items()
                }
                for entity, table_fills in decision.fills.items()
            }
            del chunk_set, decision, rules
            gc.collect()
        except BaseException:
            self.close()
            raise
        return self

    def _chunk(self, chunk_index: int, household_positions: np.ndarray, frame):
        """What chunk ``chunk_index``'s file holds: its households, at
        ``household_positions`` of the frame, and their frame."""

        from microcosm.build.us_runtime.local_materialize_pool import (
            LocalMaterializeChunk,
        )

        return LocalMaterializeChunk(
            chunk_index=chunk_index,
            low=int(household_positions[0]),
            household_ids=self._household_ids[household_positions],
            frame=frame,
        )

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Drop the frame and the reader, and remove the chunk files'
        directory."""
        self._frame = None
        self._staging = None
        self._files = None
        if self._directory is not None:
            directory, made_parent = self._directory
            self._directory = None
            remove_household_batch_directory(directory, made_parent)

    @staticmethod
    def frame_after_chunks(frame):
        """:func:`frame_for_later_steps`: what the caller keeps of ``frame``."""
        return frame_for_later_steps(frame)

    def materialize(self) -> MaterializedSurface:
        """Plan the chunks' pool, then run every chunk and assemble the
        target matrix, in chunk order.

        With the stage's request to plan its pools, the plan is made now, by
        the pooled-stage planner's ``materialize_chunks`` stage (tracker task
        3.1 · 2, :func:`_plan_materialize_chunks`), from this process's
        memory footprint at this moment: the caller drops the staging
        reader first (``do_materialize``). ``report_pool`` is handed the
        plan before any chunk runs."""
        if self._files is None:
            raise RuntimeError(
                "A materialize run's chunks run inside their context: "
                "`with prepare_materialize_chunks(...) as chunks:`."
            )
        chunk_plan = (
            None
            if self._workers is None
            else _plan_materialize_chunks(
                self._workers,
                households=len(self._household_ids),
                hh_chunk=self._hh_chunk,
                batch=self._batch,
            )
        )
        if chunk_plan is not None and self._report_pool is not None:
            self._report_pool(MATERIALIZE_CHUNKS_STAGE, {"plan": chunk_plan.record()})
        if chunk_plan is None or chunk_plan.serial:
            return self._materialize_here(chunk_plan)
        return self._materialize_in_pool(chunk_plan)

    def _materialize_here(
        self, chunk_plan: PooledStagePlan | None
    ) -> MaterializedSurface:
        """Run each chunk in this process, one after another, from its file,
        as a pool worker runs it."""
        worker = _LocalMaterializeWorker(
            self._files.files,
            self._specs,
            self._batch,
            self._refuse,
            None,
            self._fills,
            self._engine_version,
        )
        assembly = _ChunkAssembly(self._plan, len(self._household_ids), self._n_chunks)
        for chunk_index in range(len(self._files)):
            started = time.time()
            result = worker.run(
                chunk_index, expected_compiled_names=assembly.compiled_names
            )
            gc.collect()
            assembly.add(
                result,
                {
                    "chunk": chunk_index + 1,
                    "of": self._n_chunks,
                    "households": result.households,
                    "wall_s": round(time.time() - started, 1),
                    "peak_rss_gb": round(rss(), 2),
                },
            )
            del result
        del worker
        gc.collect()
        return assembly.surface(None if chunk_plan is None else chunk_plan.record())

    def _materialize_in_pool(self, chunk_plan: PooledStagePlan) -> MaterializedSurface:
        import build_us_fiscal_refresh_release as release_tool

        from microcosm.build.us_runtime.target_compilation_pool import (
            run_release_tool_unit,
            start_release_tool_worker,
        )
        from microcosm.build.worker_pool import (
            WorkerPool,
            pool_report_record,
            process_memory_bytes,
        )

        n_chunks = len(self._files)
        assembly = _ChunkAssembly(self._plan, len(self._household_ids), n_chunks)
        settings = _local_pool_settings(chunk_plan, units=n_chunks)
        parent_footprint = process_memory_bytes(os.getpid())
        log(
            f"materialize: {n_chunks} chunk(s) in up to {settings.workers} pool "
            "worker(s)"
        )
        # Each worker loads this tool with the release tools' shared loader,
        # which refuses other bytes, and builds its _LocalMaterializeWorker;
        # the worker calls the run's worker_setup with the national release
        # tool, so the loader is given none.
        with WorkerPool(
            settings,
            unit_function=run_release_tool_unit,
            initializer=start_release_tool_worker,
            initargs=(
                __name__,
                str(Path(__file__).resolve()),
                _LOCAL_TOOL_SHA256,
                None,
                "_LocalMaterializeWorker",
                self._files.files,
                self._specs,
                self._batch,
                self._refuse,
                self._worker_setup,
                self._fills,
                self._engine_version,
            ),
            describe_unit=lambda _position, chunk_index: (
                f"materialize chunk {chunk_index + 1}/{n_chunks}"
            ),
            # One line when the pool starts holding chunks for lack of free
            # memory and one when it stops, as the build's other pools print
            # (tracker task 2.6 · 3).
            report_hold=functools.partial(
                release_tool._print_pool_hold,
                "The materialize stage's engine pass",
            ),
        ) as pool:
            for result in pool.map(range(n_chunks)):
                footprint = result.footprint_bytes
                assembly.add(
                    result,
                    {
                        "chunk": result.chunk_index + 1,
                        "of": n_chunks,
                        "households": result.households,
                        "wall_s": round(result.wall_seconds, 1),
                        "worker_pid": result.worker_pid,
                        "worker_footprint_gb": (
                            None if footprint is None else round(footprint / 1e9, 2)
                        ),
                    },
                )
                del result
            report = pool.report()
        if self._report_pool is not None:
            self._report_pool(
                MATERIALIZE_CHUNKS_STAGE,
                {"plan": chunk_plan.record(), "pool": pool_report_record(report)},
            )
        return assembly.surface(
            {
                **chunk_plan.record(),
                "chunks": n_chunks,
                "pool_workers": settings.workers,
                "parent_footprint_bytes_at_pool_start": parent_footprint,
                "pool": dataclasses.asdict(report),
            }
        )


class _LocalMaterializeWorker:
    """A materialize chunk worker's state: its chunk files, the district
    split plan, the engine settings and the reviewed-null fills. The release
    tools' shared worker loader
    (``target_compilation_pool.start_release_tool_worker``) builds one in
    each pool worker, and a run without a pool builds one in this process;
    each chunk is one :meth:`run`. ``worker_setup``, an importable function
    or ``None``, is called with the national release tool, whose functions
    the chunks run, before the first chunk. ``fills`` holds, per table, each
    column's fill value and value type as :class:`ReviewedFill` holds them,
    decided from every chunk's null counts (tracker task 3.1 · 8).
    ``engine_version`` carries the starting US version and, for materialize,
    its locked core version. The
    worker refuses another when it is made, and again after each chunk, by when
    this process has loaded the engine (:func:`_require_started_engine`)."""

    def __init__(
        self,
        files: Sequence[tuple[str, str]],
        specs: Sequence[TargetSpec],
        batch: int,
        refuse_population_aggregates: bool | None,
        worker_setup: Callable[[ModuleType], None] | None,
        fills: Mapping[str, Mapping[str, tuple[object, type | None]]],
        engine_version: str | tuple[str, str],
    ) -> None:
        import build_us_fiscal_refresh_release as release_tool

        if worker_setup is not None:
            worker_setup(release_tool)
        _require_started_engine(engine_version)
        self._engine_version = engine_version
        self._release_tool = release_tool
        self._chunks = HouseholdBatchFiles.written(
            files,
            label=_MATERIALIZE_CHUNK_FILE_LABEL,
            writer=_MATERIALIZE_CHUNK_FILE_WRITER,
        )
        self._plan = cd_surface.plan_district_split(specs)
        self._batch = batch
        self._refuse = refuse_population_aggregates
        self._fills = {
            entity: {
                column: ReviewedFill(fill_value, value_type)
                for column, (fill_value, value_type) in columns.items()
            }
            for entity, columns in fills.items()
        }

    def run(
        self, chunk_index: int, *, expected_compiled_names=None
    ) -> LocalMaterializeChunkResult:
        """Read chunk ``chunk_index``'s file, and only it, fill its reviewed
        nulls (:func:`apply_reviewed_fills`) and materialize it.

        A file whose bytes changed, or that holds another chunk, is refused
        (``HouseholdBatchFileError``). ``expected_compiled_names``, for a
        run without a pool, is the first chunk's compiled targets
        (:func:`_materialize_chunk`)."""
        from microcosm.build.us_runtime.local_materialize_pool import (
            LocalMaterializeChunk,
        )
        from microcosm.build.worker_pool import process_memory_bytes

        started = time.time()
        chunk = self._chunks[chunk_index]
        if (
            not isinstance(chunk, LocalMaterializeChunk)
            or chunk.chunk_index != chunk_index
        ):
            path = self._chunks.files[chunk_index][0]
            raise HouseholdBatchFileError(
                f"{_MATERIALIZE_CHUNK_FILE_LABEL} file {path} does not hold "
                f"chunk {chunk_index}; the chunk is refused."
            )
        # A table taken from a frame may be a copy of the frame's
        # (PolicyEngine/microcosm#2234), so the filled tables go back into a
        # new frame for the chunk.
        filled_tables = {}
        for entity, fills in self._fills.items():
            table = chunk.frame.table(entity)
            apply_reviewed_fills(table, fills)
            filled_tables[entity] = table
        if filled_tables:
            chunk = dataclasses.replace(
                chunk, frame=chunk.frame.replace_tables(**filled_tables)
            )
        del filled_tables
        result = _materialize_chunk(
            self._release_tool,
            self._plan,
            chunk,
            batch=self._batch,
            refuse_population_aggregates=self._refuse,
            expected_compiled_names=expected_compiled_names,
        )
        _require_started_engine(self._engine_version)
        del chunk
        gc.collect()
        return dataclasses.replace(
            result,
            wall_seconds=time.time() - started,
            footprint_bytes=process_memory_bytes(os.getpid()),
        )


def prepare_materialize_chunks(
    base_frame,
    specs,
    *,
    staging,
    staging_h5: Path,
    hh_chunk: int = county_surface.DEFAULT_MATERIALIZE_HH_CHUNK,
    batch: int = county_surface.DEFAULT_MATERIALIZE_BATCH,
    period: int = PERIOD,
    dropped_manifest_path: Path | None = None,
    summary_path: Path | None = None,
    summary: dict | None = None,
    fills_manifest_path: Path | None = None,
    workers: _LocalPoolPlanning | None = None,
    batch_parent: Path | None = None,
    worker_setup: Callable[[ModuleType], None] | None = None,
    engine_version: str | tuple[str, str] | None = None,
    report_pool: Callable[[str, dict[str, object]], None] | None = None,
) -> _MaterializeChunks:
    """Divide the frame's households into chunks for the engine pass, to be
    written to files from the staging H5 (tracker task 3.1 · 8).

    ``base_frame`` holds the columns materialize loads
    (:func:`_materialize_columns`), as its steps left them; ``staging`` is
    the staging H5 ``staging_h5``, open to be read some households at a time
    (:func:`_open_staging_households`). The columns the engine pass holds
    back, the formula-owned columns of every column the file stores or the
    frame holds (:func:`_formula_owned_column_names`), are written to
    ``dropped_manifest_path`` here. Then, in the returned context
    (:class:`_MaterializeChunks`):

    - entering it writes each chunk of up to ``hh_chunk`` households, with
      every column the file stores for its rows, the frame's columns taking
      the frame's cells, to a household batch file of its own in a new
      directory inside ``batch_parent`` (the checkpoint directory in a
      build), decides the reviewed-null fills from every chunk's null counts,
      writing ``fills_manifest_path``, and refuses what the whole-frame fill
      and the nesting checks refused;
    - ``materialize()`` plans the chunks' pool with ``workers``, the
      materialize stage's request to plan its pools
      (:class:`_LocalPoolPlanning`), by the pooled-stage planner's
      ``materialize_chunks`` stage (tracker task 3.1 · 2,
      :func:`_plan_materialize_chunks`), from this process's memory
      footprint at that moment, the chunks and the largest engine batch's
      households; it runs the chunks in the shared worker pool, each worker
      reading only its chunks' files, or, with no ``workers`` or a plan that
      runs the chunks in this process (the setting's ``serial``, one chunk,
      or no room for one worker), in this process from the same files.

    Every run writes its chunk files, so ``batch_parent`` is required.
    Leaving the context removes the chunk files' directory, also when the
    run fails. Inside it, the caller replaces its own frame with
    ``frame_after_chunks(frame)``, so only the columns the steps after the
    engine pass read stay in memory while the chunks run, and closes and
    drops the staging reader before ``materialize()``::

        with prepare_materialize_chunks(frame, specs, staging=staging, ...) as chunks:
            frame = chunks.frame_after_chunks(frame)
            ...  # close the reader and drop every reference to it
            materialized = chunks.materialize()

    ``summary`` is the staging summary at ``summary_path``, if the caller has
    already read it.

    ``worker_setup``, a module-level function, is called in each pool worker
    with the national release tool before its first chunk; tests install a
    fake engine with it.

    ``engine_version`` carries the starting US and core versions, by
    default the one installed now. A chunk worker that finds another one
    returns no values (:func:`_require_started_engine`).

    With ``workers`` and ``report_pool``, the chunks hand ``report_pool``
    their stage's name (``materialize_chunks``) and ``{"plan": ...}`` once
    the pool is planned, before any chunk runs, and, for a pooled plan, their
    plan and the pool's report (``pool_report_record``) once the pool has
    closed, as ``{"plan": ..., "pool": ...}`` (tracker task 3.1 · 2).
    """

    if batch_parent is None:
        raise ValueError(
            "Materialize chunks need a batch_parent for the directory of their "
            "chunk files."
        )
    if summary_path is None:
        raise ValueError(
            "materialize_chunked requires the staging summary; the "
            "nullable-artifact engine-pass contract needs its "
            "reviewed_engine_input_nulls register."
        )
    if base_frame.n("household") == 0:
        raise ValueError("The engine pass has no household to materialize.")
    columns_by_entity = {
        entity: list(
            dict.fromkeys([*staging.columns(entity), *base_frame.table(entity).columns])
        )
        for entity in base_frame.entities
    }
    formula_owned = _formula_owned_column_names(columns_by_entity)
    dropped = {
        entity: held
        for entity, columns in columns_by_entity.items()
        if (held := sorted(set(columns) & formula_owned))
    }
    total_held = sum(len(columns) for columns in dropped.values())
    log(f"input-schema projection held back {total_held} formula-owned column(s)")
    if dropped_manifest_path is not None:
        Path(dropped_manifest_path).write_text(
            json.dumps(
                {
                    "period": period,
                    "held_back_formula_owned_columns": dropped,
                    "total": total_held,
                },
                indent=2,
            )
        )
    return _MaterializeChunks(
        frame=base_frame,
        staging=staging,
        staging_h5=staging_h5,
        formula_owned=formula_owned,
        summary_path=summary_path,
        summary=summary,
        fills_manifest_path=fills_manifest_path,
        period=period,
        plan=cd_surface.plan_district_split(specs),
        specs=specs,
        hh_chunk=hh_chunk,
        batch=batch,
        workers=workers,
        batch_parent=Path(batch_parent),
        worker_setup=worker_setup,
        engine_version=(
            _installed_engine_version() if engine_version is None else engine_version
        ),
        report_pool=report_pool,
    )


def materialize_chunked(
    base_frame,
    specs,
    *,
    staging,
    staging_h5: Path,
    hh_chunk: int = county_surface.DEFAULT_MATERIALIZE_HH_CHUNK,
    batch: int = county_surface.DEFAULT_MATERIALIZE_BATCH,
    period: int = PERIOD,
    dropped_manifest_path: Path | None = None,
    summary_path: Path | None = None,
    fills_manifest_path: Path | None = None,
    workers: _LocalPoolPlanning | None = None,
    batch_parent: Path | None = None,
    worker_setup: Callable[[ModuleType], None] | None = None,
) -> MaterializedSurface:
    """Household-chunked production materialization into a sparse matrix.

    One full-frame Microsimulation caches the entire dependency closure of
    the SOI components (the 1.6M-row jetsam class), so the unchanged
    production ``_materialize_target_frame_and_rows`` runs on whole-household
    sub-frames; each chunk's calc cache dies with its simulation. Each
    chunk's values are read from the target rows it returns, laid out over
    the chunk's households (``household_values``), and go straight into a
    (targets x households) CSR matrix with float32 values
    (``SparseTargetAssembler``): no dense households x targets matrix
    exists at any point.

    District SOI rows that name a state parent are not materialized: each is
    its parent's stored row restricted to the district's households
    (``us_acs_local_cd_surface.split_district_rows``, on the shared
    ``target_matrix.split_parent_rows``, microcosm#1760). That equals the
    direct materialization, because the compile gives a block's rows and
    their parent one materialization and the SOI slice masks a tax unit by its
    household's state and district. The first chunk also materializes one
    district row of each concept directly and refuses any difference.

    The chunks are written to files from ``staging``, the open staging H5
    ``staging_h5``, and run in this process or, when ``workers``, the
    materialize stage's request to plan its pools, plans a pool for them, in
    the shared worker pool (:func:`prepare_materialize_chunks`); either way
    they give the same matrix and check counts, added in chunk order. The
    reader stays open while the chunks run: ``do_materialize`` closes it
    before it plans the pool.
    """

    with prepare_materialize_chunks(
        base_frame,
        specs,
        staging=staging,
        staging_h5=staging_h5,
        hh_chunk=hh_chunk,
        batch=batch,
        period=period,
        dropped_manifest_path=dropped_manifest_path,
        summary_path=summary_path,
        fills_manifest_path=fills_manifest_path,
        workers=workers,
        batch_parent=batch_parent,
        worker_setup=worker_setup,
    ) as chunks:
        del base_frame
        return chunks.materialize()


def frame_for_later_steps(frame):
    """The parts of the materialize frame the steps after the engine pass read.

    Those steps read nothing else: ``attach_surface`` (the household table,
    and in a county run the person earnings and income inputs of the county
    validation measures, ``county_surface.VALIDATION_PERSON_COLUMNS``),
    ``population_targets`` (the household table and each person's household)
    and ``extract_struct_tables`` (household columns, each person's
    memberships, each group's id and the household weights).

    The household table is kept whole, and shared with ``frame``; the person
    table keeps its id, its memberships (``PERSON_STRUCT``) and the county
    validation's columns; each other group table keeps its id. The kept
    person and group columns are copied into new arrays: a column selection
    can return a view of a whole block of ``frame``'s columns, which would
    keep the dropped columns of that block in memory. So once the caller
    drops ``frame``, no array of a dropped column stays in memory.
    """

    schema = frame.schema
    person = frame.table("person")
    kept_person_columns = {
        schema.person_id_column,
        *(schema.membership_column(group) for group in schema.group_entities),
        *PERSON_STRUCT,
        *county_surface.VALIDATION_PERSON_COLUMNS,
    }
    replacements = {
        "person": person[
            [column for column in person.columns if column in kept_person_columns]
        ].copy(deep=True)
    }
    for group in schema.group_entities:
        if group != "household":
            replacements[group] = frame.table(group)[[schema.id_column(group)]].copy(
                deep=True
            )
    return frame.replace_tables(**replacements)


def sparse_rows(matrix, rows):
    """The CSR rows ``rows`` of ``matrix`` (float32 data preserved)."""

    from scipy import sparse

    selected = sparse.csr_array(matrix[rows])
    selected.sort_indices()
    return selected


# ---------------------------------------------------------------------------
# Population marginals + lean checkpoint
# ---------------------------------------------------------------------------

GROUP_IDS = {
    "tax_unit": "tax_unit_id",
    "spm_unit": "spm_unit_id",
    "family": "family_id",
    "marital_unit": "marital_unit_id",
}
PERSON_STRUCT = [
    "person_id",
    "person_household_id",
    "person_tax_unit_id",
    "person_spm_unit_id",
    "person_family_id",
    "person_marital_unit_id",
]


def ladder_population(
    ladder_path: Path, geographies: list[str], *, county_column: str = "county_fips"
):
    """The ladder's own populations by geography: 2020 Census counts.

    A state is the sum of its PUMAs, a district the sum of its PUMA overlaps
    on the 119th plan, and a county (for ``county`` in ``geographies``) the
    sum of its overlaps on ``county_column``. They are the shares of the
    compile's population tier (:func:`population_ladder_input`); the run's
    population targets are the compiled rows (:func:`compiled_populations`).
    """

    from microcosm.build.us_runtime.puma_ladder import load_us_puma_ladder

    ladder = load_us_puma_ladder(ladder_path)
    puma_states = (ladder.puma // 100_000).astype(int)
    populations: dict[str, dict[int, float]] = {}
    if "state" in geographies or "county" in geographies:
        populations["state"] = {
            int(state): float(ladder.puma_population[puma_states == state].sum())
            for state in np.unique(puma_states)
        }
    if "cd" in geographies:
        populations["cd"] = {
            int(cd): float(
                ladder.cd_overlap_population[ladder.cd_overlap_cd == cd].sum()
            )
            for cd in np.unique(ladder.cd_overlap_cd)
        }
    return county_surface.with_county_populations(
        ladder, populations, geographies, county_column=county_column
    )


def ladder_count_period(ladder_path: Path) -> str:
    """The year of the ladder's counts: that of its Census layers (``2020``)."""

    from microcosm.build.us_runtime.puma_ladder import load_us_puma_ladder

    vintages = {
        str(vintage)
        for vintage in load_us_puma_ladder(ladder_path).layer_vintages.values()
        if str(vintage).endswith("_census")
    }
    if len(vintages) != 1:
        raise ValueError(
            f"The ladder {ladder_path} names Census layers of {sorted(vintages)}; "
            "its counts are of one Census year."
        )
    return next(iter(vintages)).removesuffix("_census")


def population_ladder_input(
    ladder_path: Path, geographies: list[str], *, county_column: str = "county_fips"
):
    """The compile's ladder input: the district populations, and the county ones.

    The compile holds the ladder's districts to the current plan, and divides
    each state's Census total among its counties by their ladder populations
    (decision 4 of microcosm#1760); its district rows are the sums of the
    districts' ACS age bands (microcosm#2036). A run with ``county`` in
    ``geographies`` passes its county populations on ``county_column``.
    """

    from microcosm.build.us_runtime.target_nesting import LadderPopulations

    populations = ladder_population(
        ladder_path, sorted(set(geographies) | {"cd"}), county_column=county_column
    )
    return LadderPopulations(
        districts=populations["cd"],
        counties=populations.get("county"),
        period=ladder_count_period(ladder_path),
        sha256=_sha256(ladder_path),
    )


#: The ``--geographies`` name of each population level, and the metadata key
#: of its code.
_POPULATION_GEOGRAPHIES = {
    "state": ("state", "state_fips"),
    "congressional_district": ("cd", "congressional_district_geoid"),
    "county": ("county", "county_fips"),
}


def compiled_populations(specs) -> dict[str, dict[int, float]]:
    """The compiled population rows' values, by ``--geographies`` level and code.

    These are the run's population targets and the populations that its
    other steps read: the hold-out baselines, the county support check and
    the county validation design.
    """

    populations: dict[str, dict[int, float]] = {}
    for spec in specs:
        if not _is_population_total(spec):
            continue
        geography, key = _POPULATION_GEOGRAPHIES[spec.metadata["geography_level"]]
        populations.setdefault(geography, {})[int(spec.metadata[key])] = float(
            spec.value
        )
    return populations


def household_sizes(frame) -> np.ndarray:
    """Persons per household, aligned to the household table (float32)."""

    households = frame.table("household")
    size = frame.table("person").groupby("person_household_id").size()
    return households["household_id"].map(size).fillna(0).to_numpy(np.float32)


def population_targets(
    frame, ladder_populations, geographies: list[str], *, county_column="county_fips"
):
    """Household-grain population marginals as sparse target rows.

    Population in a geography = sum over persons-in-geo of household weight;
    every person shares its household's geography, so the household-grain
    measure is household_size x 1[household geo == value]. No engine
    involved. A ladder cell with no supporting household is DROPPED from the
    surface and returned in the third element: the caller decides whether a
    shrunken surface is acceptable (a capped smoke) or a defect (release).
    Returns ``(target records, CSR rows, dropped cell names)``. A county run
    takes its rows from the county rung, which adds the county rows to the
    state and district rows.
    """

    rows = (
        county_surface.population_rows
        if "county" in geographies
        else cd_surface.population_rows
    )
    return rows(
        frame.table("household"),
        household_sizes(frame),
        ladder_populations,
        geographies,
        county_column=county_column,
    )


def population_target_specs(names, values):
    """Declare ladder population targets with the shared diagnostics hierarchy.

    Each geography carries the label the release's other targets give the
    same id: a state its Census name, the name the ledger targets take from
    their facts ("Maine"), and a district the Census Bureau's name, which
    the IRS SOI district rows carry too. A registry refuses one US geography
    with two labels (microcosm#1335). The state and district specs are the
    shared :func:`microcosm.build.ladder_population_targets.population_target_specs`
    over the declared US levels (microcosm#1728); county specs are the county
    rung's.
    """

    from microcosm.build.ladder_population_targets import (
        population_target_specs as ladder_population_specs,
    )
    from microcosm.build.us_runtime.local_target_construction import (
        us_ladder_population,
        us_population_labels,
    )

    names, values = list(names), list(values)
    if len(names) != len(values):
        raise ValueError(
            f"{len(names)} population target names but {len(values)} values."
        )
    county = [name.startswith("pop_county_") for name in names]
    ladder_specs = iter(
        ladder_population_specs(
            [
                name
                for name, is_county in zip(names, county, strict=True)
                if not is_county
            ],
            [
                value
                for value, is_county in zip(values, county, strict=True)
                if not is_county
            ],
            us_ladder_population(),
            period=PERIOD,
            labels=us_population_labels(),
        )
    )
    return tuple(
        county_surface.population_spec(name, value, period=PERIOD)
        if is_county
        else next(ladder_specs)
        for name, value, is_county in zip(names, values, county, strict=True)
    )


def selected_population_specs(population_specs, records, dropped):
    """The compiled population specs of the run's population rows, in their order.

    ``records`` are the run's population rows (:func:`population_targets`)
    and ``dropped`` the cells that no household supports. Every population
    spec that the mode selects is one of the two.
    """

    by_name = {spec.name: spec for spec in population_specs}
    names = [record["name"] for record in records]
    unselected = sorted(set(names) - set(by_name))
    unbuilt = sorted(set(by_name) - set(names) - set(dropped))
    if unselected or unbuilt:
        raise ValueError(
            "The run's population rows are not the population specs that the "
            f"mode selects: rows with no spec {unselected[:5]}, specs with no "
            f"row {unbuilt[:5]}."
        )
    return tuple(by_name[name] for name in names)


def require_one_label_per_geography(admin_registry, population_specs):
    """Refuse admin and population targets that label one geography two ways.

    The two first share a registry in the lean checkpoint, after the engine
    pass over every staged household; assembling them here moves the
    registry's geography-label refusal (microcosm#1335) to the start of the
    materialize stage. ``population_specs`` are the compiled population rows
    that the run selects (``AdminSurface.population_specs``).
    """

    from microcosm.calibrate import TargetRegistry

    return TargetRegistry(
        (*admin_registry.specs, *population_specs),
        country="us",
    )


#: Household columns the lean checkpoint keeps: identity, geography, and the
#: origin tags the distinct-household ESS and spine shares need.
LEAN_HOUSEHOLD_COLUMNS = (
    "household_id",
    "state_fips",
    "congressional_district_geoid",
    "county_fips",
    "household_spine",
    "household_source_id",
)
#: The checkpoint's sparse target matrix: (targets x households) CSR with
#: float32 values, row ``i`` of which is ``target_registry.json`` spec ``i``.
TARGET_MATRIX_FILENAME = "target_matrix.npz"
#: Per-target build roles, row-aligned with the registry: train or holdout,
#: geography, sigma, and a district row's state parent and populations.
TARGET_ROLES_FILENAME = "target_roles.json"


def extract_struct_tables(frame, *, county_column="county_fips", county_run=False):
    """Small structural/geography copies so the big frame can be freed early.

    ``county_run`` keeps what county reliability needs after a reload
    (:func:`us_acs_local_county_surface.struct_columns`). The lean checkpoint
    is written from these copies, so shared columns are checked here.
    """

    frame.check_shared_columns()
    households = frame.table("household")
    struct_columns = [
        column for column in LEAN_HOUSEHOLD_COLUMNS if column in households.columns
    ]
    struct_columns += county_surface.struct_columns(
        households, struct_columns, county_column=county_column, county_run=county_run
    )
    person_columns = [
        column for column in PERSON_STRUCT if column in frame.table("person").columns
    ]
    return {
        "household_struct": households[struct_columns].copy(),
        "person": frame.table("person")[person_columns].copy(),
        "groups": {
            group: frame.table(group)[[id_column]].copy()
            for group, id_column in GROUP_IDS.items()
        },
        "weights": np.asarray(frame.weights_for("household").values, dtype=np.float64),
    }


def write_lean_checkpoint(
    struct,
    matrix,
    specs,
    roles: list[dict],
    checkpoint_dir: Path,
):
    """Write the lean checkpoint: structure H5, registry, sparse matrix, roles.

    ``target_frame_lean.h5`` holds only structure (household identity,
    geography, origin tags and design weights; person memberships; group
    ids). ``target_registry.json`` holds every target, held-out ones
    included; ``target_matrix.npz`` is a (targets x households) CSR with
    float32 values whose row ``i`` is registry spec ``i``;
    ``target_roles.json`` is row-aligned with both. Returns
    ``(h5 path, registry, digests)``.
    """

    from scipy import sparse

    from microcosm.calibrate import TargetRegistry
    from microcosm.frame import put_frame_table

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    specs = tuple(specs)
    matrix = sparse.csr_array(matrix)
    n_households = len(struct["household_struct"])
    if matrix.shape != (len(specs), n_households):
        raise ValueError(
            f"target matrix shape {matrix.shape} does not pair with "
            f"{len(specs)} targets x {n_households} households."
        )
    if [role["name"] for role in roles] != [spec.name for spec in specs]:
        raise ValueError("target roles are not row-aligned with the target specs.")
    if matrix.data.dtype != np.float32:
        matrix = sparse.csr_array(matrix, dtype=np.float32)
    lean_households = struct["household_struct"].copy()
    lean_households["household_weight"] = struct["weights"]
    checkpoint_h5 = checkpoint_dir / "target_frame_lean.h5"
    with pd.HDFStore(checkpoint_h5, mode="w") as store:
        put_frame_table(
            store,
            "household",
            lean_households,
            preferred_format="fixed",
        )
        put_frame_table(
            store,
            "person",
            struct["person"],
            preferred_format="fixed",
        )
        for group, table in struct["groups"].items():
            put_frame_table(
                store,
                group,
                table,
                preferred_format="fixed",
            )
        store.put("_time_period", pd.Series([PERIOD]), format="table")
    registry = TargetRegistry(specs, country="us")
    registry.to_json(checkpoint_dir / "target_registry.json")
    matrix_sha = cd_surface.save_target_matrix(
        checkpoint_dir / TARGET_MATRIX_FILENAME, matrix
    )
    (checkpoint_dir / TARGET_ROLES_FILENAME).write_text(json.dumps(roles, indent=1))
    log(
        f"checkpoint: {checkpoint_h5.name} ({n_households} hh), "
        f"target_registry.json ({len(registry)} targets), "
        f"{TARGET_MATRIX_FILENAME} ({matrix.shape[0]} x {matrix.shape[1]}, "
        f"nnz {matrix.nnz:,})"
    )
    return (
        checkpoint_h5,
        registry,
        {
            "target_registry_sha256": _sha256(checkpoint_dir / "target_registry.json"),
            "target_matrix_sha256": matrix_sha,
            "target_roles_sha256": _sha256(checkpoint_dir / TARGET_ROLES_FILENAME),
            "lean_h5_sha256": _sha256(checkpoint_h5),
        },
    )


def load_lean_frame(checkpoint_h5: Path):
    from microcosm.frame import Frame, WeightKind, Weights, read_frame_table
    from microcosm.frame.units import US_SCHEMA

    tables = {}
    with pd.HDFStore(checkpoint_h5, mode="r") as store:
        for key in ["household", "person"] + list(GROUP_IDS):
            tables[key] = read_frame_table(store, key)
    design_weights = tables["household"].pop("household_weight").to_numpy(np.float64)
    return (
        Frame.adopt(
            tables,
            US_SCHEMA,
            {"household": Weights(design_weights, WeightKind.CALIBRATED)},
        ),
        design_weights,
    )


# ---------------------------------------------------------------------------
# The check run (the local part of us/checks.json)
# ---------------------------------------------------------------------------


#: This tool's part of us/checks.json. One check run of the part decides the
#: tool's checks (``microcosm.build.check_run``): each place where the tool has
#: made what a stage's checks read runs that stage, and the run stops the tool
#: only when an entry blocks under the run's release-candidate status,
#: condition and waivers.
US_LOCAL_PART = "local"
#: The stage of us/checks.json, without entries, where finalize's stages are
#: decided together, once finalize has written its summary and gate report.
_FINALIZE_STAGE = "local.finalize"
#: The tool's steps (``--stage``) that run stages of the part, in order. Each
#: opens its own check run, which first carries the stages the earlier steps
#: saved; each but package saves its own when it completes. qa runs none.
_LOCAL_GATE_STAGES = ("materialize", "calibrate", "finalize", "package")
#: The gate functions the part's bindings call through this module's globals
#: (``tool:<name>`` in ``us_runtime.battery_bindings``). A binding looks its
#: name up when it evaluates, so a stand-in a test puts in its place is the
#: gate it calls; this tuple only keeps every one of them imported now that no
#: place calls them by name.
_BATTERY_GATE_FUNCTIONS = (
    acs_local_aca_take_up_signal_gate,
    acs_local_esi_premium_anchor_gate,
    acs_local_esi_premium_signal_gate,
    acs_local_immigration_signal_gate,
    acs_local_income_transfer_signal_gate,
    acs_local_receipt_anchor_signal_gate,
    acs_local_snap_take_up_signal_gate,
    acs_local_spm_unit_signal_gate,
    acs_local_ssi_disability_signal_gate,
    acs_local_ssi_medicaid_take_up_signal_gate,
    acs_local_take_up_signal_gate,
    acs_local_work_disability_signal_gate,
    require_us_occupation_and_work_experience_inputs,
)
#: The name ``acs_self_employment_identity_gate`` gives its result: package
#: records its check of the bytes it ships under it in the gate summary.
ACS_SELF_EMPLOYMENT_IDENTITY_GATE_NAME = "acs_self_employment_identity"
#: Finalize's gates by their names in the gate summary, each with the entry
#: of us/checks.json that decides it.
_FINALIZE_GATE_ENTRIES: Mapping[str, str] = MappingProxyType(
    {
        "acs_local_hours_signal": "us_local_hours_finalize",
        "us_puma_ladder_gate": "us_local_puma_ladder",
        "us_block_location_gate": "us_local_block_location",
        "hours_worked_signal": "us_local_hours_worked",
        ACS_LOCAL_TAKE_UP_GATE_NAME: "us_local_take_up",
        ACS_LOCAL_IMMIGRATION_GATE_NAME: "us_local_immigration",
        ACS_LOCAL_WORK_DISABILITY_GATE_NAME: "us_local_work_disability",
        ACS_LOCAL_INCOME_TRANSFER_GATE_NAME: "us_local_income_transfer",
        ACS_LOCAL_SSI_DISABILITY_GATE_NAME: "us_local_ssi_disability",
        ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME: (
            "us_local_ssi_medicaid_take_up_finalize"
        ),
        ACS_LOCAL_RECEIPT_ANCHOR_GATE_NAME: "us_local_receipt_anchors",
        "esi_premiums_signal": "us_local_esi_premiums_signal",
        "esi_premiums_anchor": "us_local_esi_premiums_anchor",
        ACS_LOCAL_SPM_UNIT_GATE_NAME: "us_local_spm_units",
        ACS_LOCAL_REVIEWED_FILL_CONSUMER_GATE_NAME: (
            "us_local_reviewed_fill_consumers_finalize"
        ),
    }
)
#: The --allow-* flags that waive one of this part's entries, by argparse
#: destination: (destination, flag, entry ids), each entry declared
#: ``waivable`` in us/checks.json. A waived entry's failure that its gate
#: measured is recorded ``failed``, beside the flag, and does not stop the
#: stage; a gate that could not measure still stops it. Each stage process
#: applies the flags it runs with.
_LOCAL_GATE_WAIVERS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "allow_esi_premium_gaps",
        "--allow-esi-premium-gaps",
        ("us_local_esi_premiums_signal", "us_local_esi_premiums_anchor"),
    ),
)


def _local_gate_waivers(args) -> dict[str, tuple[str, ...]]:
    """The run's waivers: each entry its allow flags waive, with the flags."""

    waivers: dict[str, tuple[str, ...]] = {}
    for destination, flag, entry_ids in _LOCAL_GATE_WAIVERS:
        if getattr(args, destination, False):
            for entry_id in entry_ids:
                waivers[entry_id] = (*waivers.get(entry_id, ()), flag)
    return waivers


def _local_gate_conditions(args) -> dict[str, bool]:
    """The run's value of the condition the part's entries apply under.

    The block location applies when the staging run drew household blocks:
    its summary records the ``block_v1`` location rule. A summary that is
    missing or cannot be read counts as legacy here; the stages refuse it
    where they read it.
    """

    try:
        summary = _load_json(_staging_summary_path(args))
    except (OSError, ValueError):
        summary = {}
    rule = staging_location_rule(summary) if isinstance(summary, dict) else "legacy"
    return {"staging_location_rule_block_v1": rule == BLOCK_V1_LOCATION_RULE}


def _local_gate_sample(args, step: str) -> tuple[float | None, int | None]:
    """The run's sample fraction and its staging file's household cap, each
    ``None`` where the run has none.

    A sample build draws a development rung (``--sample-fraction`` below 1,
    which the steps after materialize read from the checkpoint's run
    identity, as the resource plan does), runs on a staging file built with
    ``--max-households``, or both.
    """

    known, sample = (
        (False, None)
        if step == "materialize"
        else _checkpoint_sample(Path(args.checkpoint_dir))
    )
    if known:
        fraction = None if sample is None else sample.fraction
    else:
        fraction = getattr(args, "sample_fraction", None)
        if fraction is not None and fraction >= 1:
            fraction = None
    return fraction, _staging_household_cap(args)


def _local_gate_reduced_build(args, step: str) -> ReducedBuild | None:
    """The run's reduction, and ``None`` for a full build.

    The reduction states the fraction and the cap
    (:func:`_local_gate_sample`), never how many households were drawn, so
    every step of one run states the same one. It leaves out a recorded cap
    below 1, which no reduction can state: package refuses the staging file.
    """

    fraction, household_cap = _local_gate_sample(args, step)
    if household_cap is not None and household_cap < 1:
        household_cap = None
    if fraction is None and household_cap is None:
        return None
    return ReducedBuild(sample_fraction=fraction, household_cap=household_cap)


def _local_gate_release_candidate(args, step: str) -> bool:
    """Whether the run may ship: a full build is a release candidate, and a
    sample build (:func:`_local_gate_sample`) is not. Package refuses a
    sample build before its checks."""

    return _local_gate_sample(args, step) == (None, None)


def _local_check_results_path(args) -> Path:
    """``<checkpoint dir>/check_results.json``, beside ``gate_summary.json``.

    Never the release directory, whose files its checksum ledger and release
    manifest take in.
    """

    return Path(args.checkpoint_dir) / CHECK_RESULTS_FILENAME


def _local_step_check_results_path(args, step: str) -> Path:
    """``<checkpoint dir>/check_results/<step>.json``: the stages one step
    recorded, for the steps after it."""

    return Path(args.checkpoint_dir) / STEP_CHECK_RESULTS_DIRECTORY / f"{step}.json"


def _local_entry_thresholds(entry_id: str) -> dict[str, object]:
    """The thresholds one ``local`` entry declares in us/checks.json.

    The check file is the only source of the lane's own thresholds: a stage
    that records one in its receipt reads it here, from the entry whose gate
    grades against it, and the check run hands that gate the same value.
    """

    return us_declared_thresholds(entry_id)


def _open_local_check_run(args, step: str) -> CheckRun:
    """One step's check run of the ``local`` part.

    The run first carries the stages each earlier step saved, so a step that
    stops records every earlier stage, and package records the last ones. An
    earlier step whose file is missing or cannot be read is noted: its
    entries are then ``evidence_absent``, which stops a release candidate.
    Opening the run removes an earlier run's results, so the file beside the
    checkpoint is always the latest run's, and the stages an earlier run saved
    for this step and every later one: a step that runs again and stops leaves
    none for a later step to take as this run's.
    """

    index = _LOCAL_GATE_STAGES.index(step)
    return open_check_run(
        us_part_manifest(US_LOCAL_PART),
        US_LOCAL_PART,
        release_id=US_LOCAL_RELEASE_ID,
        results_path=_local_check_results_path(args),
        save_path=_local_step_check_results_path(args, step),
        carry_from=[
            (earlier, _local_step_check_results_path(args, earlier))
            for earlier in _LOCAL_GATE_STAGES[:index]
        ],
        missing_file_advice="run that step again",
        discard=[
            _local_step_check_results_path(args, later)
            for later in _LOCAL_GATE_STAGES[index + 1 :]
        ],
        tool=globals(),
        release_candidate=_local_gate_release_candidate(args, step),
        reduced_build=_local_gate_reduced_build(args, step),
        conditions=_local_gate_conditions(args),
        waivers=_local_gate_waivers(args),
    )


def _local_gate_stage(step: str):
    """Run the decorated step with its own check run open
    (:func:`_open_local_check_run`), and save the stages it recorded when it
    returns, so a step that stops saves none. Package, the last step, saves
    none: the part's check results hold them."""

    def decorate(function):
        @functools.wraps(function)
        def run_step(args, *positional, **keywords):
            with _open_local_check_run(args, step) as check_run:
                result = function(args, *positional, **keywords)
                if step != _LOCAL_GATE_STAGES[-1]:
                    check_run.save()
            return result

        return run_step

    return decorate


def _local_stage(
    stage: str, evidence: object, *, hint: str | None = None
) -> StageResult:
    """Run ``stage``'s checks here; the run stops the step when one blocks.

    Returns the stage's result, for the step's own records. A stop writes the
    check results, then exits with the stop's message, followed by ``hint``
    when ``stage`` itself blocked.
    """

    try:
        return run_stage(stage, evidence)
    except StageBlockedError as blocked:
        raise SystemExit(blocked.message_at(stage, hint)) from blocked


def _local_check(
    stage: str, evidence: object, *, hint: str | None = None
) -> GateResult:
    """The verdict of the one entry of ``stage``, run as :func:`_local_stage`."""

    (verdict,) = _local_stage(stage, evidence, hint=hint).verdicts.values()
    return verdict


def _finalize_check(
    stage: str, evidence: object, results: list[StageResult]
) -> GateResult:
    """Run ``stage``'s check here without deciding it: finalize decides all of
    its stages together (:func:`_decide_finalize_stages`).

    Appends the stage's result to ``results`` and returns its one entry's
    verdict, for finalize's own records.
    """

    result = run_stage(stage, evidence, decide_at=_FINALIZE_STAGE)
    results.append(result)
    (verdict,) = result.verdicts.values()
    return verdict


def _decide_finalize_stages(*, hint: str) -> None:
    """Decide the stages :func:`_finalize_check` ran, and stop finalize when
    one blocks.

    A stop writes the check results, then exits with the stop's message,
    followed by ``hint``.
    """

    try:
        run_stage(_FINALIZE_STAGE)
    except StageBlockedError as blocked:
        raise SystemExit(f"{blocked}\n{hint}") from blocked


def _gate_entry_mapping(verdict: GateResult) -> dict[str, object]:
    """A package check's verdict as the gate entry its check returns, which
    the release's gate summary records."""

    return {
        "passed": verdict.passed,
        "failures": list(verdict.failures),
        **{key: value for key, value in verdict.details.items() if key != "passed"},
    }


def _finish_check_run() -> None:
    """Decide the part's remaining stages and write its check results.

    Package calls it after its last place and before it writes the release,
    so a release its checks stop leaves no directory behind.
    """

    try:
        current_check_run(US_LOCAL_PART).finish()
    except StageBlockedError as blocked:
        raise SystemExit(str(blocked)) from blocked


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def _staging_summary_path(args) -> Path:
    if args.staging_summary is not None:
        return args.staging_summary
    return Path(str(args.staging_h5)).with_suffix(".summary.json")


def _load_staging_frame(path: Path, *, expected_sha256: str | None = None):
    """The whole staging H5, as the legacy calibrated loader loads it.

    With ``expected_sha256``, a file whose bytes are not those when the load
    opens it is refused before any table is read for the frame (the check
    against refused pool files before it reads the stored household
    weights). Materialize passes the
    digest it hashed for the run identity; a caller with no recorded digest
    (``tools/check_us_acs_county_agi_support.py``) passes none.
    """

    from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5

    return load_legacy_calibrated_us_h5(Path(path), expected_sha256=expected_sha256)


def _load_calibrated_columns(
    path: Path,
    columns: dict[str, tuple[str, ...]],
    column_prefixes: dict[str, tuple[str, ...]] | None = None,
):
    """The calibrated H5 with only ``columns`` of each table, every row.

    Every stored column a ``column_prefixes`` entry starts is loaded too. Ids,
    memberships and household weights are always loaded; a listed column the
    file does not store is absent, as in the whole load. Asking the frame for
    a stored column that is not listed raises ``KeyError``.
    """

    from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5_columns

    return load_legacy_calibrated_us_h5_columns(
        Path(path), columns, column_prefixes=column_prefixes
    )


def _open_calibrated_households(path: Path, *, expected_sha256: str):
    """The calibrated H5, opened to be read some households at a time.

    A file whose bytes are not ``expected_sha256`` is refused.
    """

    from microcosm.build.us_runtime.h5_io import LegacyCalibratedUSH5Households

    return LegacyCalibratedUSH5Households(Path(path), expected_sha256=expected_sha256)


def _load_staging_columns(
    path: Path,
    columns: dict[str, tuple[str, ...]],
    *,
    expected_sha256: str,
    column_prefixes: dict[str, tuple[str, ...]] | None = None,
):
    """The staging H5 with only ``columns`` of each table, every row.

    Every stored column a ``column_prefixes`` entry starts is loaded too: the
    empty prefix loads every column of its table. Ids, memberships and
    household weights are always loaded; a listed column the file does not
    store is absent, as in the whole load. Asking the frame for a stored
    column that is not listed raises ``KeyError``. The file is refused
    exactly as the whole load refuses it, and so is a file whose bytes are
    not ``expected_sha256``.
    """

    from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5_columns

    return load_legacy_calibrated_us_h5_columns(
        Path(path),
        columns,
        column_prefixes=column_prefixes,
        expected_sha256=expected_sha256,
    )


def _open_staging_households(path: Path, *, expected_sha256: str):
    """The staging H5, opened to read some households' rows of every column.

    A file whose bytes are not ``expected_sha256`` is refused.
    """

    from microcosm.build.us_runtime.h5_io import LegacyCalibratedUSH5Households

    return LegacyCalibratedUSH5Households(Path(path), expected_sha256=expected_sha256)


#: The stored columns materialize loads by the start of their names, besides
#: those :func:`_materialize_columns` lists: every household column (the
#: empty prefix starts every name). The county support check reads the
#: household table's list of columns, so a column left out would change
#: its result without an error (tracker task 3.1 · 8).
_MATERIALIZE_COLUMN_PREFIXES: dict[str, tuple[str, ...]] = {"household": ("",)}


def _materialize_columns() -> dict[str, tuple[str, ...]]:
    """The staging H5 columns materialize loads for every row, at every
    size, besides every household column (:data:`_MATERIALIZE_COLUMN_PREFIXES`):
    those its steps read in the frame.

    ``do_materialize`` runs the hours and self-employment refusals, ACS
    take-up and the development-rung draw on these columns
    (:func:`_staging_rung`), then the SSI and Medicaid, ACA and SNAP take-up
    steps, whose engine runs read every other column from the staging H5 in
    household batches (:class:`_TakeUpEngineRuns`, tracker task 3.1 · 7).
    The county income pass and the engine pass's chunks read every other
    column from the file too, a chunk of households at a time
    (:func:`_household_agi` and :func:`prepare_materialize_chunks`, tracker
    task 3.1 · 8); the steps after the engine pass read the household table,
    each person's memberships and the county validation's person columns
    (:func:`frame_for_later_steps`). No step holds every column of every
    household. The second evaluation of the two refusals through the check
    registry calls the same functions on the same frame.

    Some steps decide by whether the file stores a column: take-up keys its
    draws on the source-identity columns and the SPM unit's source id, and
    cross-tabulates ``receives_tanf``; the ACA step reads each observed
    Marketplace coverage column or its deprecated alias, and an absent
    anchor as False; the SNAP fill adds up an older base's pension and
    strike-benefit groups only when stored, reads each Social Security
    component under its ``_reported`` name when stored, and reads a
    registered income column's null at the type the frame holds it in.
    Each such column is listed, so it is loaded when stored and absent
    otherwise, as in the whole load. The batch plans check that Medicaid
    claims stay in their households when ``medicaid_claiming_tax_unit_id``
    is stored, the pension check reads two pension columns, the county
    income pass's filer check reads which of the SOI filer and ACA
    price-response inputs the tax-unit table holds
    (``require_soi_filer_inputs``), and the county validation reads its
    person earnings and income columns. Ids, memberships and the household
    weights are always loaded.
    """

    from microcosm.build.us_runtime.acs_local_vehicles_head_start import (
        ACS_VEHICLES_AVAILABLE,
    )
    from microcosm.build.us_runtime.acs_transfer import (
        ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS,
    )
    from microcosm.build.us_runtime.hours_worked import (
        US_HOURS_WORKED_POOL_OUTPUT_COLUMNS,
    )
    from microcosm.build.us_runtime.support_provenance import (
        support_source_id_column,
    )
    from microcosm.build.us_runtime.take_up import _SOURCE_IDENTITY_COLUMNS

    person = (
        spine_column("person"),
        # The hours refusal.
        *US_HOURS_WORKED_POOL_OUTPUT_COLUMNS,
        # The self-employment refusal: SEMP and its leaves, the line-32
        # leaves and the tax-unit role; age when stored.
        "SEMP",
        "ADJINC",
        "self_employment_income_before_lsr",
        *ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS,
        "partnership_income",
        "s_corp_income",
        "passive_partnership_s_corp_income",
        "tax_unit_role_input",
        "age",
        # ACS take-up: the person fills, Medicare coverage, the draw keys
        # (with household SERIALNO) and the draws' source identity.
        *(
            column
            for entity, column in ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS
            if entity == "person"
        ),
        "HINS3",
        "SPORDER",
        *_SOURCE_IDENTITY_COLUMNS,
        # ACS take-up refuses an incomplete WIC flag (microcosm#1154).
        US_WIC_TAKE_UP_COLUMN,
        # The SSI and Medicaid step and the ACA step (their declared reads).
        *ACS_LOCAL_SSI_MEDICAID_TAKE_UP_READS["person"],
        *acs_local_aca_take_up_reads()["person"],
        # The SNAP step's fill: the income inputs and the head flag, each
        # Social Security component under either name, and the liquid assets.
        *SNAP_FILL_PERSON_INPUT_COLUMNS,
        *sorted(SNAP_FILL_NULL_AS_DEFAULT_COLUMNS),
        *SNAP_FILL_LIQUID_ASSET_COLUMNS,
        # The take-up runs' batch plan and fill decision: the Medicaid claims'
        # tax units and the ESI employer premium.
        "medicaid_claiming_tax_unit_id",
        *US_ESI_PREMIUMS_OUTPUT_COLUMNS,
        # The local pension check (_require_local_pensions).
        "taxable_public_pension_income",
        "taxable_federal_pension_income",
        # The county validation's earnings and income (frame_for_later_steps
        # keeps them for county_surface.attach_surface).
        *county_surface.VALIDATION_PERSON_COLUMNS,
    )
    household = (
        spine_column("household"),
        # The draw's strata (with the source population).
        "congressional_district_geoid",
        # ACS take-up: the draw keys, vehicles available and household kind.
        "SERIALNO",
        ACS_VEHICLES_AVAILABLE,
        "TYPEHUGQ",
        # The SSI and Medicaid step and the ACA step (their declared reads):
        # the state, which the SNAP step reads too.
        *ACS_LOCAL_SSI_MEDICAID_TAKE_UP_READS["household"],
        *acs_local_aca_take_up_reads()["household"],
    )
    spm_unit = (
        spine_column("spm_unit"),
        # ACS take-up: SNAP and TANF, the SNAP and TANF receipts, the housing
        # fill and its transferred flag, and the units' source identity.
        *ACS_LOCAL_TAKE_UP_COLUMNS,
        "receives_snap",
        "receives_tanf",
        *(
            column
            for entity, column in ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS
            if entity == "spm_unit"
        ),
        "takes_up_housing_assistance_if_eligible",
        support_source_id_column("spm_unit"),
    )
    # ACS take-up: the EITC flag, the units' spine and their source identity
    # (microcosm#1675). The draw's number of children is a count over ``age``.
    tax_unit = (
        spine_column("tax_unit"),
        US_EITC_TAKE_UP_OUTPUT_COLUMN,
        support_source_id_column("tax_unit"),
        # The ACA step's seven columns.
        *acs_local_aca_take_up_reads()["tax_unit"],
        # The county income pass's filer check (require_soi_filer_inputs).
        *SOI_FILER_INPUTS,
        *ACA_PRICE_RESPONSE_INPUTS,
    )
    return {
        "person": tuple(dict.fromkeys(person)),
        "household": tuple(dict.fromkeys(household)),
        "spm_unit": tuple(dict.fromkeys(spm_unit)),
        "tax_unit": tuple(dict.fromkeys(tax_unit)),
    }


def _checked_staging_rung(frame, args, staging_summary: dict):
    """Materialize's steps before the draw on ``frame``, then the draw.

    The hours and self-employment checks (each a stage of us/checks.json,
    which stops the step when its entry blocks), ACS take-up and the
    development-rung draw, in that order. Returns the drawn frame and the
    take-up and sampling receipts.
    """

    _local_check(
        "local.hours_materialize",
        EvidenceContext(frame=frame, artifacts={"staging_summary": staging_summary}),
    )
    _local_check(
        "local.self_employment_identity_materialize", EvidenceContext(frame=frame)
    )
    # microcosm#1019: seed ACS take-up on every staging row, before any
    # development rung is drawn, so a rung keeps the flags the full build
    # assigns and the export can re-derive them the same way.
    frame, take_up = _with_local_take_up(frame, seed=args.seed)
    frame, sampling = cd_surface.sample_staging_frame(
        frame, fraction=args.sample_fraction, seed=args.sample_seed
    )
    return frame, take_up, sampling


def _staging_rung(args, staging_summary: dict, *, staging_sha256: str):
    """The staging frame materialize's take-up steps work on, and its take-up
    and sampling receipts.

    At every size, full size included, the staging H5 is read as the columns
    materialize's steps read in the frame (:func:`_materialize_columns`) and
    every household column, of every row; the refusals, ACS take-up and the
    draw run on them exactly as on the whole frame. The take-up steps'
    engine runs, the county income pass and the engine pass's chunks read
    every other column from the file a batch or chunk of households at a
    time (:class:`_TakeUpEngineRuns`, :func:`_household_agi` and
    :func:`prepare_materialize_chunks`, tracker tasks 3.1 · 7 and 3.1 · 8),
    so no frame holds every column of every household. The read refuses
    every file the whole load refuses, including one that changes while it
    runs, and a file whose bytes when it opens it are not the ones hashed
    for the run identity (``staging_sha256``), so a file replaced before the
    read is refused rather than named wrongly by the run identity.

    Memory: the listed columns and every household column are held for
    every row. Read time does not shrink with the fraction: the read passes
    over the stored arrays it needs and hashes the whole file when it opens
    and when it closes it. A file with a table the reader cannot read in
    parts is loaded whole.
    """

    columns = _materialize_columns()
    if getattr(args, "rental_baseline", False):
        from microcosm.build.us_runtime.acs_own_investment import ANSWER, PARTS

        columns["person"] = tuple(
            dict.fromkeys(
                (*columns["person"], "age", "tax_unit_role_input", ANSWER, *PARTS)
            )
        )
    return _checked_staging_rung(
        _load_staging_columns(
            args.staging_h5,
            columns,
            expected_sha256=staging_sha256,
            column_prefixes=_MATERIALIZE_COLUMN_PREFIXES,
        ),
        args,
        staging_summary,
    )


def _with_stored_columns(staging, selected, *, staging_h5: Path):
    """``selected`` with every stored column of its households' rows.

    ``staging`` is the staging H5 ``staging_h5``, open to be read some
    households at a time (:func:`_open_staging_households`), and
    ``selected`` some of its households, in stored order, with some of its
    columns: the columns materialize loads, as its steps left them, of the
    drawn households or of a household batch. The result keeps
    ``selected``'s rows, row labels, weights, strata, mass log and metadata,
    and its columns' values (ACS take-up's filled cells among them); every
    other stored column comes from the file, in stored column order and
    exactly as the whole load holds it, and a column ``selected`` holds that
    the file does not store follows them, in ``selected``'s order, as when a
    step adds it to the whole load. Number and Boolean columns are read for
    the selected rows; string, object and nullable-Boolean columns are
    decoded whole when the file is opened, and only the selected rows are
    kept (tracker task 3.1 · 7).
    """

    from microcosm.frame import Frame

    household_ids = selected.table("household")["household_id"].to_numpy()
    positions = np.searchsorted(staging.household_ids, household_ids)
    found = positions < staging.n_households
    if not found.all() or not np.array_equal(
        staging.household_ids[positions], household_ids
    ):
        raise SystemExit(
            f"The staging H5 {staging_h5} does not hold every household "
            "materialize selected; refusing to read it again."
        )
    stored = staging.select(positions)
    tables = {}
    for entity in selected.entities:
        table = stored.table(entity)
        selected_table = selected.table(entity)
        id_column = selected.schema.entity_id_column(entity)
        if not table.index.equals(selected_table.index) or not np.array_equal(
            table[id_column].to_numpy(), selected_table[id_column].to_numpy()
        ):
            raise SystemExit(
                f"The staging H5 {staging_h5} read for the selected households "
                f"gives other {entity} rows than materialize selected."
            )
        table = table.copy(deep=False)
        for column in selected_table.columns:
            table[column] = selected_table[column]
        tables[entity] = table
    del stored
    return Frame.adopt(
        tables,
        selected.schema,
        {entity: selected.weights_for(entity) for entity in selected.weighted_entities},
        selected.strata,
        mass_log=selected.mass_log,
        metadata=selected.metadata,
    )


def _finalize_columns() -> dict[str, tuple[str, ...]]:
    """The calibrated H5 columns finalize's checks read, per entity table.

    Every check finalize runs reads only these columns, ids and memberships
    (always loaded) and the household weights. The loader includes
    ``weeks_worked``, ``AGEP``, ``ssi_reported``, ``tract_geoid``, ``VEH``,
    ``state_fips`` and the survey evidence (``PRCITSHP``, ``PENATVTY``,
    ``PEINUSYR``, ``A_AGE``, ``CIT``, ``POBP``, ``YOEP``) when stored,
    leaving them absent otherwise, as in the whole load. The
    block-location columns are listed whether or not the staging run used the
    block rule, so the list does not depend on the ladder.
    """

    from microcosm.build.us_runtime.acs_local_work_disability import (
        ACS_DISABILITY_ITEMS,
    )
    from microcosm.build.us_runtime.block_location import (
        US_BLOCK_LOCATION_GEOGRAPHY_COLUMNS,
    )
    from microcosm.build.us_runtime.hours_worked import (
        US_HOURS_WORKED_OUTPUT_COLUMNS,
    )
    from microcosm.build.us_runtime.puma_ladder import (
        US_PUMA_LADDER_COLUMNS,
        US_PUMA_LADDER_TRACT_COLUMN,
    )

    person = (
        spine_column("person"),
        # Local hours and the hours-worked check (weeks_worked when stored).
        *US_HOURS_WORKED_OUTPUT_COLUMNS,
        # Ages: take-up, Head Start, SSI disability; AGEP for the ACS
        # work-disability items and the SNAP receipt anchors.
        "age",
        "AGEP",
        # Take-up: the engine-free fills on person rows and Medicare coverage.
        *(
            column
            for entity, column in ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS
            if entity == "person"
        ),
        "HINS3",
        # Immigration labels, entry clock and ASEC and ACS cohort evidence.
        *ACS_LOCAL_IMMIGRATION_COLUMNS,
        "PRCITSHP",
        "PENATVTY",
        "PEINUSYR",
        "A_AGE",
        "CIT",
        "POBP",
        "YOEP",
        # Work disability: flags, ACS difficulty items and SSI amounts.
        *ACS_LOCAL_DISABILITY_COLUMNS,
        *ACS_DISABILITY_ITEMS,
        "SSIP",
        # Transferred income leaves.
        *ACS_LOCAL_INCOME_TRANSFER_COLUMNS,
        # SSI disability criteria, SSI and Medicaid take-up and their anchors.
        ACS_LOCAL_SSI_DISABILITY_COLUMN,
        "ssi_reported",
        *ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS,
        "HINS4",
        # SNAP receipt anchors.
        "RELSHIPP",
        "PAP",
        # WIC take-up (microcosm#1154) and the ESI employer-premium gates
        # (microcosm#454), which read the raw ASEC fields and source ids.
        US_WIC_TAKE_UP_COLUMN,
        *ACS_LOCAL_ESI_PREMIUM_GATE_PERSON_COLUMNS,
    )
    household = (
        spine_column("household"),
        # PUMA ladder (tract_geoid when stored), block location, immigration
        # and SSI/Medicaid state shares.
        "state_fips",
        *US_PUMA_LADDER_COLUMNS,
        US_PUMA_LADDER_TRACT_COLUMN,
        *US_BLOCK_LOCATION_GEOGRAPHY_COLUMNS,
        # Take-up: vehicles, ACS vehicles available and household kind.
        US_VEHICLES_OWNED_COLUMN,
        "VEH",
        "TYPEHUGQ",
        # SNAP receipt anchors.
        "FS",
        # The ESI employer-premium gates.
        *ACS_LOCAL_ESI_PREMIUM_GATE_HOUSEHOLD_COLUMNS,
    )
    # EITC take-up is a tax-unit flag (microcosm#1675).
    tax_unit = (
        spine_column("tax_unit"),
        US_EITC_TAKE_UP_OUTPUT_COLUMN,
    )
    spm_unit = (
        spine_column("spm_unit"),
        *ACS_LOCAL_TAKE_UP_COLUMNS,
        "receives_snap",
        "receives_tanf",
        *(
            column
            for entity, column in ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS
            if entity == "spm_unit"
        ),
        "takes_up_housing_assistance_if_eligible",
    )
    return {
        "person": tuple(dict.fromkeys(person)),
        "household": tuple(dict.fromkeys(household)),
        "tax_unit": tax_unit,
        "spm_unit": tuple(dict.fromkeys(spm_unit)),
    }


def _finalize_column_prefixes() -> dict[str, tuple[str, ...]]:
    """Name prefixes of the calibrated H5 columns finalize also loads.

    The block-location check reads one ``congressional_district_geoid__<plan>``
    column for each non-primary congressional district plan the block ladder
    carries (``location_geography_columns``). The plans are known only from
    the ladder, so every stored column with that prefix is loaded.
    """

    from microcosm.build.us_runtime.block_location import US_CD_PLAN_COLUMN_PREFIX

    return {"household": (US_CD_PLAN_COLUMN_PREFIX,)}


def _package_columns() -> dict[str, tuple[str, ...]]:
    """The calibrated H5 columns package's checks read, per entity table.

    The work-experience, SPM measurement, local hours and self-employment
    checks read only these columns and the ids and memberships (always
    loaded); none reads weights. ``_require_stored_inputs`` reads column names
    from the file's metadata, not the frame. The SPM check reads some columns
    only when stored: the support provenance columns, the declared SPM
    universe, the household support channel, and the ASEC record-type fields,
    whose presence refuses the file.
    """

    from microcosm.build.us_runtime.acs_transfer import (
        ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS,
    )
    from microcosm.build.us_runtime.hours_worked import (
        US_HOURS_WORKED_POOL_OUTPUT_COLUMNS,
    )
    from microcosm.build.us_runtime.spm_universe_source import (
        ASEC_RECORD_TYPE_FIELDS,
    )

    person = (
        spine_column("person"),
        # Work experience.
        *US_ORG_OCCUPATION_AND_WORK_EXPERIENCE_OUTPUT_COLUMNS,
        # Local hours.
        *US_HOURS_WORKED_POOL_OUTPUT_COLUMNS,
        # Self-employment identity: SEMP and its leaves, the line-32 leaves and
        # the tax-unit role; age when stored.
        "SEMP",
        "ADJINC",
        "self_employment_income_before_lsr",
        *ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS,
        "partnership_income",
        "s_corp_income",
        "passive_partnership_s_corp_income",
        "tax_unit_role_input",
        # SPM measurement: the adult rule, ASEC SPM units and support
        # provenance.
        "is_spm_independent_minor_role",
        "age",
        "SPM_ID",
        "person_support_clone_index",
        "person_spine_source_id",
        "person_support_channel",
        "person_source_id",
        *ASEC_RECORD_TYPE_FIELDS,
    )
    household = (
        spine_column("household"),
        "household_support_channel",
        "TYPEHUGQ",
        *ASEC_RECORD_TYPE_FIELDS,
    )
    spm_unit = ("spm_unit_spm_universe_status",)
    return {
        "person": tuple(dict.fromkeys(person)),
        "household": tuple(dict.fromkeys(household)),
        "spm_unit": spm_unit,
    }


def _with_local_take_up(frame, *, seed: int):
    """Seed ACS-row SNAP/TANF take-up (#1019) and the engine-free fills
    (#1022) before any reviewed-null fill. The receipt records the take-up
    entry's thresholds for the fills."""

    thresholds = _local_entry_thresholds("us_local_take_up")
    frame, receipt = with_acs_local_take_up_inputs(
        frame,
        seed=seed,
        discretionary_share_factors=thresholds["discretionary_share_factors"],
        medicare_aged_share_floor=thresholds["medicare_aged_share_floor"],
        head_start_share_factors=thresholds["head_start_share_factors"],
    )
    for column, entry in receipt["programs"].items():
        log(
            f"ACS take-up {column}: filled {entry['filled_rows']:,} rows, "
            f"weighted ACS share {entry['weighted_take_up_share']:.3f}"
        )
    for column, entry in receipt["engine_free_fills"]["columns"].items():
        log(f"ACS engine-free fill {column}: filled {entry['filled_rows']:,} rows")
    available = receipt["engine_free_fills"][ACS_VEHICLES_AVAILABLE_RECEIPT]
    log(
        "ACS VEH (vehicle availability; written to no engine input): "
        f"{available['housing_units']:,} housing units, "
        f"{available['top_coded_rows']:,} top-coded, weighted share with a "
        "vehicle available "
        f"{available['weighted_housing_unit_share_with_vehicle_available']:.3f}"
    )
    audit = receipt["engine_free_fills"]["columns"]["takes_up_medicare_if_eligible"][
        "hins3_audit"
    ]
    for kind in ("blank", "invalid"):
        counts = audit[kind]
        log(
            f"ACS HINS3 {kind} (read as not covered; informational): "
            f"{counts['rows']:,} rows, weight {counts['weight']:,.0f}; at 65+ "
            f"{counts['rows_65_plus']:,} rows, weight {counts['weight_65_plus']:,.0f}"
        )
    return frame, receipt


def _recorded_take_up(identity: dict) -> dict:
    """The ACS take-up assignment materialize calibrated against, or refuse.

    The consumer export re-derives the flags with the recorded seed and must
    reproduce the recorded digest, so both engine passes see the same flags.
    A receipt without the engine-free fills is a pre-#1022 checkpoint, whose
    ACS rows reached the engine pass with three SNAP-relevant defaults; one
    whose fills omit a column (Head Start take-up) predates that fill. One
    whose fills record ``household_vehicles_owned``, or carry no ACS ``VEH``
    availability receipt, wrote ``VEH`` (vehicles available, leased and
    employer-provided ones included) as the owned count, which the #1064
    review withdrew. Its engine pass and digest cover counts this build no
    longer writes, so it is refused here, before calibration, rather than at
    the export's digest check.
    """

    receipt = identity.get("acs_local_take_up")
    fills = receipt.get("engine_free_fills") if isinstance(receipt, dict) else None
    if (
        not isinstance(receipt, dict)
        or type(receipt.get("seed")) is not int
        or not isinstance(receipt.get("assigned_sha256"), str)
    ):
        raise SystemExit(
            "run_identity.json records no ACS local take-up assignment "
            "(microcosm#1019): the checkpoint was materialized with every ACS "
            "SPM unit default-filled to take up SNAP and TANF. Re-run --stage "
            "materialize."
        )
    if (
        not isinstance(fills, dict)
        or fills.get("issue") != ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE
    ):
        raise SystemExit(
            "run_identity.json records no ACS engine-free fills "
            f"({ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE}): the checkpoint was "
            "materialized with every ACS row's discretionary ABAWD exemption, "
            "housing-assistance receipt and Medicare take-up at the engine "
            "default. Re-run --stage materialize."
        )
    columns = fills.get("columns")
    if not isinstance(columns, dict) or any(
        column not in columns for _, column in ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS
    ):
        raise SystemExit(
            "run_identity.json records ACS engine-free fills without Head Start "
            f"take-up ({ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE}): the checkpoint was "
            "materialized with every Head Start-eligible ACS child taking Head "
            "Start up. Re-run --stage materialize."
        )
    if US_VEHICLES_OWNED_COLUMN in columns or not isinstance(
        fills.get(ACS_VEHICLES_AVAILABLE_RECEIPT), dict
    ):
        raise SystemExit(
            "run_identity.json records ACS VEH written as the owned vehicle "
            f"count ({ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE}, #1064 review): VEH "
            "counts vehicles available, leased and employer-provided ones "
            "included, and the checkpoint was materialized with it as "
            f"{US_VEHICLES_OWNED_COLUMN}, which San Francisco CAAP, Los "
            "Angeles General Relief and lives_in_vehicle read as an owned "
            "count. Re-run --stage materialize."
        )
    return receipt


class _TakeUpRun:
    """What a take-up step's engine run is, besides its name.

    ``entity`` is the table of its view that the step hands columns of and
    that its results are placed on; ``pass_name`` the national release tool's
    name of its pass in refusals; ``dtype`` the dtype of a run that gives one
    value for each row of ``entity`` (``None`` for the ACA run, which gives a
    tax-unit table); ``arguments`` what every batch of the run is called
    with, besides the batch. (A plain class, not a dataclass: the tests load
    this tool by path without registering it in ``sys.modules``, where
    ``dataclasses`` looks up annotations.)
    """

    def __init__(
        self,
        entity: str,
        pass_name: str,
        dtype=None,
        *,
        arguments: Mapping[str, object] | None = None,
    ) -> None:
        self.entity = entity
        self.pass_name = pass_name
        self.dtype = dtype
        self.arguments = MappingProxyType(dict(arguments or {}))


#: The take-up steps' engine runs, by the national input run each runs as
#: (tracker tasks 2.5 · 2 and 3.1 · 5). A run's name is also the stage of the
#: pooled-stage planner that plans its pool, and the name its records and
#: pool reports carry (``LOCAL_AREA_STAGES`` in
#: ``microcosm.build.pool_planner``).
_TAKE_UP_RUNS: Mapping[str, _TakeUpRun] = MappingProxyType(
    {
        DECEMBER_SSI_RUN: _TakeUpRun("person", "_DECEMBER_SSI_PASS", np.float64),
        MEDICAID_ELIGIBILITY_RUN: _TakeUpRun(
            "person", "_MEDICAID_ELIGIBILITY_PASS", np.bool_
        ),
        ACA_SOURCE_INPUT_RUN: _TakeUpRun("tax_unit", "_ACA_SOURCE_INPUT_PASS"),
        # microcosm#1712 part B: each SPM unit's share of 2024's twelve months
        # with a positive snap_if_takes_up, the national SNAP stage's basis
        # (microcosm#1713).
        SNAP_ELIGIBILITY_RUN: _TakeUpRun(
            "spm_unit",
            "_SNAP_ELIGIBILITY_PASS",
            np.float64,
            arguments={"benefit_month_share": True},
        ),
    }
)

#: The start of the name of each pooled take-up run's batch directory in the
#: checkpoint directory (tracker task 3.1 · 5).
TAKE_UP_BATCH_DIRECTORY = "take_up_batches"
#: The start of the name of every batch directory materialize's steps make in
#: the checkpoint directory, or made there before: ``do_materialize`` removes
#: the directories with these names that a killed run left. Before tracker
#: task 3.1 · 5 the SSI and Medicaid runs' directories and the SNAP runs'
#: had names of their own; the first is also the fixed directory of runs
#: before tracker task 3.1 · 4a.
MATERIALIZE_BATCH_DIRECTORY_PREFIXES = (
    TAKE_UP_BATCH_DIRECTORY,
    "ssi_medicaid_take_up_batches",
    "snap_take_up_batches",
    MATERIALIZE_CHUNK_DIRECTORY_PREFIX,
)


#: The label the take-up steps' batch files carry in refusals about their
#: writing (tracker task 3.1 · 7); each run's workers read them with their
#: run's own label.
_TAKE_UP_BATCH_FILE_LABEL = "The local-area take-up"
#: The columns the take-up steps assign, which every run's units carry, in
#: each batch's row order, from the frame the step handed the run (tracker
#: task 3.1 · 7): the cells the batch files hold for them are those of the
#: steps' first run.
_TAKE_UP_CARRIED_COLUMNS: tuple[tuple[str, str], ...] = (
    *(("person", column) for column in ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS),
    *(("tax_unit", column) for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS),
)
#: How many times its estimated size a batch file set asks to find free on
#: the disk of its directory before its first file is written.
_TAKE_UP_BATCH_FREE_DISK_FACTOR = 1.5


#: Each table's fills as a take-up run hands them to its batches' workers:
#: per column, the fill value and value type of its :class:`ReviewedFill`.
_UnitFills = dict[str, dict[str, tuple[object, object]]]


class _StagingBatchFiles:
    """Household batch files read from the staging H5 (tracker tasks 3.1 · 7
    and 3.1 · 8).

    ``view`` holds some households of the frame materialize works on, with
    only the columns materialize loads (:func:`_materialize_columns`).
    Each batch of up to ``hh_chunk`` of its households, in its order, is
    given every column ``staging``, the open staging H5, stores for its rows,
    the view's columns taking the view's cells (:func:`_with_stored_columns`);
    the columns in ``formula_owned`` are dropped; its nulls are counted
    (:func:`count_reviewed_nulls` with ``rules``, which also tries each
    registered column's conversion), and it is written to a file of its own
    (``HouseholdBatchFiles``, labelled ``label`` and naming ``writer``, by
    default the national release tool's input-run writer) in a new directory
    inside ``batch_parent`` whose name starts with ``directory_prefix``. With
    ``item``, the file holds what ``item`` returns for the batch's number,
    its household positions in the view and its frame, instead of the frame.
    The batches are those the national batch plan gives the view
    (``household_batch_plan``, its refusal naming ``work``), refusing
    population aggregates unless ``refuse_population_aggregates`` says
    otherwise (``None``: refusing them only for more than one batch); if its
    checks refuse the view, the batches are the plain household batches and
    the refusal is kept in ``plan_refusal``, for the caller to raise before
    its first engine call, where the engine-pass contract raised it. Before
    its first file the store asks for :data:`_TAKE_UP_BATCH_FREE_DISK_FACTOR`
    times the files' estimated size free (:func:`_estimated_batch_file_bytes`).
    A write that fails removes the directory.

    ``mask`` is the person mask of the view over the frame; ``ids`` each
    table's IDs in the view's order; ``batches`` each batch's household
    positions in the view; ``refuse_population_aggregates`` whether the plan
    refuses population aggregates; ``row_positions``, kept only when
    ``keep_row_positions`` is true (the take-up runs set their units' cells
    by them), each batch's positions of its rows of each table in the view,
    in the batch's order; ``counts`` each batch's null counts, one mapping
    per table in the frame's table order; ``files`` the files; ``directory``
    the directory and the parent it made. :meth:`remove` removes the
    directory. (A plain class, for the reason :class:`_TakeUpRun` gives.)
    """

    def __init__(
        self,
        staging,
        view,
        *,
        staging_h5: Path,
        mask: np.ndarray,
        hh_chunk: int,
        batch_parent: Path,
        formula_owned: set[str],
        rules: ReviewedNullRules,
        work: str,
        label: str = _TAKE_UP_BATCH_FILE_LABEL,
        writer: str | None = None,
        directory_prefix: str = TAKE_UP_BATCH_DIRECTORY,
        refuse_population_aggregates: bool | None = True,
        keep_row_positions: bool = True,
        item: Callable[[int, np.ndarray, Frame], object] | None = None,
    ) -> None:
        import build_us_fiscal_refresh_release as release_tool

        self.mask = mask
        self.ids = {
            entity: view.table(entity)[view.schema.entity_id_column(entity)].to_numpy(
                copy=True
            )
            for entity in view.entities
        }
        try:
            plan = household_batch_plan(
                view,
                hh_chunk,
                refuse_population_aggregates=refuse_population_aggregates,
                work=work,
            )
            self.batches, self.plan_refusal = plan.batches, None
            self.refuse_population_aggregates = plan.refuse_population_aggregates
        except ValueError as error:
            self.batches = tuple(
                household_position_batches(view.n("household"), hh_chunk)
            )
            # Kept without its traceback, whose frames would keep the staging
            # reader and this view in memory until the run raises it.
            self.plan_refusal = _without_tracebacks(error)
            self.refuse_population_aggregates = (
                len(self.batches) > 1
                if refuse_population_aggregates is None
                else bool(refuse_population_aggregates)
            )
        self.row_positions: list[dict[str, np.ndarray]] | None = (
            [] if keep_row_positions else None
        )
        self.counts: list[list[dict]] = []
        self.directory = new_household_batch_directory(
            batch_parent, prefix=directory_prefix
        )
        try:
            batch_items = self._batch_items(
                staging,
                view,
                staging_h5=staging_h5,
                formula_owned=formula_owned,
                rules=rules,
                item=item,
            )
            # The first batch is built before the store, for the estimate;
            # the list hands the store the only reference to it.
            first = [next(batch_items)]
            estimate = _estimated_batch_file_bytes(
                first[0], view, households=len(self.batches[0])
            )
            self.files = HouseholdBatchFiles(
                self.directory[0],
                itertools.chain(_handed_once(first), batch_items),
                label=label,
                writer=(
                    release_tool._INPUT_RUN_BATCH_FILE_WRITER
                    if writer is None
                    else writer
                ),
                required_free_bytes=int(_TAKE_UP_BATCH_FREE_DISK_FACTOR * estimate),
            )
        except BaseException:
            self.remove()
            raise

    def _batch_items(
        self,
        staging: LegacyCalibratedUSH5Households,
        view: Frame,
        *,
        staging_h5: Path,
        formula_owned: set[str],
        rules: ReviewedNullRules,
        item: Callable[[int, np.ndarray, Frame], object] | None,
    ) -> Iterator[object]:
        """Each batch's frame, or what ``item`` makes of it, in batch order."""

        position_of = (
            {
                entity: pd.Index(
                    view.table(entity)[view.schema.entity_id_column(entity)].to_numpy()
                )
                for entity in view.entities
            }
            if self.row_positions is not None
            else None
        )
        for number, household_positions in enumerate(self.batches):
            selected = select_households_by_position(view, household_positions)
            if position_of is not None:
                positions = {}
                for entity in selected.entities:
                    ids = selected.table(entity)[
                        selected.schema.entity_id_column(entity)
                    ].to_numpy()
                    found = position_of[entity].get_indexer(ids)
                    if (found < 0).any():
                        raise RuntimeError(
                            f"A household batch holds {entity} rows its view "
                            "does not hold."
                        )
                    positions[entity] = found.astype(np.int64)
                self.row_positions.append(positions)
            batch_frame = _with_stored_columns(staging, selected, staging_h5=staging_h5)
            del selected
            counts = []
            projected_tables = {}
            for entity in batch_frame.entities:
                table = batch_frame.table(entity)
                held = sorted(set(table.columns) & formula_owned)
                for column in held:
                    del table[column]
                if held:
                    projected_tables[entity] = table
                counts.append(
                    count_reviewed_nulls(
                        entity, table, reviewed_null_origin_tags(entity, table), rules
                    )
                )
            if projected_tables:
                # A frame's tables are read-only: the batch written is the
                # frame with the projected tables put back.
                batch_frame = batch_frame.replace_tables(**projected_tables)
            del projected_tables
            self.counts.append(counts)
            batch_item = (
                batch_frame
                if item is None
                else item(number, household_positions, batch_frame)
            )
            del batch_frame
            yield batch_item
            del batch_item

    def remove(self) -> None:
        """Remove the directory and drop the files."""

        self.files = None
        remove_household_batch_directory(*self.directory)


def _handed_once(items: list) -> Iterator:
    """Yield each of ``items``, removing it from the list first, so the
    consumer holds the only reference."""

    while items:
        yield items.pop(0)


class _CountedBytes:
    """A file that only counts the bytes written to it."""

    def __init__(self) -> None:
        self.count = 0

    def write(self, data) -> int:
        size = memoryview(data).nbytes
        self.count += size
        return size


def _estimated_batch_file_bytes(
    first_batch, view, *, households: int | None = None
) -> float:
    """About how many bytes the batch files of ``view`` take: its first
    batch (``first_batch``, with every stored column) pickled as a batch file
    is (``HouseholdBatchFiles``), counted without being held, times the
    view's households over the batch's. The other batches differ only in
    their households. ``first_batch`` may also be what a file holds for the
    batch in its place (a materialize chunk, tracker task 3.1 · 8), with
    ``households`` its households."""

    counted = _CountedBytes()
    pickle.dump(first_batch, counted, protocol=pickle.HIGHEST_PROTOCOL)
    if households is None:
        households = first_batch.n("household")
    return counted.count * view.n("household") / max(households, 1)


class _StagingBatchWorker:
    """One take-up run's worker over a batch file set (tracker task 3.1 · 7).

    The release tools' shared worker loader
    (``target_compilation_pool.start_release_tool_worker``) builds one in
    each pool worker; a run without pool workers builds one in this process
    and calls :meth:`run` on each unit in turn. It holds the national release
    tool's ``_InputRunWorker`` over the run's batch files, which reads each
    unit's batch, sets the unit's cells (``InputRunUnit.columns``: the
    columns the steps assign, as the step handed them to the run), then
    fills the batch's reviewed nulls (``fills``: per table, each column's
    fill value and value type as :class:`ReviewedFill` holds them, decided
    over the whole view before the run, :func:`apply_reviewed_fills`) and
    runs the run's per-batch function on it. ``worker_setup``, an importable
    function or ``None``, is called with the national release tool first;
    tests install stand-in engines with it.

    ``national_tool`` names the national release tool as the build process
    loaded it: its module name, path and SHA-256 (``_RELEASE_TOOL_SHA256``).
    A pool worker loads it through the shared loader, which refuses a tool
    whose bytes differ, as the national input runs' workers do, since its
    per-batch functions compute every take-up value. ``None``, which only a
    run in the build process passes, imports the tool it already holds;
    every caller names one or the other. ``engine_version`` carries the
    starting engine versions. The worker refuses another
    when it is made, and again after each batch, by when this process has
    loaded the engine (:func:`_require_started_engine`).
    """

    def __init__(
        self,
        batch_files: Sequence[tuple[str, str]],
        run: str,
        arguments: Mapping[str, object],
        worker_setup: Callable[[ModuleType], None] | None,
        fills: Mapping[str, Mapping[str, tuple[object, object]]],
        national_tool: tuple[str, str, str] | None,
        engine_version: str | tuple[str, str],
    ) -> None:
        if national_tool is None:
            import build_us_fiscal_refresh_release as release_tool
        else:
            from microcosm.build.us_runtime.post_export_pool import (
                release_tool as loaded_release_tool,
            )

            module_name, path, sha256 = national_tool
            release_tool = loaded_release_tool(module_name, path, sha256=sha256)
        if worker_setup is not None:
            worker_setup(release_tool)
        _require_started_engine(engine_version)
        self._engine_version = engine_version
        self._fills = {
            entity: {
                column: ReviewedFill(fill_value, value_type)
                for column, (fill_value, value_type) in columns.items()
            }
            for entity, columns in fills.items()
        }
        self._worker = release_tool._InputRunWorker(
            batch_files, run, arguments, prepare_batch=self._fill_reviewed_nulls
        )

    def _fill_reviewed_nulls(self, batch_frame: Frame, _unit: InputRunUnit) -> Frame:
        """The batch with its reviewed nulls filled: each filled table put
        back in a new frame (``Frame.replace_tables``), since a frame's
        tables are read-only."""

        filled_tables = {}
        for entity, fills in self._fills.items():
            if fills:
                table = batch_frame.table(entity)
                apply_reviewed_fills(table, fills)
                filled_tables[entity] = table
        if not filled_tables:
            return batch_frame
        return batch_frame.replace_tables(**filled_tables)

    def run(self, unit: InputRunUnit):
        """The batch's values, or the failure that stopped it, as the
        national tool's worker gives them."""

        result = self._worker.run(unit)
        _require_started_engine(self._engine_version)
        return result

    def compute(self, unit: InputRunUnit):
        """The unit's values, computed in this process; what its batch
        raises is raised as it is (``_InputRunWorker.compute``)."""

        values = self._worker.compute(unit)
        _require_started_engine(self._engine_version)
        return values


class _TakeUpEngineRuns:
    """The engine runs of the take-up steps (tracker tasks 2.5 · 2, 3.1 · 5
    and 3.1 · 7), and the household batch files they read.

    One context serves the SSI and Medicaid step, the ACA step and the SNAP
    step: eight runs of policyengine-us, the December SSI and Medicaid
    eligibility runs over the donor households and then over the ACS
    households, and the ACA source-input run and the SNAP month-share run
    over each. Each step hands it the frame it was given (:meth:`with_frame`),
    which holds only the columns the steps read
    (:func:`_materialize_columns`); the callables of that block compute each
    run from batch files (:class:`_TakeUpFrameRuns`).

    The steps' first run reads the staging H5 ``staging_h5`` once, refusing
    a file whose bytes are not ``staging_sha256``, and writes two batch file
    sets (:class:`_StagingBatchFiles`) in new directories inside
    ``batch_parent`` whose names start with :data:`TAKE_UP_BATCH_DIRECTORY`:
    the households of its person mask and those of the other persons, each
    with every stored column, the frame's columns taking the frame's cells,
    in batches of up to ``hh_chunk`` households, without the formula-owned
    columns; then it closes the file. Every run reads the set of its mask.
    Before a set's first file, its directory's disk must have
    :data:`_TAKE_UP_BATCH_FREE_DISK_FACTOR` times the set's estimated size
    free (``HouseholdBatchFiles``'s ``required_free_bytes``). Leaving the
    context (:meth:`close`) removes both directories.

    ``summary`` is the staging summary at ``summary_path``, if the caller has
    already read it.

    ``workers`` is the materialize stage's request to plan its pools
    (:class:`_LocalPoolPlanning`). Without it (the steps' tests, and the
    county AGI pre-check) every run computes its batches in this process.
    With it, each run's pool is planned once its view is prepared, by the
    pooled-stage planner's local-area stage of the run (:data:`_TAKE_UP_RUNS`,
    tracker tasks 3.1 · 2 and 3.1 · 5), from this process's footprint at
    that moment, the set's batches and the largest batch's households.
    ``worker_setup``, a module-level function, is called in each pool worker
    with the national release tool before its first batch; tests install
    stand-in engines with it. ``engine_version`` identifies the engine
    the stage started on, by default the one installed now; a run's worker that
    finds another one returns no values (:func:`_require_started_engine`). With
    ``workers`` and ``report_pool``, each run hands ``report_pool`` its stage's
    name and ``{"plan": ...}`` once it is planned, and, for a pooled plan, its
    plan and the pool's report (``pool_report_record``) once the pool has
    closed (tracker task 3.1 · 2).
    """

    def __init__(
        self,
        *,
        staging_h5: Path,
        staging_sha256: str,
        summary_path: Path,
        hh_chunk: int,
        batch_parent: Path,
        summary: dict | None = None,
        workers: _LocalPoolPlanning | None = None,
        worker_setup: Callable[[ModuleType], None] | None = None,
        engine_version: str | tuple[str, str] | None = None,
        report_pool: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.staging_h5 = Path(staging_h5)
        self.staging_sha256 = staging_sha256
        self.summary_path = summary_path
        self.summary = summary
        self.hh_chunk = hh_chunk
        self.batch_parent = Path(batch_parent)
        self.workers = workers
        self.worker_setup = worker_setup
        self.engine_version = (
            (
                _installed_engine_version(),
                checked_core(_REPO_ROOT / "uv.lock", stage="take-up"),
            )
            if engine_version is None
            else engine_version
        )
        self.report_pool = report_pool
        self._sets: list[_StagingBatchFiles] | None = None
        self._frame_person_ids: np.ndarray | None = None
        self._formula_owned: set[str] = set()
        self._system = None
        self._rules: ReviewedNullRules | None = None

    def __enter__(self) -> _TakeUpEngineRuns:
        return self

    def __exit__(self, *_exception) -> None:
        self.close()

    def close(self) -> None:
        """Remove the batch file sets' directories and drop what the runs
        read; a later run writes the sets again."""

        sets, self._sets = self._sets or [], None
        self._frame_person_ids = None
        self._system = None
        self._rules = None
        # Last written first: only the first set can have made the batch
        # parent, which it removes only once the other set's directory is
        # gone.
        for staging_set in reversed(sets):
            staging_set.remove()

    @contextmanager
    def with_frame(self, frame):
        """The engine runs of one take-up step over ``frame``, the frame the
        step was given (:class:`_TakeUpFrameRuns`). Leaving the block drops
        the frame; the batch files stay for the next step's runs."""

        runs = _TakeUpFrameRuns(self, frame)
        try:
            yield runs
        finally:
            runs.close()

    def tax_benefit_system(self):
        """The policyengine-us tax-benefit system a run reads an ACA input's
        engine default from (:func:`_with_prepass_pending_defaults`): the one
        the reviewed-null rules read, or one built for it, once."""

        if self._system is None:
            rules = self._rules
            read = (
                rules.context.system
                if rules is not None and rules.context is not None
                else None
            )
            self._system = read if read is not None else _default_reviewed_null_system()
        return self._system

    def reviewed_null_rules(self) -> ReviewedNullRules:
        """The staging register and the engine's inputs, read once
        (:func:`read_reviewed_null_rules`); a refusal is kept in the rules
        and raised by each run's fill decision."""

        if self._rules is None:
            self._rules = read_reviewed_null_rules(
                self.summary_path, system=self._system, summary=self.summary
            )
        return self._rules

    @property
    def formula_owned(self) -> set[str]:
        """The formula-owned columns the batch files leave out."""

        return self._formula_owned

    def staging_set(
        self, frame: Frame, mask: np.ndarray, *, work: str
    ) -> tuple[_StagingBatchFiles, bool]:
        """The batch file set of ``mask``'s households, and whether this call
        wrote it: the steps' first run writes both sets (``work`` names its
        pass in a batch plan's refusal). A frame whose persons are not the
        first run's, or a mask that is neither the first run's nor its
        complement, is refused."""

        written = self._sets is None
        if written:
            self._write_sets(frame, mask, work=work)
        if not np.array_equal(
            frame.table("person")["person_id"].to_numpy(), self._frame_person_ids
        ):
            raise RuntimeError(
                "A take-up step handed its engine runs a frame whose persons "
                "are not those of the frame the steps' batch files were "
                "written from."
            )
        for staging_set in self._sets:
            if np.array_equal(staging_set.mask, mask):
                return staging_set, written and staging_set is self._sets[0]
        raise RuntimeError(
            "A take-up engine run's person mask is neither the steps' first "
            "run's nor its complement, so no batch file set holds its "
            "households."
        )

    def _write_sets(self, frame: Frame, mask: np.ndarray, *, work: str) -> None:
        mask = np.array(mask, dtype=bool, copy=True)
        self._frame_person_ids = frame.table("person")["person_id"].to_numpy(copy=True)
        self._sets = []
        try:
            rules = self.reviewed_null_rules()
            with _open_staging_households(
                self.staging_h5, expected_sha256=self.staging_sha256
            ) as staging:
                self._formula_owned = _formula_owned_column_names(
                    {
                        entity: [
                            *staging.columns(entity),
                            *frame.table(entity).columns,
                        ]
                        for entity in frame.entities
                    }
                )
                for set_mask in (mask, ~mask):
                    if not set_mask.any():
                        continue
                    staging_set = _StagingBatchFiles(
                        staging,
                        frame.select(set_mask),
                        staging_h5=self.staging_h5,
                        mask=set_mask,
                        hh_chunk=self.hh_chunk,
                        batch_parent=self.batch_parent,
                        formula_owned=self._formula_owned,
                        rules=rules,
                        work=work,
                    )
                    self._sets.append(staging_set)
                    written_bytes = sum(
                        Path(path).stat().st_size
                        for path, _sha256 in staging_set.files.files
                    )
                    log(
                        "take-up engine pre-pass: wrote "
                        f"{len(staging_set.files)} batch file(s) of up to "
                        f"{self.hh_chunk:,} households, every stored column, "
                        f"{written_bytes:,} bytes, to {staging_set.directory[0]}"
                    )
        except BaseException:
            self.close()
            raise
        gc.collect()


class _TakeUpFrameRuns:
    """One take-up step's engine runs over the frame it handed
    :meth:`_TakeUpEngineRuns.with_frame`.

    :meth:`values` and :meth:`aca_tax_units` give the step's engine
    callables. Each call builds the view of the masked persons' households
    from the frame with the columns the step hands it
    (:func:`take_up_engine_view`): the frame holds only the columns the
    steps read, so the view is narrow. As the engine-pass contract prepares
    a view (:func:`_prepass_view_contract`), the formula-owned columns are
    dropped and a column a later step assigns reads its engine default where
    it is still null (:func:`_with_prepass_pending_defaults`), in a new frame
    that replaces the view, so only the prepared view is kept while the
    engine runs (microcosm#2198);
    the reviewed-null fills are decided from the null counts of the run's
    batch file set, the columns the steps assign counted on the view
    instead (:func:`decide_reviewed_fills`, which refuses what the
    whole-view fill refused), and a batch plan's refusal is raised. Each
    batch of the run's set (:meth:`_TakeUpEngineRuns.staging_set`) is then
    read from its file, given the view's cells of the columns the steps
    assign (:data:`_TAKE_UP_CARRIED_COLUMNS`) and of those the step handed,
    filled, and handed to the national release tool's per-batch function of
    the run (:class:`_StagingBatchWorker`):

    - in this process, one batch after another, with no request to plan a
      pool, and when the plan keeps the run here (the setting's ``serial``,
      one batch, or no room for one worker);
    - otherwise in the national release tool's pooled runner
      (``_run_input_batches_in_pool``), in pool workers of this tool's
      :class:`_StagingBatchWorker`. The runner hands every batch the run's
      arguments: an ACA run's target tables, a SNAP run's month-share option.

    So each batch is the one the whole view gave before (tracker task
    3.1 · 7). Results are placed by ID, as the national release tool's runs
    place theirs: the value of each person, or for a SNAP run of each SPM
    unit, in the view's order of that table, and for an ACA run each batch's
    columns in a tax-unit table that the national tool's helpers set up from
    the view and give their state take-up rates
    (``_new_aca_source_tax_unit_table``, ``_aca_source_batch_placer``,
    ``_with_state_take_up_rates``). An ID that is not in the view is refused,
    as is a person, SPM unit or tax unit that no batch gave a value or row
    (:meth:`_new_aca_table`). ``records`` holds, as run metadata, each run's
    name, households, persons, plan, batch count, whether it wrote or reused
    the batch files and wall time, for a run whose results are not by person
    also their table (``entity``) and its row count, and for a pooled run its
    pool's worker count and the pool's report.

    :meth:`close` (leaving the ``with_frame`` block) drops the frame.
    """

    def __init__(self, engine: _TakeUpEngineRuns, frame) -> None:
        self._engine = engine
        self._frame = frame
        self.records: list[dict[str, object]] = []

    def close(self) -> None:
        self._frame = None

    def _view(self, mask, columns, *, entity: str):
        if self._frame is None:
            raise RuntimeError(
                "A take-up engine callable was called after its step's "
                "with_frame block ended."
            )
        return take_up_engine_view(self._frame, mask, columns, entity=entity)

    def values(self, run: str):
        """The engine callable of ``run`` (December SSI amounts, Medicaid
        eligibility, or the SNAP month share): given a person mask and the
        columns to set, the run's value for each row of its table in the
        view, indexed by that table's ID: each person, or for a SNAP run each
        SPM unit. Only the prepared view is kept while the engine runs, and it
        is freed when the callable returns."""

        def run_values(mask, columns) -> pd.Series:
            return self._run(run, mask, columns)

        return run_values

    def aca_tax_units(self):
        """The ACA step's engine callable: given a person mask, the tax-unit
        columns to set and the target tables, the national release tool's ACA
        source-input table over the view, one row per tax unit with its
        ``tax_unit_id``. Only the prepared view is kept while the engine
        runs, and it is freed when the callable returns."""

        def table(mask, columns, tables) -> pd.DataFrame:
            return self._run(ACA_SOURCE_INPUT_RUN, mask, columns, target_tables=tables)

        return table

    def _prepared(self, run: str, view, staging_set: _StagingBatchFiles, handed):
        """``view`` prepared as the engine-pass contract prepared the whole
        view, and its fills decided. Returns the prepared view, a new frame
        that shares every column the preparation keeps (a frame's tables are
        read-only), the columns each batch's unit carries, by table, and the
        decided fills."""

        engine = self._engine
        entity = _TAKE_UP_RUNS[run].entity
        # The units' cells are taken at the set's row positions, so every
        # table must hold the set's rows in the set's order.
        for table_name, set_ids in staging_set.ids.items():
            if not np.array_equal(
                view.table(table_name)[
                    view.schema.entity_id_column(table_name)
                ].to_numpy(),
                set_ids,
            ):
                raise RuntimeError(
                    f"The {INPUT_RUN_LABELS[run]} take-up run's view holds "
                    f"other {table_name} rows, or the same in another order, "
                    "than its batch files."
                )
        projected_tables = {}
        for table_name in view.entities:
            table = view.table(table_name)
            held = sorted(set(table.columns) & engine.formula_owned)
            for column in held:
                del table[column]
            if held:
                projected_tables[table_name] = table
        if projected_tables:
            view = view.replace_tables(**projected_tables)
        del projected_tables
        if _prepass_pending_nulls(view):
            view, pending = _with_prepass_pending_defaults(
                view, engine.tax_benefit_system()
            )
            if pending:
                log(f"pre-pass reads pending cells at the engine default: {pending}")
        carried: dict[str, list[str]] = {}
        for table_name, column in (
            *_TAKE_UP_CARRIED_COLUMNS,
            *((entity, column) for column in handed),
        ):
            if column in view.table(table_name).columns and column not in carried.get(
                table_name, ()
            ):
                carried.setdefault(table_name, []).append(column)
        carried_keys = {
            (table_name, column)
            for table_name, columns in carried.items()
            for column in columns
        }
        rules = engine.reviewed_null_rules()
        counts = [
            {
                key: count
                for key, count in table_counts.items()
                if key not in carried_keys
            }
            for batch_counts in staging_set.counts
            for table_counts in batch_counts
        ]
        for table_name, columns in carried.items():
            table = view.table(table_name)
            counts.append(
                count_reviewed_nulls(
                    table_name,
                    {column: table[column] for column in columns},
                    reviewed_null_origin_tags(table_name, table),
                    rules,
                )
            )
        decision = decide_reviewed_fills(counts, rules, period=PERIOD)
        del counts
        if staging_set.plan_refusal is not None:
            raise staging_set.plan_refusal
        return view, carried, decision

    def _run(
        self,
        run: str,
        mask,
        columns,
        *,
        target_tables=None,
    ):
        """One run over the view of the masked persons' households, built
        for the run's table with ``columns`` set
        (:func:`take_up_engine_view`). Only the prepared view is kept once it
        is prepared (:meth:`_prepared`). Returns the run's value for each row
        of its table, indexed by the table's IDs, or for the ACA run its
        source-input table."""

        import build_us_fiscal_refresh_release as release_tool

        engine = self._engine
        started = time.time()
        take_up_run = _TAKE_UP_RUNS[run]
        entity = take_up_run.entity
        handed = tuple(columns)
        view = self._view(mask, columns, entity=entity)
        del columns
        staging_set, written = engine.staging_set(
            self._frame,
            np.asarray(mask, dtype=bool),
            work=getattr(release_tool, take_up_run.pass_name),
        )
        view, carried, decision = self._prepared(run, view, staging_set, handed)
        batches = staging_set.batches
        plan = (
            None
            if engine.workers is None
            else engine.workers.plan(
                run,
                units=len(batches),
                maximum_batch_size=max(len(batch) for batch in batches),
            )
        )
        if engine.report_pool is not None and plan is not None:
            engine.report_pool(run, {"plan": plan.record()})
        record: dict[str, object] = {
            "run": run,
            "households": int(view.n("household")),
            "persons": int(view.n("person")),
            "plan": None if plan is None else plan.record(),
            "batches": len(batches),
            "batch_files": "written" if written else "reused",
        }
        if entity != "person":
            record["entity"] = entity
            record[f"{entity}s"] = int(view.n(entity))
        arguments = dict(take_up_run.arguments)
        row_ids = None
        if target_tables is None:
            result, filled, place = self._new_values(run, view)
            row_ids = np.array(view.table(entity)[f"{entity}_id"].to_numpy(), copy=True)
        else:
            result, filled, place = self._new_aca_table(view)
            arguments["target_tables"] = target_tables
        units = []
        for batch_index, positions in enumerate(staging_set.row_positions):
            units.append(
                InputRunUnit(
                    run=run,
                    batch=batch_index,
                    n_batches=len(batches),
                    refuse_population_aggregates=(
                        staging_set.refuse_population_aggregates
                    ),
                    columns={
                        table_name: {
                            column: view.table(table_name)[column].array.take(
                                positions[table_name]
                            )
                            for column in columns
                        }
                        for table_name, columns in carried.items()
                    },
                )
            )
        fills: _UnitFills = {
            table_name: {
                column: (fill.fill_value, fill.value_type)
                for column, fill in table_fills.items()
            }
            for table_name, table_fills in decision.fills.items()
        }
        del decision
        if plan is None or plan.serial:
            self._run_here(
                run, staging_set, units, place, fills=fills, arguments=arguments
            )
        else:
            self._run_in_pool(
                run,
                staging_set,
                plan,
                units,
                place,
                fills=fills,
                arguments=arguments,
                record=record,
            )
        del units
        if not filled.all():
            raise RuntimeError(
                f"The {INPUT_RUN_LABELS[run]} take-up batches returned no value "
                f"for {int((~filled).sum()):,} of the view's {len(filled):,} "
                f"{entity} rows."
            )
        if target_tables is not None:
            result = release_tool._with_state_take_up_rates(result, target_tables)
        record["wall_s"] = round(time.time() - started, 1)
        self.records.append(record)
        log(
            f"Engine pre-pass {INPUT_RUN_LABELS[run]} run: {len(result):,} "
            f"{entity} rows of {record['households']:,} households "
            f"({time.time() - started:.1f}s, peak RSS {rss():.2f}GB)"
        )
        if row_ids is None:
            return result
        return pd.Series(result, index=row_ids)

    @staticmethod
    def _new_values(
        run: str, view
    ) -> tuple[np.ndarray, np.ndarray, Callable[[object], None]]:
        """The array of ``run``'s values over ``view``, zeros in its table's
        row order, a flag per row saying whether a batch gave its value, and
        the function that writes one batch's values into the first by ID and
        sets the second."""

        import build_us_fiscal_refresh_release as release_tool

        take_up_run = _TAKE_UP_RUNS[run]
        entity = take_up_run.entity
        id_column = f"{entity}_id"
        row_ids = view.table(entity)[id_column].to_numpy()
        values = np.zeros(len(row_ids), dtype=take_up_run.dtype)
        filled = np.zeros(len(row_ids), dtype=bool)
        row_positions = pd.Series(
            np.arange(len(row_ids), dtype=np.int64), index=row_ids
        )

        def place(batch_result) -> None:
            batch_ids, batch_values = batch_result
            for array, batch_array in ((values, batch_values), (filled, True)):
                release_tool._place_batch_values_by_id(
                    array,
                    row_positions,
                    batch_ids,
                    batch_array,
                    unknown_ids_message=(
                        f"A {INPUT_RUN_LABELS[run]} take-up batch returned "
                        f"{id_column} values not present in its view's {entity} "
                        "table."
                    ),
                )

        return values, filled, place

    @staticmethod
    def _new_aca_table(
        view,
    ) -> tuple[pd.DataFrame, np.ndarray, Callable[[pd.DataFrame], None]]:
        """The ACA run's tax-unit table over ``view`` before its batches run
        (the national release tool's ``_new_aca_source_tax_unit_table``), a
        flag per tax unit saying whether a batch gave its row, and the
        function that writes one batch's columns into the table by tax-unit
        ID (``_aca_source_batch_placer``, which refuses an unknown ID) and
        sets the flags. A tax unit no batch gives a row would otherwise keep
        the values the table starts with, as ineligible (review of PR
        #2236)."""

        import build_us_fiscal_refresh_release as release_tool

        table = release_tool._new_aca_source_tax_unit_table(view)
        place_columns = release_tool._aca_source_batch_placer(table)
        filled = np.zeros(len(table), dtype=bool)
        row_positions = pd.Series(
            np.arange(len(table), dtype=np.int64),
            index=table["tax_unit_id"].to_numpy(),
        )

        def place(batch_tax_unit: pd.DataFrame) -> None:
            place_columns(batch_tax_unit)
            release_tool._place_batch_values_by_id(
                filled,
                row_positions,
                batch_tax_unit["tax_unit_id"].to_numpy(),
                True,
                unknown_ids_message=(
                    f"A {INPUT_RUN_LABELS[ACA_SOURCE_INPUT_RUN]} take-up batch "
                    "returned tax_unit_id values not present in its view's "
                    "tax_unit table."
                ),
            )

        return table, filled, place

    def _run_here(
        self,
        run: str,
        staging_set: _StagingBatchFiles,
        units: list[InputRunUnit],
        place: Callable[[Any], None],
        *,
        fills: _UnitFills,
        arguments: dict[str, Any],
    ) -> None:
        """Compute each unit in this process, one after another, as a pool
        worker computes it, and place its values; the first batch that
        raises stops the run with its own exception."""

        # The build process's own national tool: nothing to check it against.
        worker = _StagingBatchWorker(
            staging_set.files.files,
            run,
            arguments,
            None,
            fills,
            None,
            self._engine.engine_version,
        )
        for unit in units:
            values = worker.compute(unit)
            with automatic_gc_suspended():
                place(values)
                del values
            collect_batch_garbage()
        del worker
        collect_pass_garbage()

    def _run_in_pool(
        self,
        run: str,
        staging_set: _StagingBatchFiles,
        plan,
        units: list[InputRunUnit],
        place: Callable[[Any], None],
        *,
        fills: _UnitFills,
        arguments: dict[str, Any],
        record: dict[str, object],
    ) -> None:
        import build_us_fiscal_refresh_release as release_tool

        from microcosm.build.worker_pool import pool_report_record

        engine = self._engine
        settings = _local_pool_settings(plan, units=len(units))
        # The national runner prints the run's line, and one line when the
        # pool starts holding batches for lack of free memory and one when it
        # stops (tracker task 2.6 · 3), naming the national run.
        report = release_tool._run_input_batches_in_pool(
            staging_set.files,
            units,
            place,
            run=run,
            settings=settings,
            worker_setup=None,
            arguments=arguments,
            worker=(
                __name__,
                str(Path(__file__).resolve()),
                _LOCAL_TOOL_SHA256,
                "_StagingBatchWorker",
                (
                    engine.worker_setup,
                    fills,
                    (
                        release_tool.__name__,
                        str(Path(release_tool.__file__).resolve()),
                        release_tool._RELEASE_TOOL_SHA256,
                    ),
                    engine.engine_version,
                ),
            ),
        )
        if engine.report_pool is not None:
            engine.report_pool(
                run, {"plan": plan.record(), "pool": pool_report_record(report)}
            )
        record.update(
            pool_workers=settings.workers,
            pool=dataclasses.asdict(report),
        )


#: Never-default columns that a later materialize stage assigns on ACS rows:
#: the ACA take-up stage runs after the SSI and Medicaid pre-pass, so that
#: pass's ACS view still carries them null (microcosm#1720).
_PREPASS_PENDING_COLUMNS: tuple[tuple[str, str], ...] = tuple(
    ("tax_unit", column) for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS
)


def _prepass_pending_nulls(view) -> bool:
    """Whether a pending column still holds a null cell on ``view``."""

    for entity, column in _PREPASS_PENDING_COLUMNS:
        table = view.table(entity)
        if column in table.columns and table[column].isna().any():
            return True
    return False


def _with_prepass_pending_defaults(view, system) -> tuple[Frame, dict[str, int]]:
    """Read a pending column's null cells at the engine default.

    Only a pre-pass view gets this: the cells read what the reviewed fill
    gave them before their stage existed (for the ACA inputs, take-up
    ``True``, a ratio of ``1.0`` and no price response), and the stage fills
    them before materialize's engine pass, whose fill refuses a null there.
    Returns the view with those cells filled, and how many there were, by
    column. Both pre-passes read these ACS
    cells at their defaults before the ACA stage assigns them; from
    policyengine-us 2.180.7 Medicaid's adult-group child-coverage test reads
    takes_up_aca_if_eligible, so the pre-passes' Medicaid read sees the
    take-up default (microcosm#1985).
    """

    read: dict[str, int] = {}
    filled_columns: dict[str, dict[str, pd.Series]] = {}
    for entity, column in _PREPASS_PENDING_COLUMNS:
        table = view.table(entity)
        if column not in table.columns:
            continue
        missing = table[column].isna()
        if not missing.any():
            continue
        value, _kind = _resolve_engine_default(system, column)
        filled = table[column].astype(object).where(~missing, value)
        value_type = getattr(system.variables[column], "value_type", None)
        if value_type is bool:
            filled = filled.astype(bool)
        elif value_type is float:
            filled = filled.astype(np.float64)
        filled_columns.setdefault(entity, {})[column] = filled
        read[f"{entity}.{column}"] = int(missing.sum())
    for entity, columns in filled_columns.items():
        view = view.with_columns(entity, **columns)
    return view, read


def _prepass_view_contract(view, *, summary_path: Path, system=None) -> Frame:
    """The frame that materialize's engine-pass contract makes of a pre-pass view.

    The classifier of :func:`project_input_only`, without its copy, then the
    reviewed-null fill. The frame it returns shares every column that neither
    step changes with the view, so a pre-pass never holds a second copy of
    the rows. Its caller keeps the returned frame in place of the view, so
    the columns the fill replaces are freed before the engine runs. (The
    take-up steps' engine runs, :class:`_TakeUpFrameRuns`, apply the same
    contract to their views and batches in parts instead, deciding the fills
    from their batch files, tracker task 3.1 · 7.) A column a later
    materialize stage assigns reads its engine default where it is still
    null (:func:`_with_prepass_pending_defaults`).
    Only such a cell needs the policyengine-us tax-benefit system here, so
    ``system`` is built for it alone when not given; otherwise the
    reviewed-null fill resolves its own, as it did before the ACA stage
    existed. The engine pass that follows refuses population aggregates on
    every view, which also refuses a view whose groups or Medicaid claims
    cross households, so the contract adds no nesting check of its own.
    """

    formula_owned = _formula_owned_columns(view)
    projected_tables = {}
    for entity in view.entities:
        table = view.table(entity)
        held = sorted(set(table.columns) & formula_owned)
        for column in held:
            # ``drop`` would copy the columns that stay in the same pandas
            # block, while the stage still holds the view. ``del`` copies
            # nothing; the dropped column's memory stays with the block's.
            del table[column]
        if held:
            projected_tables[entity] = table
    if projected_tables:
        view = view.replace_tables(**projected_tables)
    if system is None and _prepass_pending_nulls(view):
        from policyengine_us import CountryTaxBenefitSystem

        system = CountryTaxBenefitSystem()
    if system is not None:
        view, pending = _with_prepass_pending_defaults(view, system)
        if pending:
            log(f"pre-pass reads pending cells at the engine default: {pending}")
    view, _fills, _drift = fill_reviewed_nulls(
        view, summary_path, period=PERIOD, system=system
    )
    return view


def _with_local_ssi_medicaid_take_up(
    frame, *, seed: int, targets: dict, engine: _TakeUpEngineRuns
):
    """Assign and gate ACS-row SSI and Medicaid take-up (microcosm#1022).

    Runs before materialize's engine pass, so the CMS enrollment targets
    select enrollees among eligible ACS persons instead of shrinking the
    eligible population; a failed gate stops the stage before the hours of
    materialization. The ACS targets are what the donor rows leave of the SSA
    and CMS counts on the pooled weights, measured with the same two engine
    passes over the donor households (microcosm#1060 review).

    The step hands each engine callable a person mask and the columns to
    set; the callable builds its view from ``frame`` with them and runs the
    engine as ``engine`` says, in this process or in the shared worker pool
    (:class:`_TakeUpEngineRuns`). With a request to plan pools, the receipt's
    ``engine_prepass`` records each of the step's runs, its plan and its pool
    as ``engine_runs``.
    """

    started = time.time()
    thresholds = _local_entry_thresholds("us_local_ssi_medicaid_take_up_materialize")
    with engine.with_frame(frame) as runs:
        try:
            frame, receipt = with_acs_local_ssi_medicaid_take_up(
                frame,
                seed=seed,
                acs_local_ssi_band_relative_tolerance=thresholds[
                    "acs_local_ssi_band_relative_tolerance"
                ],
                ssi_band_targets=targets["ssi_band_targets"],
                medicaid_state_targets=targets["medicaid_state_targets"],
                medicaid_substitutions=targets["medicaid_substitutions"],
                uncapped_ssi=runs.values(DECEMBER_SSI_RUN),
                medicaid_eligibility=runs.values(MEDICAID_ELIGIBILITY_RUN),
            )
        except ValueError as exc:
            raise SystemExit(
                "ACS local SSI/Medicaid take-up stage failed "
                f"({ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE}): {exc}"
            ) from exc
    receipt["engine_prepass"].update(
        stage_wall_s=round(time.time() - started, 1),
        hh_chunk=engine.hh_chunk,
        peak_rss_gb=round(rss(), 2),
    )
    if engine.workers is not None:
        receipt["engine_prepass"]["engine_runs"] = runs.records
    # The check run stops the step here when the check blocks; the receipt
    # records the verdict under the gate's own name.
    gate = _local_check(
        "local.ssi_medicaid_take_up_materialize",
        EvidenceContext(frame=frame, artifacts={"ssi_medicaid_receipt": receipt}),
    )
    receipt["gate"] = {
        "name": ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME,
        "passed": gate.passed,
        "failures": list(gate.failures),
    }
    for program in ("ssi", "medicaid"):
        entry = receipt[program]
        log(
            f"ACS take-up {entry['column']}: filled {entry['filled_rows']:,} rows, "
            f"weighted ACS share {entry['weighted_take_up_share']:.3f}"
        )
    return frame, receipt


def _write_ssi_medicaid_take_up(frame, path: Path) -> str:
    """Record the ACS persons' SSI/Medicaid take-up; return the file sha256."""

    assignment = acs_local_ssi_medicaid_take_up_assignment(frame)
    person_ids = assignment["person_id"].to_numpy()
    if person_ids.dtype == object:
        person_ids = person_ids.astype(str)
    with Path(path).open("wb") as handle:
        np.savez(
            handle,
            person_id=person_ids,
            **{
                column: assignment[column].to_numpy(dtype=bool)
                for column in ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS
            },
        )
    return _sha256(path)


def _recorded_ssi_medicaid_take_up(identity: dict, checkpoint_dir: Path):
    """The ACS SSI/Medicaid take-up materialize assigned, or refuse.

    Returns the run-identity receipt and the recorded assignment file. A
    checkpoint without a passing receipt, or whose file is missing or changed,
    was materialized with every eligible ACS person taking SSI and Medicaid
    up (the engine default), or cannot prove what it calibrated against.
    """

    receipt = identity.get("acs_local_ssi_medicaid_take_up")
    recorded = receipt.get("assignment_file") if isinstance(receipt, dict) else None
    gate = receipt.get("gate") if isinstance(receipt, dict) else None
    if (
        not isinstance(receipt, dict)
        or receipt.get("issue") != ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE
        or receipt.get("method") != ACS_LOCAL_SSI_MEDICAID_TAKE_UP_METHOD
        or type(receipt.get("seed")) is not int
        or not isinstance(receipt.get("assigned_sha256"), str)
        or not isinstance(gate, dict)
        or gate.get("passed") is not True
        or not isinstance(recorded, dict)
        or recorded.get("name") != ACS_SSI_MEDICAID_TAKE_UP_FILENAME
        or not isinstance(recorded.get("sha256"), str)
    ):
        raise SystemExit(
            "run_identity.json records no passing ACS local SSI/Medicaid take-up "
            f"assignment ({ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE}): the checkpoint "
            "was materialized with every eligible ACS person taking SSI and "
            "Medicaid up (the engine default). Re-run --stage materialize."
        )
    path = Path(checkpoint_dir) / ACS_SSI_MEDICAID_TAKE_UP_FILENAME
    if not path.is_file() or _sha256(path) != recorded["sha256"]:
        raise SystemExit(
            f"The recorded ACS SSI/Medicaid take-up assignment {path} is missing "
            f"or changed since materialize ({ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE})."
            " Re-run --stage materialize."
        )
    return receipt, path


def _with_recorded_ssi_medicaid_take_up(frame, receipt: dict, path: Path):
    """Apply the recorded ACS SSI/Medicaid take-up; refuse a mismatch."""

    columns = ("person_id", *ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS)
    try:
        with np.load(path, allow_pickle=False) as recorded:
            table = pd.DataFrame({column: recorded[column] for column in columns})
        return with_recorded_acs_local_ssi_medicaid_take_up(
            frame, table, assigned_sha256=receipt["assigned_sha256"]
        )
    except (KeyError, OSError, ValueError) as exc:
        raise SystemExit(
            "The consumer export cannot reproduce the ACS SSI/Medicaid take-up "
            f"materialize calibrated against ({ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE}):"
            f" {exc} Re-run --stage materialize against this staging file."
        ) from exc


def _with_local_aca_take_up(
    frame, *, seed: int, targets: dict, engine: _TakeUpEngineRuns
):
    """Assign the ACS rows' ACA inputs and grade them (#1720, #1985).

    The inputs are subsidized and unsubsidized take-up, the plan ratio and
    the price-response inputs of policyengine-us 2.180.7. Runs after the SSI
    and Medicaid assignment and before materialize's engine pass, so the
    state CMS counts select takers among eligible ACS units instead of
    shrinking their weights. Each ACS target
    is what the donor rows leave of the fiscal lane's state counts on the
    pooled weights, measured with one more household-batched engine pass
    over the donor households, then one over the ACS households.

    The grade is report-only: its entry in us/checks.json is diagnostic, so
    the check run records it and never stops the stage on it. It goes
    into the receipt, a failure is logged, and the stage goes on; a grade
    that cannot run is recorded as a failure, with the check run's line. Only
    an input the stage cannot run on stops it.

    The step hands its engine callable a person mask, the tax-unit columns to
    set and the target tables; the callable builds its view from ``frame``
    with them and computes the fiscal lane's ACA source-input run over it as
    ``engine`` says, in this process or in the shared worker pool
    (:class:`_TakeUpEngineRuns`, tracker task 3.1 · 5). With a request to
    plan pools, the receipt's ``engine_prepass`` records both runs as
    ``engine_runs``.
    """

    started = time.time()
    with engine.with_frame(frame) as runs:
        try:
            frame, receipt = with_acs_local_aca_take_up(
                frame,
                seed=seed,
                target_tables=targets["target_tables"],
                aca_tax_units=runs.aca_tax_units(),
                period=PERIOD,
            )
        except ValueError as exc:
            raise SystemExit(
                "ACS local ACA take-up stage failed "
                f"({ACS_LOCAL_ACA_TAKE_UP_ISSUE}): {exc}"
            ) from exc
    receipt["engine_prepass"].update(
        stage_wall_s=round(time.time() - started, 1),
        hh_chunk=engine.hh_chunk,
        peak_rss_gb=round(rss(), 2),
    )
    if engine.workers is not None:
        receipt["engine_prepass"]["engine_runs"] = runs.records
    gate = _local_check(
        "local.aca_take_up_materialize",
        EvidenceContext(frame=frame, artifacts={"aca_receipt": receipt}),
    )
    grade = {
        "name": ACS_LOCAL_ACA_TAKE_UP_GATE_NAME,
        "passed": gate.passed,
        "failures": list(gate.failures),
    }
    receipt["gate"] = {**grade, "report_only": True}
    if not grade["passed"]:
        log(
            "WARNING ACS local ACA take-up grade (report-only, "
            f"{ACS_LOCAL_ACA_TAKE_UP_ISSUE}): " + "; ".join(grade["failures"])
        )
    for key in ("take_up", "unsubsidized_take_up", "plan_ratio"):
        entry = receipt[key]
        log(f"ACS take-up {entry['column']}: filled {entry['filled_rows']:,} rows")
    log(
        "ACS ACA take-up: weighted share of eligible units "
        f"{receipt['take_up']['weighted_take_up_share_of_eligible']}; "
        "unsubsidized buyers' weighted share of their pool "
        f"{receipt['unsubsidized_take_up']['weighted_buyer_share_of_eligible']}"
    )
    for key, label, share in (
        ("anchor", "ACS ACA anchors", receipt["take_up"]["anchor_share_of_takers"]),
        (
            "unsubsidized_anchor",
            "ACS unsubsidized ACA anchors",
            receipt["unsubsidized_take_up"]["anchor_share_of_buyers"],
        ),
    ):
        anchor = receipt.get(key) or {}
        thinning = anchor.get("thinning") or {}
        log(
            f"{label}: {anchor.get('anchored_tax_units')} kept, "
            f"{thinning.get('thinned_tax_units')} thinned in "
            f"{len(thinning.get('thinned_states') or [])} state(s); anchor share "
            f"{share}"
        )
    price = receipt["price_response"]
    log(
        f"ACS ACA price-response inputs: {price['derived_rows']:,} derived, "
        f"{price['static_rows']:,} static; "
        f"{price['draws_not_reproducing_take_up']} derived draw(s) do not "
        "reproduce their flag"
    )
    return frame, receipt


def _write_aca_take_up(frame, path: Path) -> str:
    """Record the ACS tax units' ACA inputs; return the file sha256."""

    assignment = acs_local_aca_take_up_assignment(frame)
    tax_unit_ids = assignment["tax_unit_id"].to_numpy()
    if tax_unit_ids.dtype == object:
        tax_unit_ids = tax_unit_ids.astype(str)
    flags = {ACS_LOCAL_ACA_TAKE_UP_COLUMN, ACS_LOCAL_ACA_UNSUBSIDIZED_TAKE_UP_COLUMN}
    with Path(path).open("wb") as handle:
        np.savez(
            handle,
            tax_unit_id=tax_unit_ids,
            **{
                column: assignment[column].to_numpy(
                    dtype=bool if column in flags else np.float64
                )
                for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS
            },
        )
    return _sha256(path)


def _recorded_aca_take_up(identity: dict, checkpoint_dir: Path):
    """The ACS ACA take-up materialize assigned, or refuse.

    Returns the run-identity receipt and the recorded assignment file. A
    checkpoint without the receipt, or whose file is missing or changed, was
    materialized with every eligible ACS tax unit taking up the premium tax
    credit at the benchmark plan (the engine defaults), or cannot prove
    what it calibrated against. The receipt's grade is report-only, so its
    verdict is not required here.
    """

    receipt = identity.get("acs_local_aca_take_up")
    recorded = receipt.get("assignment_file") if isinstance(receipt, dict) else None
    if (
        not isinstance(receipt, dict)
        or receipt.get("issue") != ACS_LOCAL_ACA_TAKE_UP_ISSUE
        or receipt.get("method") != ACS_LOCAL_ACA_TAKE_UP_METHOD
        or type(receipt.get("seed")) is not int
        or not isinstance(receipt.get("assigned_sha256"), str)
        or not isinstance(recorded, dict)
        or recorded.get("name") != ACS_ACA_TAKE_UP_FILENAME
        or not isinstance(recorded.get("sha256"), str)
    ):
        raise SystemExit(
            "run_identity.json records no ACS local ACA take-up assignment "
            f"({ACS_LOCAL_ACA_TAKE_UP_ISSUE}): the checkpoint was materialized "
            "with every eligible ACS tax unit taking up the premium tax credit "
            "at the benchmark plan (the engine defaults). Re-run --stage "
            "materialize."
        )
    path = Path(checkpoint_dir) / ACS_ACA_TAKE_UP_FILENAME
    if not path.is_file() or _sha256(path) != recorded["sha256"]:
        raise SystemExit(
            f"The recorded ACS ACA take-up assignment {path} is missing or "
            f"changed since materialize ({ACS_LOCAL_ACA_TAKE_UP_ISSUE}). Re-run "
            "--stage materialize."
        )
    return receipt, path


def _with_recorded_aca_take_up(frame, receipt: dict, path: Path):
    """Apply the recorded ACS ACA inputs; refuse a mismatch.

    A file recorded before policyengine-us 2.180.7 holds only take-up and
    the plan ratio, so it is refused: re-run materialize (microcosm#1985).
    """

    columns = ("tax_unit_id", *ACS_LOCAL_ACA_TAKE_UP_COLUMNS)
    try:
        with np.load(path, allow_pickle=False) as recorded:
            table = pd.DataFrame({column: recorded[column] for column in columns})
        return with_recorded_acs_local_aca_take_up(
            frame, table, assigned_sha256=receipt["assigned_sha256"]
        )
    except (KeyError, OSError, ValueError) as exc:
        raise SystemExit(
            "The consumer export cannot reproduce the ACS ACA take-up "
            f"materialize calibrated against ({ACS_LOCAL_ACA_TAKE_UP_ISSUE}): "
            f"{exc} Re-run --stage materialize against this staging file."
        ) from exc


def _snap_fill_reviewed_income_nulls(
    summary_path: Path,
    *,
    dtypes: Mapping | None = None,
    engine=None,
    system=None,
    summary: dict | None = None,
) -> tuple[str, ...]:
    """Person columns the engine pass fills with what the joint SNAP fill reads
    for a null: zero, or False for ``is_household_head``.

    The fill's income ratio reads a null input that way; the released file
    holds the engine default there only for a column :func:`fill_reviewed_nulls`
    fills. So a column is listed only if the fill reads it as a default
    (:data:`SNAP_FILL_NULL_AS_DEFAULT_COLUMNS`) and that pass fills it: an
    engine input the register names, neither a declared dataset source input
    nor a :data:`NEVER_DEFAULT_FILLED` column, whose default, filled and cast
    as that fill does it into a null of the column's type in ``dtypes`` (the
    person table's; a float column without them), is zero (False for the head
    flag). ``summary`` is the staging summary, if the caller has already read
    it.
    """

    context = _reviewed_null_context(
        summary_path, engine=engine, system=system, summary=summary
    )
    columns = []
    for entity, column in sorted(context.register):
        if (
            entity != "person"
            or column not in SNAP_FILL_NULL_AS_DEFAULT_COLUMNS
            or column not in context.input_names
            or column in context.declared
            or (entity, column) in NEVER_DEFAULT_FILLED
            or column not in context.system.variables
        ):
            continue
        fill_value, _kind = _resolve_engine_default(context.system, column)
        value_type = getattr(context.system.variables[column], "value_type", None)
        # A null as the column holds it (an empty column of its type, extended
        # by one row), filled as the pass fills it.
        dtype = (dtypes or {}).get(column, np.float64)
        null = pd.Series([], dtype=dtype).reindex([0])
        if _fill_reads_as_snap_null(column, null, fill_value, value_type):
            columns.append(column)
    return tuple(columns)


def _fill_reads_as_snap_null(column: str, null, fill_value, value_type) -> bool:
    """Whether the engine pass fills ``null`` with what the joint SNAP fill
    reads for a null: False for ``is_household_head``, zero for an income
    column."""

    try:
        filled = _filled_values(null, fill_value, value_type).iloc[0]
    except (TypeError, ValueError):
        # A null the pass can't fill this way isn't one it fills with that.
        return False
    is_bool = isinstance(filled, bool | np.bool_)
    if column == "is_household_head":
        return is_bool and not filled
    return (
        not is_bool
        and isinstance(filled, int | float | np.integer | np.floating)
        and filled == 0
    )


def _with_local_snap_take_up(
    frame, *, seed: int, targets: dict, engine: _TakeUpEngineRuns
):
    """Assign and gate the ACS SPM units' SNAP take-up (microcosm#1712 part B).

    Runs the national ``snap_state_take_up`` stage on the ACS rows
    (:func:`~microcosm.build.us_runtime.acs_local_snap_take_up.with_acs_local_snap_take_up`):
    reporters anchor, the others draw at the state's rate, ordered by the
    donor's fill factors, and are count-calibrated to what the donor
    rows leave of each state's FNS households on the pooled weights. Each
    SPM unit counts by its share of 2024's months with a positive
    ``snap_if_takes_up``, from two engine pre-passes: over the donor
    households, then over the ACS households. It runs after the other
    take-up stages, so the pre-pass reads the take-up they assigned, and
    before materialize's engine pass, so the SNAP targets materialize on the
    assignment. A failed gate stops the stage before the hours of
    materialization.

    It owns the final value of ``takes_up_snap_if_eligible`` on ACS rows:
    the engine-free stage's national-rate draw only fills the column for the
    pre-pass.

    The step hands its engine callable a person mask and no column to set;
    the callable builds its view from ``frame`` and runs the engine as
    ``engine`` says, in this process or in the shared worker pool
    (:class:`_TakeUpEngineRuns`). With a request to plan pools, the receipt's
    ``engine_prepass`` records both runs as ``engine_runs``.
    """

    started = time.time()
    # A joint donor's fill reads the ACS persons' income: a null there reads as
    # zero only where the staging register fills it with that default.
    reviewed_income_nulls = (
        _snap_fill_reviewed_income_nulls(
            engine.summary_path,
            dtypes=frame.table("person").dtypes.to_dict(),
            summary=engine.summary,
        )
        if isinstance(targets["fill_propensity"], SnapFillAssetPropensity)
        else ()
    )
    with engine.with_frame(frame) as runs:
        try:
            frame, receipt = with_acs_local_snap_take_up(
                frame,
                seed=seed,
                state_targets=targets["state_targets"],
                benefit_month_share=runs.values(SNAP_ELIGIBILITY_RUN),
                fill_propensity=targets["fill_propensity"],
                fill_propensity_source=targets["fill_propensity_source"],
                reviewed_income_nulls=reviewed_income_nulls,
            )
        except ValueError as exc:
            raise SystemExit(
                "ACS local SNAP take-up stage failed "
                f"({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): {exc}"
            ) from exc
    receipt["engine_prepass"].update(
        stage_wall_s=round(time.time() - started, 1),
        hh_chunk=engine.hh_chunk,
        peak_rss_gb=round(rss(), 2),
    )
    if engine.workers is not None:
        receipt["engine_prepass"]["engine_runs"] = runs.records
    # The check run stops the step here when the check blocks; the receipt
    # records the verdict under the gate's own name.
    gate = _local_check(
        "local.snap_take_up_materialize",
        EvidenceContext(frame=frame, artifacts={"snap_receipt": receipt}),
    )
    receipt["gate"] = {
        "name": ACS_LOCAL_SNAP_TAKE_UP_GATE_NAME,
        "passed": gate.passed,
        "failures": list(gate.failures),
    }
    national = receipt["national"]
    moved = receipt["engine_free_draw"]
    log(
        f"ACS take-up {ACS_LOCAL_SNAP_TAKE_UP_COLUMN}: "
        f"{national['assigned_households']:,.0f} average-month households for "
        f"a residual of {national['residual_target']:,.0f}; "
        f"{moved['acs_units_changed']:,} ACS SPM unit(s) moved from the "
        "engine-free draw, and the weighted share of ACS SPM units taking up "
        f"went from {moved['weighted_take_up_share_before']:.3f} to "
        f"{moved['weighted_take_up_share_after']:.3f}"
    )
    return frame, receipt


def _write_snap_take_up(frame, path: Path) -> str:
    """Record the ACS SPM units' SNAP take-up; return the file sha256."""

    assignment = acs_local_snap_take_up_assignment(frame)
    spm_unit_ids = assignment["spm_unit_id"].to_numpy()
    if spm_unit_ids.dtype == object:
        spm_unit_ids = spm_unit_ids.astype(str)
    with Path(path).open("wb") as handle:
        np.savez(
            handle,
            spm_unit_id=spm_unit_ids,
            **{
                ACS_LOCAL_SNAP_TAKE_UP_COLUMN: assignment[
                    ACS_LOCAL_SNAP_TAKE_UP_COLUMN
                ].to_numpy(dtype=bool)
            },
        )
    return _sha256(path)


def _recorded_snap_take_up(identity: dict, checkpoint_dir: Path):
    """The ACS SNAP take-up materialize assigned, or refuse.

    Returns the run-identity receipt and the recorded assignment file. A
    checkpoint without a passing receipt, or whose file is missing or
    changed, was materialized with the ACS rows' SNAP take-up at the
    engine-free stage's national-rate draw, or cannot prove what it
    calibrated against.
    """

    receipt = identity.get("acs_local_snap_take_up")
    recorded = receipt.get("assignment_file") if isinstance(receipt, dict) else None
    gate = receipt.get("gate") if isinstance(receipt, dict) else None
    if (
        not isinstance(receipt, dict)
        or receipt.get("issue") != ACS_LOCAL_SNAP_TAKE_UP_ISSUE
        or receipt.get("method") != ACS_LOCAL_SNAP_TAKE_UP_METHOD
        or type(receipt.get("seed")) is not int
        or not isinstance(receipt.get("assigned_sha256"), str)
        or not isinstance(gate, dict)
        or gate.get("passed") is not True
        or not isinstance(recorded, dict)
        or recorded.get("name") != ACS_SNAP_TAKE_UP_FILENAME
        or not isinstance(recorded.get("sha256"), str)
    ):
        raise SystemExit(
            "run_identity.json records no passing ACS local SNAP take-up "
            f"assignment ({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): the checkpoint was "
            "materialized with the ACS rows' SNAP take-up at the engine-free "
            "national-rate draw. Re-run --stage materialize."
        )
    path = Path(checkpoint_dir) / ACS_SNAP_TAKE_UP_FILENAME
    if not path.is_file() or _sha256(path) != recorded["sha256"]:
        raise SystemExit(
            f"The recorded ACS SNAP take-up assignment {path} is missing or "
            f"changed since materialize ({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}). Re-run "
            "--stage materialize."
        )
    return receipt, path


def _with_recorded_snap_take_up(frame, receipt: dict, path: Path):
    """Apply the recorded ACS SNAP take-up; refuse a mismatch.

    The frame holds the engine-free stage's draw on ACS rows until then,
    re-derived from its recorded seed; this replaces it with the assignment
    materialize calibrated against.
    """

    columns = ("spm_unit_id", ACS_LOCAL_SNAP_TAKE_UP_COLUMN)
    try:
        with np.load(path, allow_pickle=False) as recorded:
            table = pd.DataFrame({column: recorded[column] for column in columns})
        return with_recorded_acs_local_snap_take_up(
            frame, table, assigned_sha256=receipt["assigned_sha256"]
        )
    except (KeyError, OSError, ValueError) as exc:
        raise SystemExit(
            "The consumer export cannot reproduce the ACS SNAP take-up "
            f"materialize calibrated against ({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): "
            f"{exc} Re-run --stage materialize against this staging file."
        ) from exc


def _cd_holdout_fraction(args) -> float:
    """The CD holdout fraction this run draws (0 when there is no CD surface)."""

    fraction = getattr(args, "cd_holdout_fraction", None)
    if fraction is None:
        return (
            cd_surface.DEFAULT_STATE_CD_HOLDOUT_FRACTION
            if args.soi_mode == SOI_MODE_STATE_CD
            else 0.0
        )
    return float(fraction)


def _attach_pro_rata_populations(targets: list[dict], cd_populations: dict) -> None:
    """Give each district SOI target its district and state populations.

    The pro-rata baseline allocates the state parent by these; both come
    from the compiled district population rows, each district's ACS age bands
    nested in its state's Census age groups (microcosm#2036), so a state's
    district shares sum to one. The shared
    :func:`microcosm.build.target_holdouts.attach_population_shares` reads the
    district hold-out's declared fields (microcosm#1728).
    """

    from microcosm.build.target_holdouts import attach_population_shares
    from microcosm.build.us_runtime.local_target_construction import (
        DISTRICT_HOLDOUT,
        us_holdout_scoring,
    )

    attach_population_shares(
        targets, cd_populations, us_holdout_scoring(DISTRICT_HOLDOUT)
    )


def _require_pro_rata_populations(targets: list[dict]) -> None:
    """Refuse, before any solve, a district row the baseline cannot score."""

    from microcosm.build.target_holdouts import missing_population_shares
    from microcosm.build.us_runtime.local_target_construction import (
        DISTRICT_HOLDOUT,
        us_holdout_scoring,
    )

    unpopulated = missing_population_shares(
        targets, us_holdout_scoring(DISTRICT_HOLDOUT)
    )
    if unpopulated:
        raise SystemExit(
            f"{len(unpopulated)} district SOI target(s) have no positive "
            "compiled district or state population for the pro-rata "
            f"baseline (e.g. {unpopulated[:3]}); refusing before the solve."
        )


#: The pooled-stage planner's stage for the materialize stage's household
#: chunks (``LOCAL_AREA_STAGES``, tracker task 3.1 · 2): its records' name.
MATERIALIZE_CHUNKS_STAGE = "materialize_chunks"


class _LocalPoolPlanning:
    """The materialize stage's request to plan each of its pools when the
    pool starts (tracker tasks 3.1 · 2 and 3.1 · 5): its household chunks, and
    the take-up steps' engine runs.

    Made when the stage starts, before anything is hashed or loaded: it
    checks ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS`` in ``environment``, which
    its pools share, and reads ``model``, the stage cost model (the
    packaged one when ``None``), so a setting that is not one, or a model
    that cannot be read, stops the stage there. :meth:`plan` then plans one
    pool with the pooled-stage planner's local-area stage of that name
    (``LOCAL_AREA_STAGES``), as the release build plans its input runs
    (``plan_input_run_workers``): from this process's memory footprint at
    that moment, 1 GiB for the pool's results, the pool's units and its
    largest engine batch's households, ``environment``'s
    ``MICROCOSM_MEMORY_BUDGET`` and ``MICROCOSM_MAX_CORES``, and the model
    read at ``sample_fraction``, the run's sample fraction. One unit, no
    room for one worker, or a footprint that cannot be read runs the pool's
    units in this process, and the plan says why. ``total_memory_bytes``
    and ``usable_cores`` replace the machine's readings, for tests. (A plain
    class, for the reason :class:`_TakeUpRun` gives.)
    """

    def __init__(
        self,
        environment: Mapping[str, str] = os.environ,
        *,
        model: StageCostModel | None = None,
        sample_fraction: float = 1.0,
        total_memory_bytes: int | None = None,
        usable_cores: int | None = None,
    ) -> None:
        stage = LOCAL_AREA_STAGES[MATERIALIZE_CHUNKS_STAGE]
        try:
            requested_workers(stage, environment.get(stage.workers_setting, ""))
        except PoolPlanError as error:
            raise SystemExit(str(error)) from None
        if model is None:
            try:
                model = load_stage_cost_model()
            except StageCostModelError as error:
                raise SystemExit(str(error)) from None
        self.environment = environment
        self.model = model
        self.sample_fraction = float(sample_fraction)
        self.total_memory_bytes = total_memory_bytes
        self.usable_cores = usable_cores

    def plan(
        self, stage_name: str, *, units: int, maximum_batch_size: int | None
    ) -> PooledStagePlan:
        """Plan the pool of ``stage_name`` for ``units`` units whose largest
        engine batch holds ``maximum_batch_size`` households, now; printed."""
        from microcosm.build.us_runtime.input_run_pool import plan_input_run_workers
        from microcosm.build.worker_pool import process_memory_bytes

        try:
            plan = plan_input_run_workers(
                stage_name,
                self.environment,
                footprint_bytes=process_memory_bytes(os.getpid()),
                batches=units,
                maximum_batch_size=maximum_batch_size,
                total_memory_bytes=self.total_memory_bytes,
                usable_cores=self.usable_cores,
                model=self.model,
                sample_fraction=self.sample_fraction,
                stages=LOCAL_AREA_STAGES,
            )
        except PoolPlanError as error:
            raise SystemExit(str(error)) from None
        log(plan.describe())
        return plan


def _plan_materialize_chunks(
    planning: _LocalPoolPlanning, *, households: int, hh_chunk: int, batch: int
) -> PooledStagePlan | None:
    """The pool of ``households`` households' chunks of up to ``hh_chunk``,
    planned now: one unit per chunk, and the largest engine batch, which is
    ``batch`` households (``--batch``) or, for ``0`` (each chunk in one
    simulation) or a chunk smaller than that, the largest chunk's
    households. ``None`` for no households, which make no chunk."""
    if households < 1:
        return None
    largest_chunk = min(hh_chunk, households)
    return planning.plan(
        MATERIALIZE_CHUNKS_STAGE,
        units=-(-households // hh_chunk),
        maximum_batch_size=largest_chunk if batch <= 0 else min(batch, largest_chunk),
    )


def _local_pool_settings(plan: PooledStagePlan, *, units: int) -> WorkerPoolSettings:
    """A pooled plan's pool settings for ``units`` units: at most one worker
    per unit, and this process's policyengine-us lock-check record in each
    worker's environment, as the release build's pools hand them on
    (``_release_pool_settings``). Workers otherwise inherit this process's
    environment, its thread variables included."""
    import build_us_fiscal_refresh_release as release_tool

    settings = plan.pool_settings()
    if settings is None:
        raise ValueError(f"The {plan.stage.name} plan runs in this process.")
    return release_tool._release_pool_settings(settings, units=units)


def _local_planning_sample_fraction(args) -> float:
    """The sample fraction the stage cost model is read at for the
    materialize stage's pools: ``--sample-fraction`` below 1, else 1.0, as
    the run's resource plan records it (:func:`_local_resource_plan`)."""
    fraction = getattr(args, "sample_fraction", None)
    return 1.0 if fraction is None or fraction >= 1 else float(fraction)


def _local_materialize_workers(args) -> _LocalPoolPlanning:
    """The materialize stage's request to plan its pools when each starts
    (:class:`_LocalPoolPlanning`), at the run's sample fraction. A setting
    that is not one, or a stage cost model that cannot be read, stops the
    stage here."""
    return _LocalPoolPlanning(sample_fraction=_local_planning_sample_fraction(args))


def _main_feed_pin() -> str:
    from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed

    return load_us_chronicle_feed().facts_sha256


def _require_input_sha256(path: Path, expected: str, source: str) -> str:
    try:
        with path.open("rb") as stream:
            found = hashlib.file_digest(stream, "sha256").hexdigest()
        if found == expected:
            return found
    except OSError as error:
        found = str(error)
    raise SystemExit(
        f"{path}: expected sha256 {expected} from {source}, found {found}. "
        "Restore the matching file and re-run --stage materialize."
    )


def _require_main_feed(args) -> str:
    path = county_surface.feed_path(args.feed)
    source = "us/chronicle_feed.json facts_sha256"
    try:
        pinned = _main_feed_pin()
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise SystemExit(
            f"{path}: expected a readable {source}, found {error}. "
            "Restore the pin and re-run --stage materialize."
        ) from error
    if not pinned:
        raise SystemExit(
            f"{path}: expected a sha256 in {source}, found {pinned!r}. "
            "Restore the pin and re-run --stage materialize."
        )
    if args.feed_sha256 != pinned:
        raise SystemExit(
            f"{path}: expected --feed-sha256 {pinned} from {source}, "
            f"found {args.feed_sha256!r}. Re-run --stage materialize."
        )
    return _require_input_sha256(path, pinned, source)


def _require_staged_ladder(args, staging_summary: dict) -> str:
    """Check the targets ladder for every location rule, including legacy."""
    path = _staging_summary_path(args)
    ladder = staging_summary.get("geography_ladder")
    staged = ladder.get("sha256") if isinstance(ladder, dict) else None
    if not isinstance(staged, str) or not staged:
        raise SystemExit(
            f"{path}: expected geography_ladder.sha256 for {args.ladder}, "
            f"found {ladder!r}. Re-run staging, then --stage materialize."
        )
    return _require_input_sha256(Path(args.ladder), staged, str(path))


def _income_options(args):
    options = {}
    if getattr(args, "own_investment", False):
        options["own_investment"] = True
    if getattr(args, "bounded_rent", False):
        options["bounded_rent"] = {"target_loss_cap": args.target_loss_cap}
    return options


def _require_income_options(args, identity):
    recorded = {
        key: identity[key]
        for key in ("own_investment", "bounded_rent")
        if key in identity
    }
    if recorded != _income_options(args):
        raise SystemExit("Investment or rental options differ from the checkpoint.")


def _rental_engine_inputs(args, frame, summary, staging):
    """Keep original filing decisions and engine rent in staging ID order."""
    import build_us_fiscal_refresh_release as fiscal
    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

    system = CountryTaxBenefitSystem()
    engine = PolicyEngineUSEngine()
    require_soi_filer_inputs(system, frame.table("tax_unit"))
    arrays = {}
    for entity, variable, dtype in (
        ("tax_unit", SOI_FILER_VARIABLE, bool),
        ("person", "rental_income", float),
    ):
        index = pd.Index(frame.table(entity)[f"{entity}_id"])
        arrays[entity] = (
            variable,
            index,
            np.empty(len(index), dtype),
            np.zeros(len(index), bool),
        )
    batches = tuple(household_position_batches(frame.n("household"), args.batch))
    for number, rows in enumerate(batches, 1):
        part = select_households_by_position(frame, rows)
        part = _with_stored_columns(staging, part, staging_h5=args.staging_h5)
        projected, _ = project_input_only(part, period=PERIOD)
        filled, _, _ = fill_reviewed_nulls(
            projected,
            _staging_summary_path(args),
            manifest_path=None,
            period=PERIOD,
            engine=engine,
            system=system,
            summary=summary,
            quiet=True,
        )
        simulation = Microsimulation(
            dataset=fiscal._dataset_from_frame(
                filled, assert_no_formula_owned_columns=False, period_only=True
            )
        )
        with checked_batch_engine(
            simulation,
            refuse_population_aggregates=True,
            batch=number,
            batches=len(batches),
            work="state rental baseline",
            remedy=INPUT_PASS_POPULATION_AGGREGATE_REMEDY,
        ):
            for entity, (variable, index, values, seen) in arrays.items():
                ids = np.asarray(simulation.calculate(f"{entity}_id", PERIOD))
                positions = index.get_indexer(ids)
                if (positions < 0).any() or seen[positions].any():
                    raise ValueError(f"Invalid rental baseline {entity} IDs.")
                values[positions] = simulation.calculate(variable, PERIOD)
                seen[positions] = True
        del simulation, filled, projected, part
        collect_batch_garbage()
    if not all(seen.all() for _, _, _, seen in arrays.values()):
        raise ValueError("Incomplete rental baseline.")
    return arrays["tax_unit"][2], arrays["person"][2]


def _write_rental_stage(args, frame, specs, summary, digest):
    from build_us_acs_multispine_base import _legacy

    from microcosm.build.us_runtime.acs_rental_surface import (
        rental_inputs,
        with_adjusted_rent,
    )

    with _open_staging_households(args.staging_h5, expected_sha256=digest) as staging:
        inputs = rental_inputs(
            frame,
            specs,
            args.target_loss_cap,
            *_rental_engine_inputs(args, frame, summary, staging),
        )
    full = _load_staging_frame(args.staging_h5, expected_sha256=digest)
    adjusted, receipt = with_adjusted_rent(full, frame, inputs)
    path = args.checkpoint_dir / "rental.h5"
    if path.resolve() == args.staging_h5.resolve():
        raise SystemExit("Rental output would overwrite its staging input.")
    _legacy._write_dataset(
        adjusted,
        path,
        period=PERIOD,
        root_attributes=calibrated_location_root_attributes(summary),
    )
    record = {
        **summary,
        "output": {
            **summary["output"],
            "path": str(path.resolve()),
            "summary_path": str(path.with_suffix(".summary.json").resolve()),
            "sha256": _sha256(path),
        },
        "rental_source_sha256": digest,
        "rental_states": receipt,
    }
    path.with_suffix(".summary.json").write_text(json.dumps(record, allow_nan=False))
    return inputs[3]


def _use_rental_stage(args):
    path = args.checkpoint_dir / "rental_baseline" / "rental.h5"
    summary = path.with_suffix(".summary.json")
    if _load_json(summary).get("rental_source_sha256") != _sha256(args.staging_h5):
        raise SystemExit("Rental baseline does not match the original staging H5.")
    args.staging_h5 = path
    args.staging_summary = summary


def _with_rental_baseline(materialize):
    """Run the original take-up sequence in its own check run before adjusting."""

    @functools.wraps(materialize)
    def run(args, **kwargs):
        if getattr(args, "bounded_rent", False):
            baseline = argparse.Namespace(**vars(args))
            baseline.checkpoint_dir = args.checkpoint_dir / "rental_baseline"
            baseline.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            baseline.rental_baseline = True
            args.rental_targets = materialize(baseline, **kwargs)
            _use_rental_stage(args)
        return materialize(args, **kwargs)

    return run


@_local_gate_stage("materialize")
def do_materialize(
    args,
    *,
    worker_setup: Callable[[ModuleType], None] | None = None,
    report_pool: Callable[[str, dict[str, object]], None] | None = None,
) -> None:
    """Run the ``materialize`` stage for ``args``.

    ``worker_setup``, a module-level function, goes to the take-up steps'
    engine runs and to the engine pass's chunks: each pool worker calls it
    with the national release tool before its first batch or chunk. A build
    passes none; tests install stand-in engines with it.

    ``report_pool``, when given, receives each of the stage's pools' plan
    and, once the pool has closed, its report (``main`` sends them to
    telemetry, tracker task 3.1 · 2).
    """

    from scipy import sparse

    from microcosm.build.us_runtime import target_nesting

    if getattr(args, "bounded_rent", False) and not (
        getattr(args, "rental_baseline", False) or hasattr(args, "rental_targets")
    ):
        raise SystemExit("--bounded-rent needs its baseline run first.")

    # microcosm#1760: the shared cross-grain operator makes the district and
    # county share rows. Record its own receipt of each pass from here on.
    nesting_receipts = target_nesting.start_nesting_receipts()
    families = [item.strip() for item in args.families.split(",") if item.strip()]
    geographies = [item.strip() for item in args.geographies.split(",") if item.strip()]
    holdout_fraction = _cd_holdout_fraction(args)
    if holdout_fraction and args.soi_mode != SOI_MODE_STATE_CD:
        raise SystemExit(
            f"--cd-holdout-fraction {holdout_fraction} needs --soi-mode "
            f"{SOI_MODE_STATE_CD}; no other surface scores held-out district "
            "SOI targets."
        )
    started = time.time()
    materialize_workers = _local_materialize_workers(args)
    _require_main_feed(args)
    summary_path = _staging_summary_path(args)
    try:
        staging_summary = json.loads(summary_path.read_text())
        if not isinstance(staging_summary, dict):
            raise ValueError(type(staging_summary).__name__)
    except (OSError, ValueError) as error:
        raise SystemExit(
            f"{summary_path}: expected a staging summary object with "
            f"geography_ladder.sha256, found {error}. Re-run staging, "
            "then --stage materialize."
        ) from error
    _require_staged_ladder(args, staging_summary)
    own = getattr(args, "own_investment", False)
    if own != ("own_investment" in staging_summary) or (
        own and staging_summary.get("own_investment_gate") is not True
    ):
        raise SystemExit("--own-investment must match the gated staging file.")
    if ("rental_states" in staging_summary) != hasattr(args, "rental_targets"):
        raise SystemExit("Use the original staging input for the rental step.")
    # microcosm#922, #1760: a county run reads the pinned county facts once,
    # before the compile, which makes the county rows from them.
    county_facts = (
        county_surface.load_run_county_facts(args)
        if args.soi_mode == SOI_MODE_STATE_COUNTY
        else None
    )
    # microcosm#1760, decision 4: the compile makes the population rows, each
    # state's Census total with its districts' ACS age band totals
    # (microcosm#2036) and the ladder's county shares.
    population_ladder = population_ladder_input(
        args.ladder,
        geographies,
        county_column=getattr(args, "county_column", "county_fips"),
    )
    try:
        surface = state_admin_surface(
            args.feed,
            families,
            soi_mode=args.soi_mode,
            county_facts=county_facts,
            population_ladder=population_ladder,
            geographies=geographies,
        )
    except ValueError as error:
        if county_facts is None:
            raise
        county_surface.refuse_run(args, str(error), error)
    registry = surface.registry
    log(
        f"admin specs: {len(registry)} ({families}, soi_mode={args.soi_mode}); "
        f"RI substitution records={len(surface.ri_substitutions)}"
    )
    populations = surface.populations
    state_population = state_population_receipt(surface)
    log(f"state populations: {state_population.get('source')}")
    county_surface.prepare_run(args, geographies, populations, surface=surface)
    require_one_label_per_geography(registry, surface.population_specs)
    # microcosm#1020/#1021/#1022/#1023: refuse a pre-change staging run
    # (including one without the native SNAP receipt anchor or the ACS
    # SPM-unit split) before hashing or loading.
    _require_local_immigration(staging_summary)
    _require_local_work_disability(staging_summary)
    _require_local_income_transfer(staging_summary)
    _require_local_dependent_income(staging_summary)
    _require_local_farm_rent_holders(staging_summary)
    _require_local_ssi_disability(staging_summary)
    _require_local_receipt_anchors(staging_summary)
    _require_local_spm_units(staging_summary)
    _require_local_pensions(staging_summary)
    # Read once: the staging check, every worker and the run identity use it.
    engine_version = _installed_engine_version()
    core_version = checked_core(_REPO_ROOT / "uv.lock", stage="materialize")
    _require_staging_engine(staging_summary, installed=engine_version)
    # microcosm#1661: the donor's REVIEWED_DONOR_LINEAGES entry is required
    # from calibrate on, not here. Materialize writes nothing the entry
    # decides, so it can run while the new donor's evidence is reviewed;
    # calibrate fixes the commit package accepts, so the entry must be in
    # the checkout before calibrate starts, and finalize checks it again.
    # microcosm#1022/#1720: the SSI, Medicaid and ACA take-up counts, from the
    # registry compiled for the admin surface, before the staging frame is
    # loaded. One compile serves the surface and both stages (microcosm#1760).
    compiled = (surface.compiled_registry, surface.ri_substitutions)
    ssi_medicaid_targets = acs_local_ssi_medicaid_take_up_targets(
        args.feed, compiled=compiled
    )
    aca_targets = acs_local_aca_take_up_targets(args.feed, compiled=compiled)
    # microcosm#1712 part B: and the FNS state households the ACS SNAP
    # take-up stage scales, with the donor's fill factors.
    snap_targets = acs_local_snap_take_up_targets(
        args.feed,
        compiled=compiled,
        donor_snap_take_up=getattr(args, "donor_snap_take_up", None),
        staged_donor=(summary_path, staging_summary.get("base")),
    )
    del compiled
    log("hashing staging inputs for the run identity …")
    staging_sha = _sha256(args.staging_h5)
    _require_summary_of_staging(staging_summary, staging_sha)
    ladder_sha = _require_staged_ladder(args, staging_summary)
    frame, take_up, sampling = _staging_rung(
        args, staging_summary, staging_sha256=staging_sha
    )
    # The frame holds the pension columns when the file stores them
    # (_materialize_columns). Check the actual person schema before the
    # first engine pass.
    _require_local_pensions(staging_summary, frame.table("person").columns)
    gc.collect()
    log(
        f"loaded staging frame households={frame.n('household')} "
        f"(rung {sampling['rung']}; {time.time() - started:.1f}s)"
    )
    # microcosm#1022: assign the ACS rows' SSI and Medicaid take-up after a
    # household-batched engine pre-pass over the ACS households, before the
    # engine pass materializes the Medicaid enrollment targets, and record the
    # assignment for the consumer export.
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Tracker task 3.1 · 4a: the take-up runs and the engine pass write their
    # batch files in new directories in the checkpoint directory and remove
    # them when they return or raise. A killed run leaves them; they are
    # removed here, before the first step writes any, with those that runs
    # before tracker tasks 3.1 · 4a and 3.1 · 5 left under their own names.
    # Only directories are removed.
    for prefix in MATERIALIZE_BATCH_DIRECTORY_PREFIXES:
        for leftover in remove_leftover_batch_directories(
            args.checkpoint_dir, prefix=prefix
        ):
            log(
                f"materialize: removed the batch directory {leftover} an "
                "earlier run left"
            )
    # Tracker tasks 2.5 · 2, 3.1 · 5 and 3.1 · 7: one context for the three
    # take-up steps' engine runs, which plan their pool workers from the same
    # setting as the chunks, with this process's footprint and --hh-chunk.
    # Their first run reads the staging H5 hashed above once more and writes
    # its households in batch files in the checkpoint directory, which the
    # context removes when the steps are done. The steps and the passes below
    # use the staging summary checked above: read again from its path, a
    # summary replaced meanwhile would change which nulls are filled.
    with _TakeUpEngineRuns(
        staging_h5=args.staging_h5,
        staging_sha256=staging_sha,
        summary_path=summary_path,
        summary=staging_summary,
        hh_chunk=args.hh_chunk,
        workers=materialize_workers,
        batch_parent=args.checkpoint_dir,
        worker_setup=worker_setup,
        engine_version=(engine_version, core_version),
        report_pool=report_pool,
    ) as take_up_engine:
        frame, ssi_medicaid = _with_local_ssi_medicaid_take_up(
            frame, seed=args.seed, targets=ssi_medicaid_targets, engine=take_up_engine
        )
        del ssi_medicaid_targets
        ssi_medicaid["assignment_file"] = {
            "name": ACS_SSI_MEDICAID_TAKE_UP_FILENAME,
            "sha256": _write_ssi_medicaid_take_up(
                frame, args.checkpoint_dir / ACS_SSI_MEDICAID_TAKE_UP_FILENAME
            ),
        }
        gc.collect()
        # microcosm#1720: assign the ACS tax units' ACA take-up and plan ratio.
        # Medicaid eligibility bars the credit and reads SSI receipt, so this
        # follows the SSI assignment. Recorded for calibrate and the export.
        frame, aca = _with_local_aca_take_up(
            frame, seed=args.seed, targets=aca_targets, engine=take_up_engine
        )
        del aca_targets
        aca["assignment_file"] = {
            "name": ACS_ACA_TAKE_UP_FILENAME,
            "sha256": _write_aca_take_up(
                frame, args.checkpoint_dir / ACS_ACA_TAKE_UP_FILENAME
            ),
        }
        gc.collect()
        # microcosm#1712 part B: assign the ACS SPM units' SNAP take-up with the
        # national state stage, after its own engine pre-passes. It comes last
        # of the take-up stages, so the pre-passes read the SSI, Medicaid and
        # ACA take-up assigned above (SNAP's income counts SSI), and it owns the
        # final value on ACS rows. Recorded for calibrate and the export.
        frame, snap = _with_local_snap_take_up(
            frame, seed=args.seed, targets=snap_targets, engine=take_up_engine
        )
        del snap_targets
        snap["assignment_file"] = {
            "name": ACS_SNAP_TAKE_UP_FILENAME,
            "sha256": _write_snap_take_up(
                frame, args.checkpoint_dir / ACS_SNAP_TAKE_UP_FILENAME
            ),
        }
        gc.collect()

    if getattr(args, "rental_baseline", False):
        return _write_rental_stage(
            args, frame, registry.specs, staging_summary, staging_sha
        )
    started = time.time()
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (args.checkpoint_dir / "measures_f32.mmap").unlink(missing_ok=True)
    for name in CALIBRATION_OUTPUT_FILENAMES:
        (args.checkpoint_dir / name).unlink(missing_ok=True)
    if getattr(args, "gate_report", None) is not None:
        Path(args.gate_report).unlink(missing_ok=True)
    # Tracker task 3.1 · 8: the frame keeps only the columns materialize
    # loads. The county income pass and the engine pass's chunks read every
    # other column of a chunk of households at a time from the staging H5
    # hashed above, open once more here. An exit stack rather than a `with`
    # block, so that the reader can be checked, closed and dropped once the
    # chunk files are written, before the chunks' pool is planned; a failure
    # before that closes it on the way out.
    with ExitStack() as staging_reading:
        staging = staging_reading.enter_context(
            _open_staging_households(args.staging_h5, expected_sha256=staging_sha)
        )
        # microcosm#922: a county with ladder population but no household
        # gets a fixed number of same-PUMA households before any measure is
        # built; the frame returned carries their rewritten county columns.
        # On a county SOI surface, a county whose households all store an AGI
        # of 0 gets households with an AGI too (microcosm#1661), so the AGI
        # comes first.
        household_agi = (
            _household_agi(
                frame,
                staging,
                summary_path,
                staging_h5=args.staging_h5,
                period=PERIOD,
                hh_chunk=args.hh_chunk,
                batch=args.batch,
                summary=staging_summary,
            )
            if _needs_county_soi_support(args, geographies)
            else None
        )
        frame = county_surface.check_support(
            frame, populations, args, household_agi=household_agi
        )
        del household_agi
        # The engine materializes the admin rows. The county rows' matrix rows
        # are their parents' rows split by county, or the households' own rows
        # (county_surface.attach_surface).
        engine_specs, _county_specs = county_surface.engine_and_county_specs(
            registry.specs
        )
        with prepare_materialize_chunks(
            frame,
            engine_specs,
            staging=staging,
            staging_h5=args.staging_h5,
            hh_chunk=args.hh_chunk,
            batch=args.batch,
            period=PERIOD,
            dropped_manifest_path=args.checkpoint_dir / "held_back_columns.json",
            summary_path=summary_path,
            summary=staging_summary,
            fills_manifest_path=args.checkpoint_dir / "reviewed_null_fills.json",
            workers=materialize_workers,
            batch_parent=args.checkpoint_dir,
            report_pool=report_pool,
            worker_setup=worker_setup,
            engine_version=(engine_version, core_version),
        ) as chunks:
            frame = chunks.frame_after_chunks(frame)
            # The chunk files are written. Refuse a staging H5 that changed
            # while it was read (LegacyCalibratedUSH5Households.require_unchanged),
            # close it and drop every reference to it, so that the pool's plan
            # reads this process's footprint without the reader's decoded
            # text columns; a refusal leaves through the chunks' context,
            # which removes their files.
            staging_reading.close()
            del staging
            gc.collect()
            materialized = chunks.materialize()
    admin_matrix = materialized.matrix
    compiled_specs = materialized.compiled_specs
    if getattr(args, "bounded_rent", False):
        from microcosm.build.us_runtime.acs_rental_surface import check_final_reach

        check_final_reach(
            compiled_specs,
            admin_matrix,
            frame.weights_for("household").values,
            args.rental_targets,
        )
    chunk_stats = materialized.chunk_stats
    log(
        f"materialized admin: {len(compiled_specs)} measures over "
        f"{len(chunk_stats)} chunks, nnz {admin_matrix.nnz:,} "
        f"({time.time() - started:.1f}s)"
    )
    if len(compiled_specs) != len(engine_specs):
        raise SystemExit(
            f"Compiled admin surface has {len(compiled_specs)} measures but "
            f"{len(engine_specs)} specs were declared; admin targets must never "
            "disappear silently between compile and materialization."
        )
    compiled_specs, admin_matrix = county_surface.attach_surface(
        surface, materialized, frame, populations, args
    )
    admin_roles = [county_surface.target_record(spec) for spec in compiled_specs]
    county_surface.attach_county_populations(admin_roles, populations, args)

    scored_only = None
    if args.soi_mode == SOI_MODE_STATE_CD:
        _attach_pro_rata_populations(admin_roles, populations["cd"])
        _require_pro_rata_populations(admin_roles)
        # microcosm#1731: before the draw, which then never sees these rows.
        scored_only = cd_surface.assign_scored_only_roles(admin_roles)
    pop_roles, pop_matrix, pop_dropped = population_targets(
        frame,
        populations,
        geographies,
        county_column=getattr(args, "county_column", "county_fips"),
    )
    if pop_dropped:
        message = (
            f"{len(pop_dropped)} ladder population cell(s) have no "
            f"supporting household (e.g. {pop_dropped[:5]}). The calibrated "
            "surface would silently shrink."
        )
        if not args.allow_partial_geography:
            raise SystemExit(
                message + " Refusing for a release build; pass "
                "--allow-partial-geography only for capped smokes."
            )
        log("WARNING " + message + " Continuing (--allow-partial-geography).")
    pop_specs = selected_population_specs(
        surface.population_specs, pop_roles, pop_dropped
    )
    log(f"population measures: {len(pop_specs)} ({geographies})")
    roles = admin_roles + pop_roles
    holdout = cd_surface.assign_target_roles(roles, fraction=holdout_fraction)
    county_holdout = county_surface.assign_roles(roles, args)
    log(
        f"CD holdout: {holdout['held_units']}/{holdout['eligible_units']} units, "
        f"{holdout['held_targets']} district targets held out of calibration"
    )
    if scored_only is not None:
        log(
            f"CD scored-only: {scored_only['scored_only_targets']} district "
            f"targets in {scored_only['scored_only_units']} units never train"
        )
    matrix = sparse.vstack([admin_matrix, pop_matrix], format="csr")
    del admin_matrix, pop_matrix
    struct = extract_struct_tables(
        frame,
        county_column=getattr(args, "county_column", "county_fips"),
        county_run=any(role.get("geography_level") == "county" for role in roles),
    )
    n_households = frame.n("household")
    del frame
    gc.collect()

    _checkpoint_h5, _registry, digests = write_lean_checkpoint(
        struct,
        matrix,
        (*compiled_specs, *pop_specs),
        roles,
        args.checkpoint_dir,
    )
    matrix_shape = [int(value) for value in matrix.shape]
    matrix_nnz = int(matrix.nnz)
    del matrix, struct
    gc.collect()
    holdout_identity = {
        key: holdout[key]
        for key in ("unit", "salt", "fraction", "held_units", "held_targets")
    }
    # The workers checked the engine they ran on. This process loads one too,
    # for the reviewed-null rules and the county AGI pass, and an engine
    # replaced after the last chunk shows only here.
    _require_started_engine((engine_version, core_version), refusal=SystemExit)
    (args.checkpoint_dir / "run_identity.json").write_text(
        json.dumps(
            {
                **_income_options(args),
                "staging_h5": str(Path(args.staging_h5).resolve()),
                "feed": str(Path(args.feed).resolve()),
                "feed_sha256": _require_main_feed(args),
                "staging_sha256": staging_sha,
                "engine_versions": {
                    "policyengine_us": engine_version,
                    "policyengine_core": core_version,
                },
                "ladder_sha256": ladder_sha,
                "households": n_households,
                "n_targets": len(roles),
                "target_registry_sha256": digests["target_registry_sha256"],
                "target_roles_sha256": digests["target_roles_sha256"],
                "lean_h5_sha256": digests["lean_h5_sha256"],
                "target_matrix": {
                    "file": TARGET_MATRIX_FILENAME,
                    "sha256": digests["target_matrix_sha256"],
                    "format": "csr_float32",
                    "shape": matrix_shape,
                    "nnz": matrix_nnz,
                },
                "declared_admin_specs": len(registry),
                "compiled_admin_specs": len(compiled_specs),
                "population_cells_dropped": pop_dropped,
                "state_population": state_population,
                "soi_mode": args.soi_mode,
                "cd_holdout": holdout_identity,
                "cd_scored_only": scored_only,
                **county_surface.run_metadata(args, county_holdout),
                "sampling": sampling,
                "acs_local_take_up": take_up,
                "acs_local_ssi_medicaid_take_up": ssi_medicaid,
                "acs_local_aca_take_up": aca,
                "acs_local_snap_take_up": snap,
            },
            indent=2,
        )
    )
    (args.checkpoint_dir / "materialize_rss.json").write_text(
        json.dumps(
            {
                "soi_mode": args.soi_mode,
                "families": families,
                "n_admin": len(compiled_specs),
                "n_population": len(pop_specs),
                "population_cells_dropped": pop_dropped,
                "hh_chunk": args.hh_chunk,
                "chunk_stats": chunk_stats,
                "materialize_workers": materialized.workers,
                "target_matrix": {"shape": matrix_shape, "nnz": matrix_nnz},
                "district_split_check": materialized.district_split_check,
                "soi_surface": surface.soi_receipt,
                "target_levels_left_out": surface.levels_left_out,
                "state_population": state_population,
                "cd_holdout": holdout,
                "cd_scored_only": scored_only,
                **county_surface.run_metadata(args, county_holdout),
                "sampling": sampling,
                "materialize_peak_rss_gb": round(rss(), 3),
            },
            indent=2,
        )
    )
    # A receipt only: no stage reads it and the run identity does not hold it.
    target_nesting.write_nesting_receipts(args.checkpoint_dir, nesting_receipts)
    target_nesting.stop_nesting_receipts()
    log(f"materialize stage complete, peak RSS {rss():.2f}GB")


def _verify_run_identity(args, *, require: bool = True) -> dict:
    """Load and re-verify the materialize-time run identity."""

    identity = _stage_record(args.checkpoint_dir / "run_identity.json", "materialize")
    if not identity:
        if require:
            raise SystemExit(
                f"No run_identity.json under {args.checkpoint_dir}; run "
                "--stage materialize first."
            )
        return {}
    # microcosm#1661: before hashing the staging file or any later work.
    if getattr(args, "bounded_rent", False):
        _apply_county_solver_profile(args, identity=identity)
    _require_income_options(args, identity)
    county_surface.refuse_dropped_soi_rows(identity)
    # microcosm#1731: older code gave no scored-only roles, so its district
    # rows of those measures would train.
    if (
        identity.get("soi_mode") == SOI_MODE_STATE_CD
        and "cd_scored_only" not in identity
    ):
        raise SystemExit(
            "The run identity is a state_cd materialization without "
            "cd_scored_only: it was materialized before the scored-only "
            "district measures (microcosm#1731), so its district rows of those "
            "measures would train. Re-run --stage materialize."
        )
    _require_materialize_engine(identity)
    staging_sha = _sha256(args.staging_h5)
    if staging_sha != identity.get("staging_sha256"):
        raise SystemExit(
            "Staging H5 does not match the materialized checkpoint: "
            f"{args.staging_h5} is {staging_sha} but the run identity pins "
            f"{identity.get('staging_sha256')}. Re-run --stage materialize "
            "against this staging file."
        )
    return identity


#: The QA stage's two SNAP reports (microcosm#1712): #1714's held-out
#: caseload composition at the release's weights, and the calibration's state
#: SNAP rows, target against fitted. Informational, never graded.
QA_SNAP_COMPOSITION_FILENAME = "us_snap_caseload_composition_holdout.json"
QA_SNAP_STATE_FIT_FILENAME = "us_snap_state_fit.json"
QA_SNAP_REPORT_FILENAMES = (QA_SNAP_COMPOSITION_FILENAME, QA_SNAP_STATE_FIT_FILENAME)

#: Outputs of the calibrate stage that describe one materialization; a new
#: materialize removes them so none can outlive the surface it described.
CALIBRATION_OUTPUT_FILENAMES = (
    "weights_latest.npz",
    "calibration_summary.json",
    "calibration_diagnostics.json",
    "county_reliability.json",
    "county_reliability.csv",
    "consumer_export.json",
    "consumer_reviewed_null_fills.json",
    "spine_qa.json",
    *QA_SNAP_REPORT_FILENAMES,
)


#: The fixed solver settings, shared by the solve and the stamp describing it.
SOLVER_METHOD = "adam"
SOLVER_LEARNING_RATE = 0.02
SOLVER_MASS = "conserve"

# Starting values from microcosm#1377's county pilot. By default they apply to
# the joint run, not county rows individually. Ordinary ACS-local builds
# retain their historical settings.
COUNTY_TARGET_LOSS_CAP = 10.0
COUNTY_MAX_WEIGHT_RATIO = 5.0
#: Which rows the county profile's loss cap applies to (microcosm#1729).
#: ``run`` (default) is every row of a county run, as every county build has
#: solved. ``county_rows`` is the county rows only: the state and district
#: rows keep ``--target-loss-cap``, so county rows joining the solve do not
#: change their cap. The weight ratio is a bound on records, not on targets,
#: so it stays one number for the run under both.
COUNTY_CAP_SCOPE_RUN = "run"
COUNTY_CAP_SCOPE_COUNTY_ROWS = "county_rows"
COUNTY_CAP_SCOPES = (COUNTY_CAP_SCOPE_RUN, COUNTY_CAP_SCOPE_COUNTY_ROWS)
#: The geography level of a county row, as ``target_geography_level`` reads it.
COUNTY_LEVEL = "county"


def _apply_county_solver_profile(args, *, identity=None) -> None:
    """Resolve the opt-in profile against the checkpoint for later stages."""
    for key in ("target_loss_cap", "max_weight_ratio"):
        requested = f"_requested_{key}"
        if not hasattr(args, requested):
            setattr(args, requested, getattr(args, key))
        setattr(args, key, getattr(args, requested))
    # A checkpoint decides alone: an identity from before the county rung
    # records no geographies and loaded no county rows, whatever the CLI says.
    if identity:
        geographies = identity.get("geographies", "")
        soi_mode = identity.get("soi_mode", DEFAULT_SOI_MODE)
    else:
        geographies = getattr(args, "geographies", "")
        soi_mode = getattr(args, "soi_mode", DEFAULT_SOI_MODE)
    county_requested = "county" in {item.strip() for item in geographies.split(",")}
    county_requested |= soi_mode == SOI_MODE_STATE_COUNTY
    args.county_solver_profile = None
    # Set only under the county_rows scope: the cap of the county rows, while
    # args.target_loss_cap stays the cap of every other row.
    args.county_rows_target_loss_cap = None
    if county_requested:
        county_cap = getattr(args, "county_target_loss_cap", COUNTY_TARGET_LOSS_CAP)
        scope = getattr(args, "county_target_loss_cap_scope", COUNTY_CAP_SCOPE_RUN)
        if scope == COUNTY_CAP_SCOPE_COUNTY_ROWS:
            args.county_rows_target_loss_cap = county_cap
        else:
            args.target_loss_cap = county_cap
        args.max_weight_ratio = getattr(
            args, "county_max_weight_ratio", COUNTY_MAX_WEIGHT_RATIO
        )
        args.county_solver_profile = {
            "scope": scope,
            "target_loss_cap": county_cap,
            "max_weight_ratio": args.max_weight_ratio,
        }


def _solver_settings(args, target_loss: dict, l2_anchor: dict | None = None) -> dict:
    """The calibrate-stage settings a resume or reuse must share.

    ``target_loss`` is the stamp :func:`release_target_loss_weights` returns,
    so weights calibrated under another loss weighting, or under none (a run
    from before the weights), are never warm-started from. ``l2_anchor`` holds
    the stamps of the options a build asked for by name
    (:func:`release_l2_anchor`, :func:`release_weight_bound`): ``None`` for
    the defaults, which add no key, so a stamp from before the options
    compares equal to a request for the defaults.
    """

    return {
        "method": SOLVER_METHOD,
        "learning_rate": SOLVER_LEARNING_RATE,
        "mass": SOLVER_MASS,
        "max_weight_ratio": args.max_weight_ratio,
        "target_loss_cap": args.target_loss_cap,
        "l2_lambda": args.l2_lambda,
        "l2_basis": args.l2_basis,
        "mass_parametrization": args.mass_parametrization,
        "seed": args.seed,
        "epoch_batch": args.epoch_batch,
        "target_loss": target_loss,
        **(
            {"county_solver_profile": args.county_solver_profile}
            if getattr(args, "county_solver_profile", None) is not None
            else {}
        ),
        **(l2_anchor or {}),
    }


def release_target_loss_weights(args, train_specs) -> tuple[np.ndarray, dict]:
    """The loss weights of the training targets, and the stamp describing them.

    The national release's formula under the ACS local row mapping
    (:data:`loss_weighting.US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING`), over the
    training specs only, row-aligned with the calibration TargetSet. The
    stamp names the formula, the mapping and the multipliers and digests the
    (name, weight) vector.
    """

    multipliers = dict(args.target_family_loss_multipliers)
    default_rule = loss_weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE
    rule = getattr(args, "target_weight_rule", default_rule)
    try:
        weights = county_surface.target_loss_weights(
            train_specs, multipliers, rule=rule
        )
    except ValueError as error:
        raise SystemExit(f"Target loss weights: {error}") from error
    stamp = {
        "weighting": loss_weighting.US_FISCAL_TARGET_LOSS_WEIGHTING,
        "row_mapping": county_surface.loss_row_mapping(train_specs).mapping_id,
        "family_multipliers": {
            family: float(multiplier)
            for family, multiplier in sorted(multipliers.items())
        },
        "n_targets": len(train_specs),
        "weights_sha256": loss_weighting.target_loss_weights_sha256(
            [loss_weighting.target_row_name(spec) for spec in train_specs], weights
        ),
    }
    if rule != default_rule:
        # Only a run that asks for another declared rule records it, so the
        # default stamp, and every resume that compares it, is unchanged.
        stamp["weighting"] = rule
        stamp["rule"] = loss_weighting.acs_local_target_weight_rule(rule).to_json()
    return weights, stamp


def release_l2_anchor(args, household_ids) -> tuple[dict, dict | None]:
    """The L2 anchor keywords for ``calibrate``, and the stamp describing them.

    The default (``--l2-anchor initial``, no anchor weights) gives no keyword
    and no stamp, so the solve and its settings are those of every release.
    ``--l2-anchor uniform`` passes the preset. ``--l2-anchor-weights FILE``
    passes the vector in FILE (``.npy``, or ``.npz`` with ``weights``), one
    positive weight for each checkpoint household in checkpoint order, under
    the label ``--l2-anchor`` names; an ``.npz`` that also has
    ``household_id`` must list the checkpoint's households. The stamp digests
    the vector, so a resume refuses weights calibrated toward another anchor.

    The anchor changes only what the ``--l2-lambda`` penalty pulls toward. It
    does not change the starting weights, the weight bound or the mass.
    """

    anchor = getattr(args, "l2_anchor", L2_ANCHOR_INITIAL)
    path = getattr(args, "l2_anchor_weights", None)
    if path is None:
        if anchor == L2_ANCHOR_INITIAL:
            return {}, None
        return {"l2_anchor": anchor}, {"l2_anchor": anchor}
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        vector = loaded
    else:
        if "weights" not in loaded:
            raise SystemExit(f"--l2-anchor-weights {path} has no 'weights' array.")
        vector = loaded["weights"]
        if "household_id" in loaded and not np.array_equal(
            np.asarray(loaded["household_id"]), np.asarray(household_ids)
        ):
            raise SystemExit(
                f"--l2-anchor-weights {path} lists other households, or another "
                "order, than the checkpoint."
            )
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (len(household_ids),):
        raise SystemExit(
            f"--l2-anchor-weights {path} has shape {vector.shape}; the checkpoint "
            f"has {len(household_ids)} households."
        )
    if not np.isfinite(vector).all() or (vector <= 0).any():
        raise SystemExit(
            f"--l2-anchor-weights {path} must be finite and strictly positive."
        )
    return (
        {"l2_anchor": anchor, "l2_anchor_weights": vector},
        {"l2_anchor": anchor, "l2_anchor_weights_sha256": _weights_digest(vector)},
    )


def release_weight_bound(args, households, design_weights) -> tuple[dict, dict | None]:
    """The weight-bound keywords for ``calibrate``, and the stamp describing them.

    The default (``--weight-bound-reference own``) gives no keyword and no
    stamp: ``--max-weight-ratio`` multiplies each household's own starting
    weight, as in every release. Any other reference passes the shared
    reference vector as ``max_weight_reference``, so the bound is
    ``--max-weight-ratio`` times that reference.
    """

    name = getattr(args, "weight_bound_reference", WEIGHT_BOUND_OWN)
    if name == WEIGHT_BOUND_OWN:
        return {}, None
    from microcosm.calibrate.weight_bound import weight_bound_reference

    kind, column = WEIGHT_BOUND_REFERENCES[name]
    if column is not None and column not in households.columns:
        raise SystemExit(
            f"--weight-bound-reference {name} needs the household column "
            f"{column}, which the checkpoint does not have."
        )
    try:
        reference = weight_bound_reference(
            design_weights,
            kind,
            groups=None if column is None else households[column].to_numpy(),
        )
    except ValueError as error:
        raise SystemExit(f"--weight-bound-reference {name}: {error}") from error
    admitted = float(args.max_weight_ratio * reference.sum())
    total = float(np.sum(design_weights))
    if admitted < total * (1.0 - 1e-12):
        # The solver refuses the same bounds; say so before the solve starts.
        raise SystemExit(
            f"--weight-bound-reference {name} with --max-weight-ratio "
            f"{args.max_weight_ratio!r} admits a total weight of {admitted:,.0f}, "
            f"below the {total:,.0f} the solve conserves. Raise --max-weight-ratio."
        )
    return {"max_weight_reference": reference}, {"weight_bound_reference": name}


class _NetIncomeScales(NamedTuple):
    """The loss scales of a run with ``--net-income-scale-rows``.

    ``indices`` are the listed rows in the training order. ``defaults`` and
    ``scales`` hold one number for each training row: the default scale, and
    the scale the run uses (the default for a row that isn't listed).
    ``stamp`` is what the solver settings record.
    """

    indices: np.ndarray
    defaults: np.ndarray
    scales: np.ndarray
    stamp: dict

    def adjust(self, specs, weights, target_loss):
        """Raise each listed row's weight by the square root of its scale's rise.

        Records the option and the digest of the new weights in the stamp
        ``target_loss``, so a resume refuses weights of another setting.
        """

        adjusted = weights.copy()
        rows = self.indices
        adjusted[rows] *= np.sqrt(self.scales[rows] / self.defaults[rows])
        if not np.isfinite(adjusted).all():
            raise SystemExit("Nonfinite net income weight.")
        names = [loss_weighting.target_row_name(spec) for spec in specs]
        target_loss["weights_sha256"] = loss_weighting.target_loss_weights_sha256(
            names, adjusted
        )
        target_loss["net_income_scale"] = self.stamp
        return adjusted

    def starts(self, train_rows, specs, matrix, design, before, after, caps):
        """Each listed row at the design weights; logs those out of reach.

        A row is out of reach when its miss is above its own cap times its
        scale. The solver has no gradient on it until other rows move it.
        """

        from microcosm.build.holdout import held_estimates

        starts = held_estimates(matrix, np.asarray(train_rows)[self.indices], design)
        rows = {}
        outside = 0
        for i, start in zip(self.indices, starts.tolist(), strict=True):
            name, target = specs[i].name, float(specs[i].value)
            scale, cap = float(self.scales[i]), float(caps[i])
            distance = abs(start - target) - cap * scale
            if not math.isfinite(distance):
                raise SystemExit(f"Nonfinite start or reach for {name}.")
            rows[name] = {
                "target": target,
                "scale": scale,
                "default_scale": float(self.defaults[i]),
                "weight_before": float(before[i]),
                "weight_after": float(after[i]),
                "cap": cap,
                "start": start,
                "out_of_reach": distance > 0,
            }
            if distance > 0:
                outside += 1
                log(f"{name} start={start:+g} beyond reach by {distance:g}")
        log(f"Net income starts out of reach: {outside}/{len(rows)}")
        return rows


def _net_income_scales(args, specs):
    """The scales ``--net-income-scale-rows`` asks for; ``None`` without it.

    A state's net (gains minus losses) can be close to zero while both parts
    are large. The listed rows are measured against gains plus losses
    instead, from ``us_net_income_loss_scales.json``. The build stops when
    the list and the training targets don't match: a missing or repeated
    row, a row of another tax year or state, or a target that isn't the
    list's net times one factor for the whole kind of income.
    """

    selection = getattr(args, "net_income_scale_rows", "none")
    if selection == "none":
        return None
    from build_us_net_income_loss_scales import read_rows

    from microcosm.calibrate import default_target_loss_scales

    rows, digest = read_rows(_TOOLS_DIR / "us_net_income_loss_scales.json", selection)
    suffixes = tuple({".all." + name.rsplit(".", 1)[1] for name in rows})
    values = np.asarray([spec.value for spec in specs], dtype=np.float64)
    if not np.isfinite(values).all():
        raise SystemExit("Net income scaling needs finite training targets.")
    defaults = default_target_loss_scales(values)
    scales = defaults.copy()
    factors = {}
    indices = {}
    for i, spec in enumerate(specs):
        name = spec.name
        if name not in rows:
            if (
                name.startswith("irs_soi.")
                and ".state_" in name
                and name.endswith(suffixes)
            ):
                raise SystemExit(f"Unexpected state, tax year or table for {name}.")
            continue
        if name in indices:
            raise SystemExit(f"Duplicate training target {name}.")
        indices[name] = i
        row = rows[name]
        target = float(values[i])
        factor = target / row["net"]
        reference = factors.setdefault(row["kind"], factor)
        if not (
            math.isfinite(factor)
            and factor > 0
            and math.isclose(factor, reference, rel_tol=1e-6)
        ):
            raise SystemExit(f"{name} needs a common positive target/net factor.")
        scale = abs(target) * row["ratio"]
        if not math.isfinite(scale) or scale < abs(target) * (1 - 1e-12):
            raise SystemExit(f"Invalid net income scale for {name}: {scale}")
        scales[i] = scale
    if missing := rows.keys() - indices.keys():
        raise SystemExit(f"Missing training target {min(missing)}.")
    stamp = {
        "rows": selection,
        "n_rows": len(indices),
        "cap": getattr(args, "net_income_scale_cap", None),
        "json_sha256": digest,
        "scales_sha256": loss_weighting.target_loss_weights_sha256(
            [loss_weighting.target_row_name(spec) for spec in specs], scales
        ),
    }
    return _NetIncomeScales(np.asarray(list(indices.values())), defaults, scales, stamp)


_NET_INCOME_DIAGNOSTICS = (
    "The census in this block measures each training row against its own cap "
    "and scale. The top-level past_cap_census of calibration_diagnostics.json "
    "measures against max(abs(target), 1) and the solver's one cap "
    "(equivalent_cap when caps differ). fit_by_family_level_role and the "
    "held-out tables of calibration_summary.json measure against the target. "
    "Each target's target_loss_scale and target_loss_weight are the solver's, "
    "transformed when caps differ."
)


def release_target_loss_caps(args, target_set, train_specs, loss_weights, income=None):
    """The solver's loss cap, weights and scales, and the caps it stands for.

    One number for the run unless rows have caps of their own: the county
    rows under ``--county-target-loss-cap-scope county_rows``, or the listed
    state totals under ``--net-income-scale-cap``. Caps are declared by level
    first, through the shared ``target_loss_caps``, then for the listed rows.
    The solver gets the one-cap loss that equals them
    (``single_cap_equivalent``): the same loss value, row contributions and
    gradient, with the cap still one number. ``income`` holds the scales of
    ``--net-income-scale-rows``; without it every row has its default scale.

    Returns a mapping: ``cap``, ``weights`` and ``scales`` go to
    ``calibrate`` (``scales`` is ``None`` for the default scales); ``receipt``
    is ``None`` unless row caps are declared. With row caps, ``row_caps`` and
    ``row_scales`` are the declared cap and scale of each row, which
    :func:`target_loss_caps_receipt` reads after the solve.
    """

    county_cap = getattr(args, "county_rows_target_loss_cap", None)
    if county_cap is None and income is None:
        return {
            "cap": args.target_loss_cap,
            "weights": loss_weights,
            "scales": None,
            "receipt": None,
        }
    from microcosm.calibrate import default_target_loss_scales
    from microcosm.calibrate.target_loss_rules import (
        single_cap_equivalent,
        target_loss_caps,
    )

    by_level = {} if county_cap is None else {COUNTY_LEVEL: float(county_cap)}
    try:
        caps = target_loss_caps(
            args.target_loss_cap,
            levels=[
                loss_weighting.target_geography_level(spec) for spec in train_specs
            ],
            by_level=by_level,
        )
    except ValueError as error:
        raise SystemExit(f"Target loss caps: {error}") from error
    if income is None:
        row_scales = default_target_loss_scales(
            np.asarray([target.value for target in target_set], dtype=np.float64)
        )
    else:
        row_scales = income.scales
        if np.isscalar(caps):
            caps = np.full(len(train_specs), caps, dtype=np.float64)
        if income.stamp["cap"] is not None:
            caps[income.indices] = income.stamp["cap"]
        if (caps == caps[0]).all():
            return {
                "cap": float(caps[0]),
                "weights": loss_weights,
                "scales": row_scales,
                "row_caps": caps,
                "row_scales": row_scales,
                "receipt": None,
            }
    equivalent = single_cap_equivalent(caps, weights=loss_weights, scales=row_scales)
    return {
        "cap": equivalent.cap,
        "weights": equivalent.weights,
        "scales": equivalent.scales,
        "row_caps": equivalent.caps,
        "row_scales": row_scales,
        "receipt": {
            "default": float(args.target_loss_cap),
            "by_level": by_level,
            **({"net_income_scale": income.stamp} if income is not None else {}),
            **equivalent.receipt(),
        },
    }


def target_loss_caps_receipt(solver_loss: dict, result) -> dict | None:
    """What a solve under row caps records, for the summary and the diagnostics.

    ``None`` when the run has one cap. Otherwise the declared caps (the
    default, the cap of each level, the rows at each cap, and by name each row
    that is not at the default) and the past-cap census against each row's own
    cap (``row_cap_census``).

    ``calibration_diagnostics.json`` needs this block. The solver ran the
    equivalent one-cap loss, so the ``target_loss_scale`` and
    ``target_loss_weight`` of each target there are transformed. Its own
    ``past_cap_census`` reads every row on the default scale against
    ``equivalent_cap``, not against the row's own cap.
    """

    if solver_loss["receipt"] is None:
        return None
    names = [diagnostic.name for diagnostic in result.diagnostics]
    caps = solver_loss["row_caps"]
    default = solver_loss["receipt"]["default"]
    receipt = {
        **solver_loss["receipt"],
        "rows_not_at_default": {
            name: float(cap)
            for name, cap in zip(names, caps, strict=True)
            if cap != default
        },
        "past_cap_census": _row_cap_census(solver_loss, result),
        "how_to_read_the_diagnostics": (
            "The solver ran the one-cap loss that equals these row caps. In "
            "calibration_diagnostics.json the top-level past_cap_census and "
            "each target's target_loss_scale and target_loss_weight are the "
            "solver's: they read every row against equivalent_cap on "
            "transformed scales. For a row's own cap and the census against "
            "it, read this block."
        ),
    }
    if "net_income_scale" in receipt:
        receipt["how_to_read_the_diagnostics"] = _NET_INCOME_DIAGNOSTICS
    return receipt


def _row_cap_census(loss, result):
    """Rows past their cap at the start and the end, by each row's own cap."""

    from microcosm.calibrate.target_loss_rules import row_cap_census

    return row_cap_census(
        [row.name for row in result.diagnostics],
        [row.target for row in result.diagnostics],
        [row.initial_estimate for row in result.diagnostics],
        [row.final_estimate for row in result.diagnostics],
        scales=loss["row_scales"],
        caps=loss["row_caps"],
    )


def _stamped_settings(settings: dict | None) -> dict | None:
    """A recorded solver stamp, with the penalty keys it predates filled in.

    A stamp written before ``l2_basis`` and ``mass_parametrization`` existed
    was solved with their historical values, so it compares equal to a request
    for those values and to nothing else.
    """

    if settings is None:
        return None
    return {
        **{
            key: value
            for key, value in HISTORICAL_PENALTY.items()
            if key != "l2_lambda"
        },
        **settings,
    }


def _weights_digest(weights) -> str:
    """Digest of a calibrated household weight vector (float64 bytes)."""

    return hashlib.sha256(
        np.ascontiguousarray(weights, dtype=np.float64).tobytes()
    ).hexdigest()


def _run_identity_digest(identity: dict) -> str:
    """Content digest of a run identity (canonical JSON)."""

    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _verify_checkpoint_digests(checkpoint_dir: Path, identity: dict) -> None:
    """Refuse a registry, roles file or matrix whose bytes changed."""

    checks = (
        (
            checkpoint_dir / "target_registry.json",
            identity.get("target_registry_sha256"),
        ),
        (checkpoint_dir / TARGET_ROLES_FILENAME, identity.get("target_roles_sha256")),
        (
            checkpoint_dir / TARGET_MATRIX_FILENAME,
            (identity.get("target_matrix") or {}).get("sha256"),
        ),
    )
    if "lean_h5_sha256" in identity:
        checks += (
            (checkpoint_dir / "target_frame_lean.h5", identity["lean_h5_sha256"]),
        )
    for path, recorded in checks:
        if not path.exists() or _sha256(path) != recorded:
            raise SystemExit(
                f"{path.name} changed since materialize (or the run identity "
                "records none); the checkpoint and surface no longer agree. "
                "Re-run --stage materialize."
            )


def _require_current_artifact(
    identity: dict,
    *,
    consumer_export: dict,
    summary: dict,
    spine_qa: dict | None,
    out_h5: Path,
    out_h5_sha256: str,
    stage: str,
) -> None:
    """Refuse a calibrated H5, or evidence about it, from another calibration.

    The H5's bytes must be the ones ``consumer_export.json`` records; that
    export and the calibration summary must name the same materialization and
    the same weights; and QA evidence, when given, must be of these bytes and
    this materialization. The path is not compared: the sha binds the bytes
    wherever they are reached from.
    """

    if not summary:
        raise SystemExit(
            "calibration_summary.json: expected calibration and engine records, "
            f"found none. Please re-run --stage calibrate before --stage {stage}."
        )
    _require_stage_core(summary, "calibration_summary.json", "--stage calibrate")
    if spine_qa is not None:
        _require_stage_core(spine_qa, "spine_qa.json", "--stage qa")
    if "target_roles_sha256" not in identity:
        return
    digest = _run_identity_digest(identity)
    if consumer_export.get("run_identity_sha256") != digest:
        raise SystemExit(
            "consumer_export.json was written for another materialization "
            f"(or records none); re-run --stage calibrate before --stage {stage}."
        )
    if consumer_export.get("out_h5_sha256") != out_h5_sha256:
        raise SystemExit(
            f"{out_h5} is not the calibrated H5 this checkpoint's calibrate stage "
            f"wrote; re-run --stage calibrate before --stage {stage}."
        )
    weights_sha = consumer_export.get("weights_sha256")
    if weights_sha is None or summary.get("weights_sha256") != weights_sha:
        raise SystemExit(
            "The calibrated H5 and calibration_summary.json describe different "
            "weights (an interrupted recalibration?); re-run --stage calibrate "
            f"before --stage {stage}."
        )
    if spine_qa is not None:
        if spine_qa.get("run_identity_sha256") != digest:
            raise SystemExit(
                "spine_qa.json was written for another materialization; re-run "
                f"--stage qa before --stage {stage}."
            )
        if spine_qa.get("artifact_sha256") != out_h5_sha256:
            raise SystemExit(
                "spine_qa.json certifies other bytes than the calibrated H5 "
                f"({str(spine_qa.get('artifact_sha256'))[:12]}… vs "
                f"{out_h5_sha256[:12]}…); re-run --stage qa before --stage "
                f"{stage}."
            )


def _require_current_calibration(identity: dict, summary: dict, *, stage: str) -> None:
    """Refuse a calibration summary from another materialization.

    A sparse-era run identity (one that records ``target_roles_sha256``)
    binds its calibration: the summary must carry that identity's digest.
    A pre-sparse identity binds none; :func:`_verify_run_identity` refuses it
    first, as it records no engine.
    """

    if "target_roles_sha256" not in identity:
        return
    if summary.get("run_identity_sha256") != _run_identity_digest(identity):
        raise SystemExit(
            "calibration_summary.json does not belong to this checkpoint's "
            "materialization (its run identity differs or is not recorded); "
            f"re-run --stage calibrate before --stage {stage}."
        )


#: What a softmax solve's summary recorded before the exact cap step
#: (microcosm#1096): how many epochs ran out of renormalize-and-clamp rounds.
PRE_EXACT_CAP_SOFTMAX_RECEIPT = "softmax_cap_rounds_exhausted_epochs"
#: What it records since: the largest in-loop weight over its cap. ``None``
#: for a solve with no softmax cap step (projection, or softmax uncapped).
SOFTMAX_CAP_RECEIPT = "softmax_in_loop_max_cap_ratio"


def _require_exact_cap_step_summary(summary: dict, *, stage: str) -> None:
    """Refuse a softmax calibration summary from before the exact cap step.

    The old receipt counts epochs and the new one is a weight-to-cap ratio,
    so neither can stand in for the other. A summary that holds a count under
    the old key and lacks the new key was solved by the old step, and the
    manifest would carry ``None`` for the new key: the value of a solve with
    no softmax cap step, over a capped softmax solve. A projection solve from
    before the change recorded the old key as ``None``, and an older summary
    records neither key; both read as before.
    """

    if (
        summary.get(PRE_EXACT_CAP_SOFTMAX_RECEIPT) is not None
        and SOFTMAX_CAP_RECEIPT not in summary
    ):
        raise SystemExit(
            f"calibration_summary.json records {PRE_EXACT_CAP_SOFTMAX_RECEIPT}="
            f"{summary[PRE_EXACT_CAP_SOFTMAX_RECEIPT]!r} and no "
            f"{SOFTMAX_CAP_RECEIPT}: this checkpoint's softmax solve predates "
            "the exact cap step (microcosm#1096), and the two receipts measure "
            "different things. Calibrate the checkpoint again before --stage "
            f"{stage}: run --stage calibrate without --resume (--resume keeps "
            "a completed weights_latest.npz and this summary)."
        )


def load_checkpoint_surface(checkpoint_dir: Path, identity: dict | None = None):
    """The lean frame, design weights, registry, roles and matrix of a checkpoint.

    With ``identity`` (the materialize-time run identity) the registry, the
    roles and the matrix must still be the bytes materialize wrote. A
    checkpoint from before the sparse matrix (dense measure columns in the
    lean H5) is refused: re-run ``--stage materialize``.
    A checkpoint whose registry gives one geography two labels (written
    before microcosm#1335) is refused the same way.
    Returns ``(frame, design_weights, registry, roles, matrix)``.
    """

    from microcosm.calibrate import TargetRegistry
    from microcosm.calibrate.registry import GeographyLabelConflictError

    matrix_path = checkpoint_dir / TARGET_MATRIX_FILENAME
    roles_path = checkpoint_dir / TARGET_ROLES_FILENAME
    registry_path = checkpoint_dir / "target_registry.json"
    if not matrix_path.exists() or not roles_path.exists():
        raise SystemExit(
            f"{checkpoint_dir} has no {TARGET_MATRIX_FILENAME} or "
            f"{TARGET_ROLES_FILENAME}: it predates the sparse target matrix "
            "(its measures are dense H5 columns). Re-run --stage materialize "
            "with the current tool."
        )
    if identity is not None:
        _verify_checkpoint_digests(checkpoint_dir, identity)
    try:
        registry = TargetRegistry.from_json(registry_path)
    except GeographyLabelConflictError as error:
        # A materialize stage from before microcosm#1335 labelled a state's
        # population target with its postal code ("ME") and the ledger
        # targets with the state's name ("Maine").
        raise SystemExit(
            f"{registry_path} gives one geography more than one label, as "
            "checkpoints written before microcosm#1335 do. Re-run --stage "
            f"materialize with the current tool. {error}"
        ) from error
    roles = json.loads(roles_path.read_text())
    # Targets written before microcosm#1760 name their parent, their value
    # before and their factor under keys that this code does not read.
    cd_surface.refuse_targets_of_older_code(registry.specs, where=registry_path.name)
    cd_surface.refuse_targets_of_older_code(roles, where=TARGET_ROLES_FILENAME)
    matrix = cd_surface.load_target_matrix(matrix_path)
    frame, design_weights = load_lean_frame(checkpoint_dir / "target_frame_lean.h5")
    n_households = frame.n("household")
    if identity is not None and n_households != identity.get("households"):
        raise SystemExit(
            f"Lean checkpoint has {n_households} households but the run "
            f"identity pins {identity.get('households')}."
        )
    if [role["name"] for role in roles] != [spec.name for spec in registry.specs]:
        raise SystemExit(
            f"{TARGET_ROLES_FILENAME} is not row-aligned with target_registry.json."
        )
    if matrix.shape != (len(registry), n_households):
        raise SystemExit(
            f"{TARGET_MATRIX_FILENAME} is {matrix.shape}, not "
            f"{len(registry)} targets x {n_households} households."
        )
    return frame, design_weights, registry, roles, matrix


def calibrate_surface(
    frame,
    target_set,
    *,
    epochs: int,
    epoch_batch: int,
    max_weight_ratio: float,
    target_loss_cap: float,
    l2_lambda: float,
    seed: int,
    target_loss_weights: np.ndarray | None = None,
    warm: np.ndarray | None = None,
    done: int = 0,
    on_batch=None,
    l2_basis: str = HISTORICAL_PENALTY["l2_basis"],
    mass_parametrization: str = HISTORICAL_PENALTY["mass_parametrization"],
    target_loss_scales: np.ndarray | None = None,
    l2_anchor: dict | None = None,
    weight_bound: dict | None = None,
):
    """Epoch-batched warm-start calibration of ``target_set``.

    ``target_set`` comes from ``cd_surface.calibration_target_set``, which
    builds only the training targets, each a callable row of the checkpoint
    CSR. Each batch calls the kernel's ``calibrate``, which compiles those
    rows into its own CSR constraint matrix. ``target_loss_weights`` is
    row-aligned with ``target_set``; ``do_calibrate`` always passes the
    release weights (:func:`release_target_loss_weights`), and ``None`` (equal
    weights) is for harnesses. Returns ``(result, epochs_done)``.

    An option added after the first release (``target_loss_scales``, the
    ``l2_anchor`` keywords :func:`release_l2_anchor` returns and the
    ``weight_bound`` keywords :func:`release_weight_bound` returns) reaches
    ``calibrate`` only when a caller sets it, so a run that sets none makes
    the call every release has made.
    """

    from microcosm.calibrate import calibrate

    optional = {**(l2_anchor or {}), **(weight_bound or {})}
    if target_loss_scales is not None:
        optional["target_loss_scales"] = target_loss_scales
    batch = epoch_batch if epoch_batch > 0 else epochs
    result = None
    while done < epochs:
        this_batch = min(batch, epochs - done)
        batch_started = time.time()
        result = calibrate(
            frame,
            target_set,
            weight_entity="household",
            method=SOLVER_METHOD,
            epochs=this_batch,
            learning_rate=SOLVER_LEARNING_RATE,
            mass=SOLVER_MASS,
            max_weight_ratio=max_weight_ratio,
            target_loss_cap=target_loss_cap,
            l2_lambda=l2_lambda,
            l2_basis=l2_basis,
            mass_parametrization=mass_parametrization,
            seed=seed,
            target_loss_weights=target_loss_weights,
            warm_start_weights=warm,
            **optional,
        )
        done += this_batch
        warm = result.weights.copy()
        if on_batch is not None:
            on_batch(warm, done)
        log(
            f"batch -> {done}/{epochs} ep, "
            f"{time.time() - batch_started:.1f}s, "
            f"loss={result.final_loss:.5f}, "
            f"within10%={result.fraction_within_10pct:.2%}, "
            f"ESS={result.effective_sample_size:,.0f}"
        )
    return result, done


def _origin_columns(frame) -> dict:
    """The household columns ``weight_origin_summary`` groups by, if present."""

    households = frame.table("household")
    columns = {
        "spine": "household_spine",
        "source_id": "household_source_id",
        "state": "state_fips",
        "district": "congressional_district_geoid",
    }
    return {
        key: households[column].to_numpy() if column in households.columns else None
        for key, column in columns.items()
    }


def calibration_evidence(
    *,
    frame,
    roles: list[dict],
    matrix,
    design_weights: np.ndarray,
    weights: np.ndarray,
    target_loss_cap: float,
    checkpoint_dir: Path | None = None,
    identity: dict | None = None,
    county_target_loss_cap: float | None = None,
) -> dict:
    """The sparse-surface evidence the calibration summary adds.

    The CD holdout and the scored-only district targets (microcosm#1731),
    each scored against the pro-rata baseline; ESS over rows and distinct
    households with household-weight share by spine, and what the weights do
    to each district (``weight_origin``); and the fit of every target row by
    family, level and role (``fit_by_family_level_role``), at the design and
    the calibrated weights. All of it is report-only. With the checkpoint
    directory and run identity, a county run also scores its held-out ACS
    validation families (microcosm#922), which never reach the loss.
    ``county_target_loss_cap`` is the cap the county evidence is scored at
    when the county rows have a cap of their own; ``None`` scores it at
    ``target_loss_cap``.
    """

    origin = _origin_columns(frame)
    targets = np.asarray([float(record["value"]) for record in roles])
    return {
        "n_targets_on_surface": len(roles),
        "n_holdout_targets": len(cd_surface.holdout_rows(roles)),
        "n_scored_only_targets": len(cd_surface.scored_only_rows(roles)),
        "checkpoint_matrix": {
            "format": "csr_float32",
            "shape": [int(x) for x in matrix.shape],
            "nnz": int(matrix.nnz),
        },
        "weight_origin": {
            "design": cd_surface.weight_origin_summary(design_weights, **origin),
            "calibrated": cd_surface.weight_origin_summary(weights, **origin),
        },
        "fit_by_family_level_role": cd_surface.fit_by_family_level_role(
            roles,
            targets,
            {
                "design": cd_surface.row_estimates(matrix, design_weights),
                "calibrated": cd_surface.row_estimates(matrix, weights),
            },
            cap=target_loss_cap,
        ),
        "cd_holdout": cd_surface.score_cd_holdout(
            roles,
            matrix,
            design_weights=design_weights,
            final_weights=weights,
            cap=target_loss_cap,
        ),
        "cd_scored_only": cd_surface.score_cd_scored_only(
            roles,
            matrix,
            design_weights=design_weights,
            final_weights=weights,
            cap=target_loss_cap,
            receipt=(identity or {}).get("cd_scored_only"),
        ),
        **county_surface.calibration_evidence(
            frame,
            roles,
            matrix,
            design_weights,
            weights,
            target_loss_cap
            if county_target_loss_cap is None
            else county_target_loss_cap,
            checkpoint_dir=checkpoint_dir,
            identity=identity,
        ),
    }


def checkpoint_families(args) -> str:
    """The ``--families`` the checkpoint was materialized with, for calibrate's records.

    ``materialize_rss.json`` lists them, and package's refresh recipe reads
    the same list. The records keep the comma-joined string ``--families``
    takes, so a run that passes one flag at every stage records the bytes it
    did before (microcosm#2055). A receipt that names no families gives this
    run's ``--families``: the receipt has named them since microcosm#528 and
    calibrate refuses a checkpoint from before microcosm#1720, so only a
    checkpoint without its receipt takes the flag. A run whose ``--families``
    differs is told so, not refused: an omitted flag and a typed default
    look alike.
    """

    recorded = _load_json(Path(args.checkpoint_dir) / "materialize_rss.json").get(
        "families"
    )
    if recorded is None:
        return args.families
    families = recorded if isinstance(recorded, str) else ",".join(recorded)
    if families != args.families:
        log(
            f"calibrate: the checkpoint was materialized with --families "
            f"{families}; the records name those, not this run's --families "
            f"{args.families} (microcosm#2055)."
        )
    return families


@_local_gate_stage("calibrate")
def do_calibrate(args) -> None:
    # The checkout's code identity as this stage starts, before it loads or
    # solves anything. The write reads it again and refuses if the commit or
    # the dirty state changed in between (review of #1311).
    code = _repo_code_identity(allow_dirty=True)
    from microcosm.calibrate import write_calibration_diagnostics

    identity = _verify_run_identity(args)
    # microcosm#2055: the records name the checkpoint's families, read before
    # anything is solved.
    families = checkpoint_families(args)
    # Refuse a pre-#1019 checkpoint before hours of solving, not at export.
    _recorded_take_up(identity)
    # Likewise a checkpoint materialized from a pre-#1020, pre-#1021 or
    # pre-#1022 (income or SSI disability) staging run: the consumer export at
    # the end of this stage would refuse its summary.
    staging_summary = _stage_record(_staging_summary_path(args), "staging")
    family_records = _family_records(staging_summary)
    _require_local_immigration(staging_summary)
    _require_local_work_disability(staging_summary)
    _require_local_income_transfer(staging_summary)
    _require_local_dependent_income(staging_summary)
    _require_local_farm_rent_holders(staging_summary)
    _require_local_ssi_disability(staging_summary)
    _require_local_receipt_anchors(staging_summary)
    _require_local_spm_units(staging_summary)
    _require_local_pensions(staging_summary)
    _require_staging_engine(staging_summary)
    _require_summary_of_staging(staging_summary, identity["staging_sha256"])
    # microcosm#1661: and a donor of another lineage whose inherited
    # limitations nobody reviewed. Calibrate fixes the commit package accepts,
    # so the entry must be in the checkout before the solve starts.
    _require_reviewed_donor_lineage(staging_summary)
    # microcosm#1022: and a checkpoint without the recorded ACS SSI/Medicaid
    # take-up the export must apply.
    _recorded_ssi_medicaid_take_up(identity, args.checkpoint_dir)
    # microcosm#1720: likewise the recorded ACS ACA take-up and plan ratio.
    _recorded_aca_take_up(identity, args.checkpoint_dir)
    # microcosm#1712 part B: and the recorded ACS SNAP take-up.
    _recorded_snap_take_up(identity, args.checkpoint_dir)
    _apply_county_solver_profile(args, identity=identity)
    frame, design_weights, registry, roles, matrix = load_checkpoint_surface(
        args.checkpoint_dir, identity
    )
    n_households = frame.n("household")
    train_rows = cd_surface.train_rows(roles)
    train_specs = [registry.specs[index] for index in train_rows]
    income = _net_income_scales(args, train_specs)
    target_set = cd_surface.calibration_target_set(
        roles, matrix, n_households, specs=registry.specs
    )
    if [target.name for target in target_set] != [spec.name for spec in train_specs]:
        raise SystemExit(
            "The calibration TargetSet is not row-aligned with the training "
            "specs, so their loss weights would attach to the wrong targets."
        )
    base_weights, target_loss = release_target_loss_weights(args, train_specs)
    loss_weights = base_weights
    if income is not None:
        loss_weights = income.adjust(train_specs, base_weights, target_loss)
    solver_loss = release_target_loss_caps(
        args, target_set, train_specs, loss_weights, income
    )
    loss_distribution = loss_weighting.target_loss_weight_distribution(
        train_specs,
        loss_weights,
        row_mapping=county_surface.loss_row_mapping(train_specs),
    )
    log(
        f"calibrate: households={n_households}, targets={len(target_set)} "
        f"trained + {len(cd_surface.holdout_rows(roles))} held out + "
        f"{len(cd_surface.scored_only_rows(roles))} scored only, "
        f"nnz={matrix.nnz:,}, design_total={design_weights.sum():,.0f}"
    )
    log(
        "target loss shares: "
        + ", ".join(
            f"{cell['family']}/{cell['geography_level']}/{cell['basis']} "
            f"{cell['loss_share']:.1%} (equal {cell['equal_share']:.1%})"
            for cell in loss_distribution["by_family_level_basis"]
        )
    )

    stamp = _run_identity_digest(identity)
    l2_anchor, l2_anchor_stamp = release_l2_anchor(
        args, frame.table("household")["household_id"].to_numpy()
    )
    weight_bound, weight_bound_stamp = release_weight_bound(
        args, frame.table("household"), design_weights
    )
    named_options = {**(l2_anchor_stamp or {}), **(weight_bound_stamp or {})}
    settings = _solver_settings(args, target_loss, named_options or None)
    resume_npz = args.checkpoint_dir / "weights_latest.npz"
    warm, done = None, 0
    if args.resume and resume_npz.exists():
        saved = np.load(resume_npz)
        saved_stamp = (
            str(saved["run_identity_sha256"])
            if "run_identity_sha256" in saved
            else None
        )
        saved_settings = (
            json.loads(str(saved["solver_settings"]))
            if "solver_settings" in saved
            else None
        )
        if saved_stamp != stamp or _stamped_settings(saved_settings) != settings:
            raise SystemExit(
                "weights_latest.npz was calibrated for a different "
                "materialization (staging, surface, holdout or sample) or "
                "under different solver settings, or predates the stamp; "
                "refusing to warm-start from it. Delete it to recalibrate."
            )
        warm, done = saved["weights"], int(saved["epochs_done"])
        if len(warm) != n_households:
            raise SystemExit(
                f"weights_latest.npz carries {len(warm)} weights but the "
                f"checkpoint has {n_households} households."
            )
        log(f"RESUME from {done} epochs")
    if done >= args.epochs:
        summary_path = args.checkpoint_dir / "calibration_summary.json"
        previous = _stage_record(summary_path, "calibrate")
        if (
            previous.get("run_identity_sha256") == stamp
            and _stamped_settings(previous.get("solver_settings")) == settings
            and previous.get("weights_sha256") == _weights_digest(warm)
        ):
            _require_stage_core(previous, str(summary_path), "--stage calibrate")
            _require_same_family_records(family_records, previous)
            # The summary's evidence must be what this code computes from the
            # checkpoint and these weights. Otherwise the shortcut ships what
            # an older build wrote, such as county reliability grades that
            # counted group quarters as support from a checkpoint without
            # TYPEHUGQ. Recomputing it refuses that checkpoint exactly as a
            # fresh solve does (review of #1630).
            evidence = calibration_evidence(
                frame=frame,
                roles=roles,
                matrix=matrix,
                design_weights=design_weights,
                weights=np.asarray(warm, dtype=np.float64),
                target_loss_cap=args.target_loss_cap,
                checkpoint_dir=args.checkpoint_dir,
                identity=identity,
                county_target_loss_cap=args.county_rows_target_loss_cap,
            )
            stale = sorted(
                key
                for key, value in evidence.items()
                if json.dumps(previous.get(key), sort_keys=True)
                != json.dumps(value, sort_keys=True)
            )
            if stale:
                raise SystemExit(
                    f"calibration_summary.json records {stale} evidence that "
                    "this code does not compute from the checkpoint and the "
                    "weights_latest.npz weights, so another build wrote it. "
                    "Delete weights_latest.npz or run without --resume to "
                    "recalibrate."
                )
            # A completed checkpoint can predate the cumulative summary count.
            if previous.get("epochs_done") != done:
                previous["epochs_done"] = done
                summary_path.write_text(json.dumps(previous, indent=2))
            log(
                f"calibration already complete at {done} epochs and "
                "the calibration summary exists; nothing to do (delete "
                "weights_latest.npz to recalibrate)."
            )
            _write_calibrated_artifact(
                args,
                np.asarray(warm, dtype=np.float64),
                identity,
                settings,
                code=code,
            )
            county_surface.write_reports(
                args.checkpoint_dir, previous, identity=identity
            )
            return
        raise SystemExit(
            f"weights_latest.npz reports {done} epochs (>= --epochs "
            f"{args.epochs}) but calibration_summary.json is missing or "
            "belongs to another materialization, solver settings or weights "
            "(a summary written before the weights digest). Delete "
            "weights_latest.npz or run without --resume to recalibrate, or "
            "raise --epochs."
        )

    if income is not None:
        starts = income.starts(
            train_rows,
            train_specs,
            matrix,
            design_weights,
            base_weights,
            loss_weights,
            solver_loss["row_caps"],
        )

    # A solve replaces every output describing the calibration: none of the
    # previous ones may outlive it if this run stops part way.
    for name in CALIBRATION_OUTPUT_FILENAMES:
        if name != "weights_latest.npz":
            (args.checkpoint_dir / name).unlink(missing_ok=True)

    def save(weights: np.ndarray, epochs_done: int) -> None:
        np.savez(
            resume_npz,
            weights=weights,
            epochs_done=epochs_done,
            initial_weights=design_weights,
            staging_sha256=np.str_(identity["staging_sha256"]),
            run_identity_sha256=np.str_(stamp),
            solver_settings=np.str_(json.dumps(settings, sort_keys=True)),
        )

    started = time.time()
    result, done = calibrate_surface(
        frame,
        target_set,
        epochs=args.epochs,
        epoch_batch=args.epoch_batch,
        max_weight_ratio=args.max_weight_ratio,
        target_loss_cap=solver_loss["cap"],
        l2_lambda=args.l2_lambda,
        l2_basis=args.l2_basis,
        mass_parametrization=args.mass_parametrization,
        seed=args.seed,
        target_loss_weights=solver_loss["weights"],
        target_loss_scales=solver_loss["scales"],
        l2_anchor=l2_anchor,
        weight_bound=weight_bound,
        warm=warm,
        done=done,
        on_batch=save,
    )

    if result.problem.skipped:
        skipped = [getattr(item, "name", str(item)) for item in result.problem.skipped]
        raise SystemExit(
            f"Calibration compiled {len(skipped)} target(s) away "
            f"(e.g. {skipped[:5]}); the surface silently shrank. Fix the "
            "measures or the targets before shipping."
        )
    caps_receipt = target_loss_caps_receipt(solver_loss, result)
    scale_report = {}
    if income is not None:
        scale_report["net_income_scale"] = {
            "rows": starts,
            "row_cap_census": (
                caps_receipt["past_cap_census"]
                if caps_receipt is not None
                else _row_cap_census(solver_loss, result)
            ),
            "how_to_read_the_diagnostics": _NET_INCOME_DIAGNOSTICS,
        }
    summary = {
        **scale_report,
        "engine_versions": _stage_versions("calibrate"),
        **family_records,
        "run_identity_sha256": stamp,
        "solver_settings": settings,
        "weights_sha256": _weights_digest(result.weights),
        "households": n_households,
        "n_targets": result.problem.n_targets,
        "families": families,
        "geographies": identity.get("geographies", args.geographies),
        "soi_mode": identity.get("soi_mode"),
        "matrix_format": result.options["matrix_format"],
        "matrix_shape": [int(x) for x in result.problem.matrix.shape],
        "matrix_nnz": int(result.problem.matrix.nnz),
        "epochs": args.epochs,
        "epochs_done": int(done),
        "epoch_batch": args.epoch_batch,
        "max_weight_ratio": args.max_weight_ratio,
        # The solver's cap. With a cap for each row it is the equivalent
        # single cap, the largest value the loss can take; target_loss_caps
        # then records the declared row caps.
        "target_loss_cap": solver_loss["cap"],
        **({"target_loss_caps": caps_receipt} if caps_receipt is not None else {}),
        "target_loss": {**target_loss, "distribution": loss_distribution},
        "l2_lambda": args.l2_lambda,
        "l2_basis": args.l2_basis,
        **named_options,
        # Only a solve under a declared reference records its bound.
        **(
            {"weight_bound": result.options["weight_bound"]}
            if "weight_bound" in result.options
            else {}
        ),
        "mass_parametrization": args.mass_parametrization,
        "seed": args.seed,
        "initial_loss": round(result.initial_loss, 6),
        "final_loss": round(result.final_loss, 6),
        "fraction_within_10pct": round(result.fraction_within_10pct, 4),
        "effective_sample_size": round(result.effective_sample_size, 1),
        "ess_fraction": round(result.effective_sample_size / n_households, 4),
        "chi_square_distance": round(result.chi_square_distance, 6),
        # Softmax only: the largest in-loop weight over its cap, before the
        # closing projection (the last epoch batch).
        "softmax_in_loop_max_cap_ratio": (
            result.options.get("iterate_selection_receipt") or {}
        ).get("softmax_in_loop_max_cap_ratio"),
        "realized_max_weight_ratio": round(result.realized_max_weight_ratio, 4),
        "mass_conserved_ratio": round(
            float(result.weights.sum()) / float(design_weights.sum()), 6
        ),
        "sampling": identity.get("sampling"),
        **calibration_evidence(
            frame=frame,
            roles=roles,
            matrix=matrix,
            design_weights=design_weights,
            weights=np.asarray(result.weights, dtype=np.float64),
            target_loss_cap=args.target_loss_cap,
            checkpoint_dir=args.checkpoint_dir,
            identity=identity,
            county_target_loss_cap=args.county_rows_target_loss_cap,
        ),
        "total_wall_seconds": round(time.time() - started, 1),
        "peak_rss_gb": round(rss(), 3),
    }
    county_surface.write_reports(args.checkpoint_dir, summary, identity=identity)
    _write_calibrated_artifact(
        args,
        np.asarray(result.weights, dtype=np.float64),
        identity,
        settings,
        code=code,
    )

    holdout = summary["cd_holdout"]
    scored_only = summary.get("cd_scored_only") or {}
    outcome = write_calibration_diagnostics(
        result,
        args.checkpoint_dir / "calibration_diagnostics.json",
        target_registry=registry,
        build={
            "dataset_role": "non_default_local_area",
            "families": families,
            "geographies": identity.get("geographies", args.geographies),
            "soi_mode": identity.get("soi_mode"),
            "epochs": args.epochs,
            "epoch_batch": args.epoch_batch,
            "total_wall_seconds": summary["total_wall_seconds"],
            "peak_rss_gb": summary["peak_rss_gb"],
            "ess_fraction": summary["ess_fraction"],
            "mass_conserved_ratio": summary["mass_conserved_ratio"],
            "n_holdout_targets": summary["n_holdout_targets"],
            "sampling_rung": (identity.get("sampling") or {}).get("rung"),
            # The fields the calibration dashboard reads, as the national
            # release names them, plus the ACS local row mapping and digest.
            "target_loss_weighting": target_loss["weighting"],
            "target_loss_family_multipliers": target_loss["family_multipliers"] or None,
            "target_loss_cap": solver_loss["cap"],
            # Only a solve under row caps: the caps and the census against
            # them, so that this file says how to read its own census.
            **({"target_loss_caps": caps_receipt} if caps_receipt is not None else {}),
            **scale_report,
            "target_loss_row_mapping": target_loss["row_mapping"],
            "target_loss_weights_sha256": target_loss["weights_sha256"],
            "target_loss_distribution": loss_distribution,
        },
    )
    summary["calibration_diagnostics"] = (
        {
            "status": "available",
            "schema_version": outcome.schema_version,
            "sha256": outcome.sha256,
        }
        if outcome.status == "available"
        else {
            "status": "failed",
            "expected_schema_version": outcome.expected_schema_version,
            "error_code": outcome.error_code,
            "message": outcome.message,
        }
    )
    (args.checkpoint_dir / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    log(
        f"calibrate stage complete: loss={summary['final_loss']}, "
        f"within10%={summary['fraction_within_10pct']:.2%}, "
        f"diagnostics={outcome.status}"
        + (
            f"; CD holdout {holdout['n_targets']} targets: calibrated "
            f"{holdout['calibrated']['mean_abs_rel_error']:.2%} vs pro-rata "
            f"{holdout['pro_rata_baseline']['mean_abs_rel_error']:.2%} mean "
            "abs rel error"
            if holdout.get("n_targets")
            else ""
        )
        + (
            f"; CD scored-only {scored_only['n_targets']} targets: calibrated "
            f"{scored_only['calibrated']['mean_abs_rel_error']:.2%} vs pro-rata "
            f"{scored_only['pro_rata_baseline']['mean_abs_rel_error']:.2%} mean "
            "abs rel error"
            if scored_only.get("n_targets")
            else ""
        )
    )


def _resample_like_materialize(frame, identity: dict):
    """Re-draw the development rung materialize drew, or refuse.

    A full-rung (or pre-sampling) identity returns the frame unchanged. A
    sampled one re-draws with the recorded fraction and seed and must select
    exactly the recorded households.
    """

    sampling = identity.get("sampling") or {}
    if not sampling.get("sampled"):
        return frame
    sampled, receipt = cd_surface.sample_staging_frame(
        frame,
        fraction=float(sampling["sample_fraction"]),
        seed=int(sampling["sample_seed"]),
    )
    recorded = sampling.get("selected_household_ids_sha256")
    if receipt.get("selected_household_ids_sha256") != recorded:
        raise SystemExit(
            "Re-drawing the recorded development rung selected different "
            "households than materialize did; refusing to attach weights."
        )
    return sampled


def _with_live_stored_inputs(frame):
    """Move the donor's retired stored inputs to the installed engine's live ones.

    :func:`microcosm.build.us_runtime.retired_stored_inputs.with_live_stored_inputs`
    owns the rule; the engine is the installed policyengine-us, the one the
    package stage checks the artifact against and records as built-with. Only
    ACS-spine people may lack a WIC take-up decision: the staging builder
    generates none for them (microcosm#1154), and every donor row carries its
    own.
    """

    from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.build.us_runtime.retired_stored_inputs import (
        with_live_stored_inputs,
    )
    from microcosm.data import stored_inputs

    person = frame.table("person")
    tag = spine_column("person")
    if tag not in person.columns:
        raise SystemExit(
            f"Refusing to write the consumer artifact: the person table has no "
            f"{tag!r}, so it cannot show which people may lack a WIC decision."
        )
    acs_spine = person[tag].eq(ACS_2024_1YR_SPINE).fillna(False).to_numpy(dtype=bool)

    try:
        engine = stored_inputs.installed_us_engine()
    except ImportError as error:
        raise SystemExit(
            "Refusing to write the consumer artifact: the installed "
            "policyengine-us cannot be imported, so its retired stored inputs "
            f"cannot be moved to the live ones: {error}"
        ) from error
    try:
        return with_live_stored_inputs(
            frame, engine_variables=engine.variables, may_lack_decision=acs_spine
        )
    except ValueError as error:
        raise SystemExit(f"Refusing to write the consumer artifact: {error}") from error


#: Person columns the calibrated write loads from the staging H5; it copies
#: every other person column to the calibrated H5 in row ranges without
#: holding the person table whole (microcosm 1.7 · 3). These are the person
#: columns the steps between the staging read and the write read, taken from
#: the constants those steps use where they export one; a staging file without
#: one of them loads without it, as a whole-table read would. Checking for or
#: reading an unlisted staging column with ``in``, ``[]`` or ``.get`` raises
#: (``microcosm.build.fixed_frame_tables.with_unloaded_columns``); a check through
#: ``table.columns`` does not, so a step that checks a column that way must
#: have it listed here.
CALIBRATED_EXPORT_PERSON_COLUMNS: tuple[str, ...] = (
    # Frame membership.
    "person_id",
    "person_household_id",
    "person_tax_unit_id",
    "person_spm_unit_id",
    "person_family_id",
    "person_marital_unit_id",
    # Origin tag: every step below, and the per-tag null counts.
    spine_column("person"),
    # _require_local_hours.
    *US_HOURS_WORKED_POOL_OUTPUT_COLUMNS,
    # _require_acs_self_employment_identity (age is optional there).
    "SEMP",
    "ADJINC",
    "self_employment_income_before_lsr",
    *ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS,
    "partnership_income",
    "s_corp_income",
    "passive_partnership_s_corp_income",
    "tax_unit_role_input",
    "age",
    # with_acs_local_take_up_inputs (the source identity is optional there).
    US_SNAP_DISCRETIONARY_EXEMPTION_OUTPUT_COLUMN,
    *US_MEDICARE_TAKE_UP_OUTPUT_COLUMNS,
    US_HEAD_START_TAKE_UP_COLUMN,
    "HINS3",
    "SPORDER",
    "source_year",
    "source_household_id",
    "source_person_id",
    # with_recorded_acs_local_ssi_medicaid_take_up.
    *ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS,
    # refuse_us_esi_premium_nulls.
    *US_ESI_PREMIUMS_OUTPUT_COLUMNS,
    # with_live_stored_inputs.
    RETIRED_WIC_INPUT,
    LIVE_WIC_INPUT,
    RETIRED_PART_B_INPUT,
)

#: The most bytes of one row range the calibrated write reads from a staging
#: table's number and Boolean arrays, or writes, at a time.
_CALIBRATED_EXPORT_RANGE_BYTES = 128 * 1024 * 1024
_CALIBRATED_EXPORT_CONSUMER = (
    "ACS local calibrated H5 writer (_write_calibrated_artifact staging read)"
)
_STAGING_LOAD_BOUNDARY = "legacy calibrated US H5 load"
_EXPORT_BOUNDARY = "nullable US H5 export"


class _StagingRead:
    """The staging H5 opened for the calibrated write and read in parts.

    Opening refuses a denied pool by its bytes and its content, as
    ``load_legacy_calibrated_us_h5`` does, and then a file whose bytes are not
    ``expected_sha256``, the staging digest ``run_identity.json`` records, so
    a staging file replaced since materialize hashed it is refused before the
    store is opened for the write (the check against refused pool files
    before it reads the stored household weights); :meth:`require_unchanged`
    refuses a file whose bytes changed since it was opened.
    """

    def __init__(self, path: Path, *, expected_sha256: str) -> None:
        from microcosm.build.fixed_frame_tables import FixedFrameTableReader
        from microcosm.build.us_runtime.h5_io import (
            refuse_denied_pool_h5,
            refuse_unexpected_h5_digest,
        )
        from microcosm.frame.units import US_SCHEMA

        self.path = Path(path)
        self.sha256 = refuse_denied_pool_h5(
            self.path, consumer=_CALIBRATED_EXPORT_CONSUMER
        )
        refuse_unexpected_h5_digest(
            self.path,
            self.sha256,
            expected_sha256,
            consumer=_CALIBRATED_EXPORT_CONSUMER,
        )
        self.store = pd.HDFStore(self.path, mode="r")
        try:
            self.readers = {
                entity: FixedFrameTableReader(
                    self.store, entity, range_bytes=_CALIBRATED_EXPORT_RANGE_BYTES
                )
                for entity in US_SCHEMA.entities
            }
        except BaseException:
            self.store.close()
            raise

    def columns(self, entity: str) -> list[str]:
        """The staging table's columns; the household's without its weights."""

        columns = list(self.readers[entity].columns)
        if entity == "household":
            columns.remove("household_weight")
        return columns

    def require_unchanged(self) -> None:
        from microcosm.build.us_runtime.h5_io import assert_h5_unchanged

        assert_h5_unchanged(
            self.path, self.sha256, consumer=_CALIBRATED_EXPORT_CONSUMER
        )

    def close(self) -> None:
        self.store.close()


def _open_staging_for_calibrated_write(
    path: Path, *, expected_sha256: str
) -> _StagingRead:
    return _StagingRead(path, expected_sha256=expected_sha256)


def _staging_frame_for_calibrated_write(staging: _StagingRead):
    """The staging frame with its person table limited to the listed columns.

    Every other table is read whole. The frame is built as
    ``load_legacy_calibrated_us_h5`` builds it (household weights as typed
    calibrated weights, the denied-content refusal, the string dtype
    canonicalization). Its refusals also cover what the narrow person table
    leaves out: the whole tables' column names are held to the frame's
    column-name rules first, and every unloaded person string column and
    object block is decoded and checked as the whole-frame load checked it (a
    non-Boolean value in a nullable-Boolean column, an object column mixing
    strings and other values), then dropped.
    """

    from microcosm.build.fixed_frame_tables import with_unloaded_columns
    from microcosm.build.serialization_dtypes import canonicalize_frame_string_dtypes
    from microcosm.build.us_runtime.h5_io import refuse_denied_frame
    from microcosm.frame import Frame, WeightKind, Weights
    from microcosm.frame.bundle import validate_entity_column_names
    from microcosm.frame.units import US_SCHEMA

    validate_entity_column_names(
        US_SCHEMA,
        {entity: staging.columns(entity) for entity in US_SCHEMA.entities},
        ("household",),
    )
    listed = set(CALIBRATED_EXPORT_PERSON_COLUMNS)
    tables = {}
    for entity in US_SCHEMA.entities:
        reader = staging.readers[entity]
        columns = list(reader.columns)
        if entity == "person":
            columns = [column for column in columns if column in listed]
        table = pd.DataFrame(reader.read_columns(columns), index=reader.index())
        table.columns.name = reader.columns_name
        if entity == "person":
            table = with_unloaded_columns(table, set(reader.columns) - set(columns))
        tables[entity] = table
    household_weights = (
        tables["household"].pop("household_weight").to_numpy(dtype=np.float64)
    )
    frame = Frame.adopt(
        tables,
        US_SCHEMA,
        {"household": Weights(household_weights, WeightKind.CALIBRATED)},
    )
    refuse_denied_frame(frame, consumer=_CALIBRATED_EXPORT_CONSUMER)
    frame = canonicalize_frame_string_dtypes(
        frame, boundary=_STAGING_LOAD_BOUNDARY, in_place=True
    )
    _check_unloaded_person_objects(staging.readers["person"], listed)
    return frame


def _check_unloaded_person_objects(reader, listed: set[str]) -> None:
    """Decode and check the unloaded person columns that are read whole.

    The whole-frame load refused a nullable-Boolean column holding a
    non-Boolean value, and an object column mixing strings and other values,
    in every column, including those the projection then drops. Only pickled
    blocks and the columns the nullable-Boolean codec names can hold either,
    so only those are read, one block or column at a time.
    """

    from microcosm.build.serialization_dtypes import canonical_string_series

    for block in reader.whole_column_groups():
        unloaded = [column for column in block if column not in listed]
        if not unloaded:
            continue
        for column, series in reader.read_columns(unloaded).items():
            canonical_string_series(
                series,
                boundary=_STAGING_LOAD_BOUNDARY,
                table_name="person",
                column=column,
            )


def _staged_rows(reader, columns, start: int, stop: int, positions, window: int):
    """Staging rows for output rows ``start`` to ``stop`` of ``columns``.

    ``positions`` maps output rows to staging rows (``None`` when they are
    the same); reads go ``window`` staging rows at a time.
    """

    if positions is None:
        return reader.read_rows(columns, start, stop)
    wanted = positions[start:stop]
    parts: dict[str, list[np.ndarray]] = {column: [] for column in columns}
    first, last = int(wanted[0]), int(wanted[-1]) + 1
    for window_start in range(first, last, window):
        window_stop = min(window_start + window, last)
        inside = wanted[(wanted >= window_start) & (wanted < window_stop)]
        if not len(inside):
            continue
        rows = reader.read_rows(columns, window_start, window_stop)
        for column in columns:
            parts[column].append(rows[column][inside - window_start])
        del rows
    return {column: np.concatenate(parts[column]) for column in columns}


class _StreamedEntityPlan:
    """One entity table of the calibrated H5: where each column comes from.

    A column the steps hold in memory (every column of a table other than the
    person table, and the listed person columns) is taken from ``memory``,
    already projected, filled and converted for export. Every other column is
    read from the staging H5 and gets the same treatment on the way: the
    load's string canonicalization, the reviewed-null fill, and the export's
    string check.
    """

    def __init__(self, entity, reader, *, columns, memory, positions, window):
        self.entity = entity
        self.reader = reader
        #: Stored columns in order.
        self.columns = list(columns)
        #: Column name -> final in-memory values (pd.Series).
        self.memory = memory
        self.positions = positions
        self.window = window
        #: Staged column name -> its decided reviewed-null fill.
        self.fills: dict[str, ReviewedFill] = {}
        #: Stored dtype of every column.
        self.dtypes: dict[str, object] = {}
        self.nullable_boolean_columns: list[str] = []
        self._array_cache: dict[str, np.ndarray] = {}

    @property
    def staged(self) -> list[str]:
        return [column for column in self.columns if column not in self.memory]

    def whole_staged_groups(self) -> list[list[str]]:
        """Staged columns read whole from the staging H5 (pickled blocks and
        codec-named columns), grouped so each group is read at once."""

        staged = set(self.staged)
        groups = []
        for block in self.reader.whole_column_groups():
            group = [column for column in block if column in staged]
            if group:
                groups.append(group)
        return groups

    def _arrays_from_pickled(self, columns) -> dict[str, np.ndarray]:
        """Staged columns pickled in the staging H5 that the H5 stores as
        number or Boolean arrays (a filled object column, say), kept whole."""

        missing = [column for column in columns if column not in self._array_cache]
        if missing:
            for group in self.whole_staged_groups():
                wanted = [column for column in group if column in missing]
                if wanted:
                    for column, series in self.finished_staged_series(wanted).items():
                        self._array_cache[column] = series.to_numpy()
        return {column: self._array_cache[column] for column in columns}

    def staged_series(self, columns) -> dict[str, pd.Series]:
        """Staged columns whole, as the whole-table load would hold them."""

        from microcosm.build.serialization_dtypes import canonical_string_series

        decoded = self.reader.read_columns(columns)
        result = {}
        for column in columns:
            series = canonical_string_series(
                decoded.pop(column),
                boundary=_STAGING_LOAD_BOUNDARY,
                table_name=self.entity,
                column=column,
            )
            if self.positions is not None:
                series = series.iloc[self.positions]
            result[column] = series.reset_index(drop=True)
        return result

    def finished_staged_series(self, columns) -> dict[str, pd.Series]:
        """Staged columns whole after the fill and the export's string check."""

        from microcosm.build.serialization_dtypes import canonical_string_series

        result = {}
        for column, series in self.staged_series(columns).items():
            if column in self.fills:
                series = _reviewed_filled_values(series, self.fills[column])
            if isinstance(series.dtype, pd.BooleanDtype):
                raise TypeError(
                    f"Staging column {self.entity}.{column} loaded as nullable "
                    "Booleans, which the calibrated write does not convert."
                )
            result[column] = canonical_string_series(
                series,
                boundary=_EXPORT_BOUNDARY,
                table_name=self.entity,
                column=column,
                reject_untyped_all_missing_object=True,
            )
        return result

    def row_values(self, columns, start: int, stop: int) -> dict[str, np.ndarray]:
        values = {}
        staged = []
        pickled = []
        for column in columns:
            if column in self.memory:
                values[column] = self.memory[column].to_numpy()[start:stop]
            elif self.reader.is_row_readable(column):
                staged.append(column)
            else:
                pickled.append(column)
        for column, array in self._arrays_from_pickled(pickled).items():
            values[column] = array[start:stop]
        if staged:
            rows = _staged_rows(
                self.reader, staged, start, stop, self.positions, self.window
            )
            for column in staged:
                chunk = rows.pop(column)
                if column in self.fills:
                    chunk = _reviewed_filled_values(
                        pd.Series(chunk, copy=False), self.fills[column]
                    ).to_numpy()
                values[column] = chunk
        return {column: values[column] for column in columns}

    def whole_columns(self, columns) -> dict[str, object]:
        staged = [column for column in columns if column not in self.memory]
        finished = self.finished_staged_series(staged) if staged else {}
        return {
            column: (self.memory[column] if column in self.memory else finished[column])
            for column in columns
        }


def _final_export_series(series: pd.Series, *, entity: str, column: str):
    """A column as the export stores it, and whether it is a codec column.

    The export's string check, then nullable Booleans as ``put_frame_table``
    materializes them.
    """

    from microcosm.build.serialization_dtypes import canonical_string_series
    from microcosm.frame.materialize import materialize_nullable_booleans_for_pytables

    series = canonical_string_series(
        series,
        boundary=_EXPORT_BOUNDARY,
        table_name=entity,
        column=column,
        reject_untyped_all_missing_object=True,
    )
    materialized = materialize_nullable_booleans_for_pytables(series.to_frame(column))
    return materialized.table[column], column in materialized.missing_columns


def _streamed_calibrated_tables(
    args,
    staging: _StagingRead,
    frame,
    *,
    staging_summary: dict,
    loaded_columns: dict[str, list[str]],
    loaded_person_ids: np.ndarray,
    weights: np.ndarray,
):
    """Plan the calibrated H5's tables and apply the reviewed-null contract.

    ``frame`` is the staging frame after the take-up, development-rung,
    SSI/Medicaid and county steps; ``loaded_columns`` the columns its tables
    held when it was read. Applies to the whole tables what the whole-table
    write applied: the formula-owned projection, the reviewed-null fill
    (writing ``consumer_reviewed_null_fills.json`` and refusing as
    :func:`fill_reviewed_nulls` refuses), and the retired stored inputs.
    Returns (the per-entity plans, held-back columns by entity, fills, the
    retired-input provenance, the frame written from, the calibrated weights,
    the rows read or written at a time).
    """

    from microcosm.frame import WeightKind, Weights
    from microcosm.frame.units import US_SCHEMA

    for entity in US_SCHEMA.entities:
        if list(frame.table(entity).columns) != loaded_columns[entity]:
            raise SystemExit(
                f"A step before the calibrated write added, removed or "
                f"reordered {entity} columns; the streamed write cannot place "
                "them in the staging column order."
            )
    staging_columns = {entity: staging.columns(entity) for entity in US_SCHEMA.entities}
    formula_owned = _formula_owned_column_names(staging_columns)
    dropped = {
        entity: sorted(set(columns) & formula_owned)
        for entity, columns in staging_columns.items()
        if set(columns) & formula_owned
    }
    projected_columns = {
        entity: [column for column in columns if column not in formula_owned]
        for entity, columns in staging_columns.items()
    }
    projected, _ = _without_columns(frame, formula_owned)

    person_ids = projected.table("person")["person_id"].to_numpy()
    positions = None
    if len(person_ids) != len(loaded_person_ids) or not np.array_equal(
        person_ids, loaded_person_ids
    ):
        selected = np.flatnonzero(np.isin(loaded_person_ids, person_ids))
        if not np.array_equal(loaded_person_ids[selected], person_ids):
            raise SystemExit(
                "The calibrated write's person rows are not staging rows in "
                "staging order; it cannot copy the remaining person columns."
            )
        positions = selected

    readers = staging.readers
    row_bytes = max(
        sum(
            readers[entity].dtype(column).itemsize
            for column in readers[entity].columns
            if readers[entity].is_row_readable(column)
        )
        for entity in US_SCHEMA.entities
    )
    window = max(1, _CALIBRATED_EXPORT_RANGE_BYTES // max(1, row_bytes))
    plans = {}
    for entity in US_SCHEMA.entities:
        table = projected.table(entity)
        plans[entity] = _StreamedEntityPlan(
            entity,
            readers[entity],
            columns=projected_columns[entity],
            memory={column: table[column] for column in table.columns},
            positions=positions if entity == "person" else None,
            window=window,
        )

    # fill_reviewed_nulls on the whole tables, over the rows the H5 keeps. A
    # copied column is filled as it is written, so counting, which also tries
    # its fill, reads it in the parts it is copied in.
    rules = read_reviewed_null_rules(
        _staging_summary_path(args), summary=staging_summary
    )
    counts = []
    for entity, plan in plans.items():
        table = projected.table(entity)
        tags = reviewed_null_origin_tags(entity, table)
        counts.append(count_reviewed_nulls(entity, plan.memory, tags, rules))
        # The other columns copied in row ranges hold integers or Booleans, so
        # they have no nulls and are never filled.
        floats = [
            column
            for column in plan.staged
            if plan.reader.is_row_readable(column)
            and plan.reader.dtype(column).kind == "f"
        ]
        for start in range(0, len(table) if floats else 0, window):
            stop = min(start + window, len(table))
            counts.append(
                count_reviewed_nulls(
                    entity,
                    _staged_rows(
                        plan.reader, floats, start, stop, plan.positions, window
                    ),
                    None if tags is None else tags.iloc[start:stop],
                    rules,
                )
            )
        for group in plan.whole_staged_groups():
            counts.append(
                count_reviewed_nulls(entity, plan.staged_series(group), tags, rules)
            )

    # Everything the fill manifest records has been read: the whole-frame
    # load refused a changed staging file before writing any record.
    staging.require_unchanged()

    decision = decide_reviewed_fills(
        counts,
        rules,
        manifest_path=args.checkpoint_dir / "consumer_reviewed_null_fills.json",
    )
    filled_tables = {}
    for entity, plan in plans.items():
        in_memory, copied = {}, {}
        for column, fill in decision.fills_of(entity).items():
            fills = in_memory if column in plan.memory else copied
            fills[column] = fill
        if in_memory:
            table = projected.table(entity)
            apply_reviewed_fills(table, in_memory)
            filled_tables[entity] = table
        plan.fills = copied
    if filled_tables:
        projected = projected.replace_tables(**filled_tables)

    # microcosm#1263: the donor's retired stored inputs, on the loaded person
    # columns, which hold every retired and live WIC and Part B column.
    person_before = list(projected.table("person").columns)
    live_inputs = _with_live_stored_inputs(projected)
    live = live_inputs.frame
    person_after = list(live.table("person").columns)
    removed = set(person_before) - set(person_after)
    added = [column for column in person_after if column not in person_before]
    plans["person"].columns = [
        column for column in plans["person"].columns if column not in removed
    ] + added
    if [column for column in plans["person"].columns if column in person_after] != (
        person_after
    ):
        raise SystemExit(
            "The retired stored-input step reordered the loaded person columns; "
            "the streamed write cannot place them."
        )

    calibrated_weights = Weights(weights, WeightKind.CALIBRATED)
    for entity in US_SCHEMA.entities:
        plan = plans[entity]
        table = live.table(entity)
        memory = {column: table[column] for column in table.columns}
        if entity == "household":
            plan.columns.append("household_weight")
            memory["household_weight"] = pd.Series(
                calibrated_weights.values, index=table.index, copy=False
            )
        plan.memory = {}
        for column, series in memory.items():
            final, codec = _final_export_series(series, entity=entity, column=column)
            plan.memory[column] = final
            if codec:
                plan.nullable_boolean_columns.append(column)
        for group in plan.whole_staged_groups():
            for column, series in plan.finished_staged_series(group).items():
                plan.dtypes[column] = series.dtype
            del series
        for column in plan.columns:
            if column in plan.memory:
                plan.dtypes[column] = plan.memory[column].dtype
            elif column in plan.dtypes:
                continue
            elif column not in plan.fills:
                plan.dtypes[column] = plan.reader.dtype(column)
            elif plan.fills[column].value_type in (bool, int, float):
                # The fill casts to the variable's type whatever the values.
                probe = pd.Series([np.nan], dtype=plan.reader.dtype(column))
                plan.dtypes[column] = _reviewed_filled_values(
                    probe, plan.fills[column]
                ).dtype
            else:
                # A fill without a cast (an Enum or text default) leaves the
                # dtype to the values and the export's string conversion; the
                # column is then stored whole, so read it whole once here.
                plan.dtypes[column] = plan.finished_staged_series([column])[
                    column
                ].dtype
        plan.nullable_boolean_columns = [
            column for column in plan.columns if column in plan.nullable_boolean_columns
        ]
    return (
        plans,
        dropped,
        decision.entries,
        live_inputs.provenance,
        live,
        calibrated_weights,
        window,
    )


def _check_investment_export(args, identity):
    """Compare every observed investment input after the export's null fills."""
    from microcosm.build.us_runtime.acs_own_investment import PARTS

    columns = {"person": PARTS}
    original = _load_staging_columns(
        args.staging_h5, columns, expected_sha256=identity["staging_sha256"]
    ).table("person")
    exported = _load_calibrated_columns(args.out_h5, columns).table("person")
    index = pd.Index(original.person_id).get_indexer(exported.person_id)
    if (index < 0).any() or not exported.person_id.is_unique:
        raise SystemExit("Consumer investment rows differ from staging.")
    for name in PARTS:
        expected = original[name].to_numpy(dtype=float)[index]
        observed = ~np.isnan(expected)
        actual = exported[name].to_numpy(dtype=float)
        if not np.array_equal(actual[observed], expected[observed]):
            raise SystemExit(f"Consumer export changed staged {name}.")


def _write_calibrated_artifact(
    args, weights: np.ndarray, identity: dict, settings: dict, *, code: dict
) -> None:
    """Write the consumer-ready calibrated H5 with verified attachment.

    The weights attach by verified household-id vector equality between the
    lean checkpoint and the staging H5 (never positionally to an unverified
    file), and the engine-pass contract is applied to the artifact bytes —
    input-schema projection plus reviewed-null default fill — so a plain
    ``USSingleYearDataset``/``Microsimulation`` consumer loads the published
    file directly. The nullable staging H5 remains the archival nullable
    truth; every fill is recorded in the run's consumer manifest. ``code`` is
    the code identity the calibrate stage read when it started;
    ``consumer_export.json`` records it, and this function writes neither that
    file nor the H5 unless the checkout still has that commit and dirty state
    just before the H5.

    The staging person table is never held whole (microcosm 1.7 · 3). The
    steps before the write run on a frame holding the other tables whole and
    the person columns of :data:`CALIBRATED_EXPORT_PERSON_COLUMNS`; every other
    person column is copied from the staging H5 in row ranges, with the same
    projection, reviewed-null fill and export conversions, by
    ``write_streamed_nullable_us_h5``, which verifies the written file before
    it replaces ``--out-h5``. The staging H5 must be the file materialize
    hashed (``identity["staging_sha256"]``) when it is opened here, not only
    when the stage started, and must not change until then.
    """

    if args.out_h5 is None:
        return
    from microcosm.build.us_runtime.h5_io import (
        StreamedEntityTable,
        write_streamed_nullable_us_h5,
    )

    recorded_take_up = _recorded_take_up(identity)
    staging_summary = _stage_record(_staging_summary_path(args), "staging")
    _require_local_immigration(staging_summary)
    _require_local_work_disability(staging_summary)
    _require_local_income_transfer(staging_summary)
    _require_local_dependent_income(staging_summary)
    _require_local_farm_rent_holders(staging_summary)
    _require_local_ssi_disability(staging_summary)
    _require_local_receipt_anchors(staging_summary)
    _require_local_spm_units(staging_summary)
    _require_local_pensions(staging_summary)
    _require_staging_engine(staging_summary)
    _require_summary_of_staging(staging_summary, identity["staging_sha256"])
    ssi_medicaid, ssi_medicaid_path = _recorded_ssi_medicaid_take_up(
        identity, args.checkpoint_dir
    )
    aca, aca_path = _recorded_aca_take_up(identity, args.checkpoint_dir)
    snap, snap_path = _recorded_snap_take_up(identity, args.checkpoint_dir)
    staging = _open_staging_for_calibrated_write(
        args.staging_h5, expected_sha256=identity["staging_sha256"]
    )
    try:
        _require_local_pensions(staging_summary, staging.columns("person"))
        frame = _staging_frame_for_calibrated_write(staging)
        loaded_columns = {
            entity: list(frame.table(entity).columns) for entity in frame.entities
        }
        loaded_person_ids = frame.table("person")["person_id"].to_numpy().copy()
        _local_check(
            "local.hours_calibrate",
            EvidenceContext(
                frame=frame, artifacts={"staging_summary": staging_summary}
            ),
        )
        _local_check(
            "local.self_employment_identity_calibrate", EvidenceContext(frame=frame)
        )
        frame, take_up = _with_local_take_up(frame, seed=recorded_take_up["seed"])
        if take_up["assigned_sha256"] != recorded_take_up["assigned_sha256"]:
            raise SystemExit(
                "The consumer export's ACS take-up assignment differs from the "
                "one materialize calibrated against (microcosm#1019). Re-run "
                "--stage materialize against this staging file."
            )
        frame = _resample_like_materialize(frame, identity)
        # microcosm#1022: apply the ACS SSI/Medicaid take-up materialize
        # recorded on the same rung; it must reproduce the recorded digest.
        frame = _with_recorded_ssi_medicaid_take_up(
            frame, ssi_medicaid, ssi_medicaid_path
        )
        # microcosm#1720: and the ACS ACA take-up and plan ratio, likewise.
        frame = _with_recorded_aca_take_up(frame, aca, aca_path)
        # microcosm#1712 part B: and the ACS SNAP take-up, which replaces the
        # engine-free draw re-derived above on ACS rows.
        frame = _with_recorded_snap_take_up(frame, snap, snap_path)
        # microcosm#922: re-apply the county support moves materialize
        # recorded, so the published file carries the county codes
        # calibration saw.
        frame = county_surface.apply_recorded_support(
            frame, identity, args.checkpoint_dir
        )
        staging_ids = frame.table("household")["household_id"].to_numpy()
        with pd.HDFStore(
            args.checkpoint_dir / "target_frame_lean.h5", mode="r"
        ) as store:
            lean_ids = store["household"]["household_id"].to_numpy()
        if len(staging_ids) != len(lean_ids) or not np.array_equal(
            staging_ids, lean_ids
        ):
            raise SystemExit(
                "Staging household ids do not match the lean checkpoint's; "
                "refusing to attach calibrated weights to a different or "
                "reordered file."
            )
        if len(weights) != len(staging_ids):
            raise SystemExit(
                f"{len(weights)} calibrated weights cannot attach to "
                f"{len(staging_ids)} households."
            )

        # On policyengine-us 2.145.3 weeks_worked is an input
        # (policyengine-us#9660 part A1), so the projection keeps it: ACS rows
        # carry native WKWN weeks (microcosm#1021), and donor rows the
        # national's WKSWORK weeks.
        plans, dropped, fills, live_provenance, live, calibrated_weights, chunk_rows = (
            _streamed_calibrated_tables(
                args,
                staging,
                frame,
                staging_summary=staging_summary,
                loaded_columns=loaded_columns,
                loaded_person_ids=loaded_person_ids,
                weights=weights,
            )
        )
        del frame
        gc.collect()
        live.check_shared_columns()
        location_attributes = calibrated_location_root_attributes(
            staging_summary,
            targets_ladder_sha256=identity.get("ladder_sha256"),
        )
        tables = {
            entity: StreamedEntityTable(
                columns=tuple((column, plan.dtypes[column]) for column in plan.columns),
                index=live.table(entity).index,
                row_values=plan.row_values,
                whole_columns=plan.whole_columns,
                nullable_boolean_columns=tuple(plan.nullable_boolean_columns),
                columns_name=live.table(entity).columns.name,
            )
            for entity, plan in plans.items()
            if len(live.table(entity))
        }
        # The last moment before any byte of the artifact exists.
        _require_unchanged_code(code)
        write_streamed_nullable_us_h5(
            tables,
            Path(args.out_h5),
            period=PERIOD,
            artifact_kind="calibrated_local_area_artifact",
            household_weight_kind=calibrated_weights.kind.value,
            chunk_rows=chunk_rows,
            root_attributes=location_attributes,
            before_replace=staging.require_unchanged,
        )
    finally:
        staging.close()
    if _income_options(args):
        _check_investment_export(args, identity)
    (args.checkpoint_dir / "consumer_export.json").write_text(
        json.dumps(
            {
                "out_h5": str(Path(args.out_h5).resolve()),
                "out_h5_sha256": _sha256(args.out_h5),
                "run_identity_sha256": _run_identity_digest(identity),
                "weights_sha256": _weights_digest(weights),
                "solver_settings": settings,
                "staging_sha256": identity.get("staging_sha256"),
                "held_back_formula_owned": dropped,
                "held_back_total": sum(len(v) for v in dropped.values()),
                "filled_columns": len(fills),
                "total_values_filled": sum(f["filled_rows"] for f in fills),
                "acs_local_take_up": take_up,
                "acs_local_ssi_medicaid_take_up": {
                    "assigned_sha256": ssi_medicaid["assigned_sha256"],
                    "assignment_file": ssi_medicaid["assignment_file"],
                },
                "acs_local_aca_take_up": {
                    "assigned_sha256": aca["assigned_sha256"],
                    "assignment_file": aca["assignment_file"],
                },
                "acs_local_snap_take_up": {
                    "assigned_sha256": snap["assigned_sha256"],
                    "assignment_file": snap["assignment_file"],
                },
                "live_stored_inputs": live_provenance,
                # The code that wrote these bytes, as read when the stage
                # started. The build's ID names the packaging code, so
                # package refuses any other writer.
                "code": code,
                "note": (
                    "The engine-pass contract (input-schema projection + "
                    "reviewed-null default fill) is applied to the published "
                    "artifact bytes, so plain USSingleYearDataset/"
                    "Microsimulation consumers load it directly. The "
                    "nullable staging H5 remains the archival nullable "
                    "truth."
                ),
            },
            indent=2,
        )
    )
    log(f"wrote consumer-ready calibrated artifact {args.out_h5}")


def spine_composition(households: pd.DataFrame, persons: pd.DataFrame, weights):
    """Per-spine composition evidence (the microcosm#403 skew signature)."""

    from microcosm.build.us_runtime.base_pool import spine_column

    tag = spine_column("household")
    weights = np.asarray(weights, dtype=np.float64)
    person_counts = persons.groupby("person_household_id").size()
    household_size = (
        households["household_id"].map(person_counts).fillna(0).to_numpy(np.float64)
    )
    total_weight = float(weights.sum())
    composition = {}
    for spine in sorted(map(str, households[tag].dropna().unique())):
        mask = households[tag].eq(spine).to_numpy()
        spine_weight = float(weights[mask].sum())
        spine_person_weight = float((weights[mask] * household_size[mask]).sum())
        composition[spine] = {
            "households": int(mask.sum()),
            "household_weight": spine_weight,
            "household_weight_share": (
                spine_weight / total_weight if total_weight else 0.0
            ),
            "person_weight": spine_person_weight,
            "implied_persons_per_household": (
                spine_person_weight / spine_weight if spine_weight else 0.0
            ),
        }
    ess = cd_surface.kish_ess(weights)
    composition["_all"] = {
        "households": int(len(weights)),
        "household_weight": total_weight,
        "effective_sample_size": ess,
        "ess_fraction": ess / len(weights) if len(weights) else 0.0,
    }
    return composition


#: Engine variables the QA probe reads for its December-eligible SNAP take-up
#: snapshot (microcosm#1051 review). Informational only.
_QA_SNAP_VARIABLES: tuple[str, ...] = (
    "is_snap_eligible",
    "takes_up_snap_if_eligible",
    "snap",
    "has_usda_elderly_disabled",
    "spm_unit_count_children",
    "snap_earned_income",
)
#: Household types of the SNAP snapshot. They overlap (a unit with
#: children and earnings is in both); ``childless_adults`` units have neither
#: children nor an elderly or disabled member.
_QA_SNAP_HOUSEHOLD_TYPES: tuple[str, ...] = (
    "elderly_or_disabled",
    "with_children",
    "childless_adults",
    "with_earnings",
)
_QA_SNAP_UNIT_COLUMNS: tuple[str, ...] = (
    "spine",
    "state",
    "weight",
    "persons",
    "takes_up",
    "receives",
    *_QA_SNAP_HOUSEHOLD_TYPES,
)
#: What the QA's SNAP table is, and what it is not (microcosm#1051 review).
SNAP_DECEMBER_SNAPSHOT_LABEL = "December-eligible snapshot (unit- and person-weighted)"
SNAP_DECEMBER_SNAPSHOT_NOT_FNS = (
    "Not the FNS fiscal-year participation rate. USDA FNS participation "
    "rates are among eligible people over a federal fiscal year; this "
    "snapshot counts the SPM units the engine finds SNAP-eligible in "
    "December of the calendar year, and the people in them, and its "
    "receiving rates count a positive annual modeled benefit. It is "
    "informational and never graded."
)


def _qa_snap_eligible_units(
    sub_frame,
    values,
    *,
    household_weights: np.ndarray,
    position_by_id: pd.Series,
) -> pd.DataFrame:
    """One row per SPM unit of a QA chunk that is SNAP-eligible in December.

    PolicyEngine reads the monthly ``is_snap_eligible`` at a year period as
    its last month. Each row carries the unit's spine, state, household
    weight, member count (``persons``; every member carries the household
    weight, as the frame weights people), stored take-up flag, whether its
    annual modeled ``snap`` is positive, and the household-type flags of
    :data:`_QA_SNAP_HOUSEHOLD_TYPES`.
    """

    from microcosm.build.us_runtime.base_pool import spine_column

    person = sub_frame.table("person")
    spm_unit = sub_frame.table("spm_unit")
    unit_household = (
        pd.Series(
            person["person_household_id"].to_numpy(),
            index=person["person_spm_unit_id"].to_numpy(),
        )
        .groupby(level=0)
        .first()
        .reindex(spm_unit["spm_unit_id"].to_numpy())
    )
    if unit_household.isna().any():
        raise ValueError("QA: an SPM unit has no member person.")
    persons = (
        person["person_spm_unit_id"]
        .value_counts()
        .reindex(spm_unit["spm_unit_id"].to_numpy(), fill_value=0)
        .to_numpy(dtype=np.int64)
    )
    household_ids = unit_household.to_numpy()
    positions = position_by_id.reindex(household_ids).to_numpy()
    state = (
        pd.Series(
            np.asarray(values["state_code_str"]).astype(str),
            index=sub_frame.table("household")["household_id"].to_numpy(),
        )
        .reindex(household_ids)
        .to_numpy()
    )
    tag = spine_column("spm_unit")
    spine = (
        spm_unit[tag].astype(str).to_numpy()
        if tag in spm_unit
        else np.full(len(spm_unit), "unknown")
    )
    children = np.asarray(values["spm_unit_count_children"], dtype=np.float64) > 0
    elderly_or_disabled = np.asarray(values["has_usda_elderly_disabled"], dtype=bool)
    units = pd.DataFrame(
        {
            "spine": spine,
            "state": state,
            "weight": household_weights[positions.astype(np.int64)],
            "persons": persons,
            "takes_up": np.asarray(values["takes_up_snap_if_eligible"], dtype=bool),
            "receives": np.asarray(values["snap"], dtype=np.float64) > 0,
            "elderly_or_disabled": elderly_or_disabled,
            "with_children": children,
            "childless_adults": ~children & ~elderly_or_disabled,
            "with_earnings": (
                np.asarray(values["snap_earned_income"], dtype=np.float64) > 0
            ),
        },
        columns=list(_QA_SNAP_UNIT_COLUMNS),
    )
    eligible = np.asarray(values["is_snap_eligible"], dtype=np.float64) > 0
    return units.loc[eligible].reset_index(drop=True)


def snap_december_eligible_snapshot(units: pd.DataFrame) -> dict[str, object]:
    """SNAP take-up in a December-eligible snapshot, unit- and person-weighted.

    ``units`` holds one row per SPM unit that is SNAP-eligible in December
    (:func:`_qa_snap_eligible_units`). Every cell reports two rates over
    that population:

    - ``unit_take_up_rate``: the household weight of eligible units whose
      stored ``takes_up_snap_if_eligible`` is true, over all eligible unit
      weight;
    - ``person_take_up_rate``: eligible persons who take up over eligible
      persons, weighting each unit by its weight times its member count, as
      the frame weights people.

    The ``*_receiving_rate`` fields count a positive annual modeled ``snap``
    instead. This is not the FNS participation rate, which is among
    eligible people over a federal fiscal year
    (:data:`SNAP_DECEMBER_SNAPSHOT_NOT_FNS`). Reported overall, by household
    type, by spine (and type) and by state. Never graded (microcosm#1051
    review).
    """

    def cell(rows: pd.DataFrame) -> dict[str, object]:
        unit_weights = rows["weight"].to_numpy(dtype=np.float64)
        members = rows["persons"].to_numpy(dtype=np.float64)
        takes_up = rows["takes_up"].to_numpy(dtype=bool)
        receives = rows["receives"].to_numpy(dtype=bool)
        result: dict[str, object] = {
            "eligible_units": int(len(rows)),
            "eligible_persons": int(members.sum()),
        }
        for basis, weights in (
            ("unit", unit_weights),
            ("person", unit_weights * members),
        ):
            weight = float(weights.sum())
            taking_up = float(weights[takes_up].sum())
            receiving = float(weights[receives].sum())
            result.update(
                {
                    f"eligible_{basis}_weight": weight,
                    f"{basis}_take_up_weight": taking_up,
                    f"{basis}_take_up_rate": (
                        taking_up / weight if weight > 0 else None
                    ),
                    f"{basis}_receiving_weight": receiving,
                    f"{basis}_receiving_rate": (
                        receiving / weight if weight > 0 else None
                    ),
                }
            )
        return result

    def by_type(rows: pd.DataFrame) -> dict[str, object]:
        return {
            kind: cell(rows.loc[rows[kind].to_numpy(dtype=bool)])
            for kind in _QA_SNAP_HOUSEHOLD_TYPES
        }

    return {
        "label": SNAP_DECEMBER_SNAPSHOT_LABEL,
        "graded": False,
        "all": cell(units),
        "by_household_type": by_type(units),
        "by_spine": {
            str(spine): {"all": cell(rows), "by_household_type": by_type(rows)}
            for spine, rows in units.groupby("spine", sort=True)
        },
        "by_state": {
            str(state): cell(rows) for state, rows in units.groupby("state", sort=True)
        },
    }


#: What the composition report asks the engine for beyond the snapshot's
#: variables, in the same pass over each chunk (microcosm#1712).
_QA_SNAP_COMPOSITION_VARIABLES: tuple[str, ...] = tuple(
    variable
    for variable in SNAP_CASELOAD_COMPOSITION_HOLDOUT_VARIABLES
    if variable not in _QA_SNAP_VARIABLES
)
#: The composition report's take-up shares among eligible units, by state.
_QA_SNAP_TAKE_UP_SHARES: tuple[str, ...] = (
    "flagged_share_of_eligible_units",
    "receiving_share_of_eligible_units",
    "receiving_share_of_eligible_persons",
)
#: The calibration's state SNAP rows the fit table reads, by the token of
#: their target names (the ``usda_snap`` family of the local registry).
_QA_SNAP_STATE_FIT_MEASURES: tuple[tuple[str, str], ...] = (
    ("households", "average_monthly_households"),
    ("persons", "average_monthly_persons"),
    ("benefits", "state_benefits"),
)
_QA_STATE_GEOGRAPHY_PREFIX = "0400000US"
_QA_SNAP_FIT_FIELDS: tuple[str, ...] = (
    "target",
    "initial_estimate",
    "final_estimate",
    "relative_error",
)


def _qa_snap_composition_units(
    sub_frame,
    values,
    *,
    household_weights: np.ndarray,
    position_by_id: pd.Series,
) -> pd.DataFrame:
    """Every SPM unit of a QA chunk, with the composition report's columns.

    One row per unit: its spine, its household's calibrated weight and the
    engine's values of :data:`SNAP_CASELOAD_COMPOSITION_HOLDOUT_VARIABLES`
    for the period, as #1714's report reads them in the national (a monthly
    true-or-false value read for the year is December's; ``snap`` is the
    year's total). Unlike :func:`_qa_snap_eligible_units` it keeps every
    unit, eligible or not: the report counts eligibility itself.
    """

    from microcosm.build.us_runtime.base_pool import spine_column

    person = sub_frame.table("person")
    spm_unit = sub_frame.table("spm_unit")
    unit_household = (
        pd.Series(
            person["person_household_id"].to_numpy(),
            index=person["person_spm_unit_id"].to_numpy(),
        )
        .groupby(level=0)
        .first()
        .reindex(spm_unit["spm_unit_id"].to_numpy())
    )
    if unit_household.isna().any():
        raise ValueError("QA: an SPM unit has no member person.")
    positions = position_by_id.reindex(unit_household.to_numpy()).to_numpy()
    units = pd.DataFrame(
        {
            variable: np.asarray(values[variable])
            for variable in SNAP_CASELOAD_COMPOSITION_HOLDOUT_VARIABLES
        }
    )
    units["weight"] = household_weights[positions.astype(np.int64)]
    tag = spine_column("spm_unit")
    units["spine"] = (
        spm_unit[tag].astype(str).to_numpy()
        if tag in spm_unit
        else np.full(len(spm_unit), "unknown")
    )
    return units


def _qa_snap_composition(units: pd.DataFrame | None) -> dict[str, object]:
    """#1714's SNAP caseload composition on the local release (microcosm#1712).

    The top level is the national file's payload over every row, so whatever
    reads the national's ``us_snap_caseload_composition_holdout.json`` reads
    this one; ``by_spine`` holds the same payload for each spine's units, and
    each payload has its national row and one row per state. A report that
    cannot be made (a unit's state that is no state, a weight that is not
    finite) is recorded as unavailable, as the national records one, and QA
    goes on. Informational, never graded.
    """

    try:
        if units is None or units.empty:
            raise ValueError("QA read no SPM unit.")
        payload = snap_caseload_composition_holdout_payload(
            units.drop(columns=["spine"]), period=PERIOD
        )
        payload["by_spine"] = {
            str(spine): snap_caseload_composition_holdout_payload(
                rows.drop(columns=["spine"]), period=PERIOD
            )
            for spine, rows in units.groupby("spine", sort=True)
        }
    except Exception as error:
        # Observational, as in the national: no new QA refusal.
        log(
            f"qa: SNAP caseload composition unavailable ({type(error).__name__}: {error})"
        )
        payload = snap_caseload_composition_holdout_unavailable(error, period=PERIOD)
    payload["issue"] = "microcosm#1712"
    payload["scope"] = "every row of the local release; by_spine, each spine's rows"
    return payload


def _finite_or_none(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _qa_snap_state_fit(diagnostics: object, composition: dict) -> dict[str, object]:
    """The calibration's state SNAP rows, target against fitted (microcosm#1712).

    Reads the ``usda_snap`` rows of ``calibration_diagnostics.json``: FNS
    fiscal year 2024 average monthly households and annual benefit totals
    (and average monthly persons, should the registry hold them; the local
    registry holds none),
    each with its target, the estimate before the solve and after it, and
    the relative error. The totals sum the states whose target and fitted
    value are both finite. Beside each state are the composition report's
    figures for it over every row: receiving units and persons, their annual
    benefits and the take-up shares among eligible units, with the shares
    the report lists at or above its saturation threshold, and each spine's
    receiving units and benefits. Those count units eligible in December
    with a positive annual benefit, which is not the measure the calibration
    fits. Informational, never graded.
    """

    base: dict[str, object] = {
        "schema_version": 1,
        "issue": "microcosm#1712",
        "period": PERIOD,
        "graded": False,
        "source": "calibration_diagnostics.json: the rows of the usda_snap family",
        "fit_fields": list(_QA_SNAP_FIT_FIELDS),
        "composition_note": (
            "From us_snap_caseload_composition_holdout.json, every row: SPM "
            "units eligible in December with a positive annual snap, not the "
            "measure the calibration fits."
        ),
    }
    targets = diagnostics.get("targets") if isinstance(diagnostics, dict) else None
    if not isinstance(targets, list):
        return {
            **base,
            "status": "unavailable",
            "reason": "calibration_diagnostics.json holds no target rows.",
        }
    fits: dict[str, dict[str, dict[str, float | None]]] = {}
    not_read: list[str] = []
    for row in targets:
        if not isinstance(row, dict):
            continue
        if (row.get("registry") or {}).get("family") != "usda_snap":
            continue
        name = str(row.get("target_name") or row.get("name") or "")
        geography = str((row.get("hierarchy") or {}).get("geography_id") or "")
        measure = next(
            (label for label, token in _QA_SNAP_STATE_FIT_MEASURES if token in name),
            None,
        )
        if measure is None or not geography.startswith(_QA_STATE_GEOGRAPHY_PREFIX):
            not_read.append(name)
            continue
        state = geography[len(_QA_STATE_GEOGRAPHY_PREFIX) :]
        fits.setdefault(state, {})[measure] = {
            field: _finite_or_none(row.get(field)) for field in _QA_SNAP_FIT_FIELDS
        }
    beside: dict[str, dict[str, object]] = {}
    if composition.get("status") == "available":
        saturated = composition.get("states_at_or_above_saturation_threshold") or {}
        spine_states = {
            str(spine): {
                str(row["state_fips"]): row["receiving"]
                for row in payload.get("states") or ()
            }
            for spine, payload in (composition.get("by_spine") or {}).items()
            if payload.get("status") == "available"
        }
        for row in composition.get("states") or ():
            state = str(row["state_fips"])
            take_up = row["take_up"]
            receiving = row["receiving"]
            beside[state] = {
                "receiving_weighted_units": receiving["weighted_units"],
                "receiving_weighted_persons": receiving["weighted_persons"],
                "receiving_annual_benefits": receiving["annual_benefits"],
                **{share: take_up.get(share) for share in _QA_SNAP_TAKE_UP_SHARES},
                "shares_at_or_above_saturation_threshold": sorted(
                    share for share, states in saturated.items() if state in states
                ),
                "receiving_by_spine": {
                    spine: {
                        "weighted_units": rows[state]["weighted_units"],
                        "annual_benefits": rows[state]["annual_benefits"],
                    }
                    for spine, rows in sorted(spine_states.items())
                    if state in rows
                },
            }
    measures = [label for label, _token in _QA_SNAP_STATE_FIT_MEASURES]
    totals: dict[str, dict[str, float | None]] = {}
    for measure in measures:
        cells = [
            fit[measure]
            for fit in fits.values()
            if measure in fit
            and fit[measure]["target"] is not None
            and fit[measure]["final_estimate"] is not None
        ]
        if not cells:
            continue
        target = sum(cell["target"] for cell in cells)
        final = sum(cell["final_estimate"] for cell in cells)
        totals[measure] = {
            "states": len(cells),
            "target": target,
            "final_estimate": final,
            "relative_error": (final - target) / target if target else None,
        }
    return {
        **base,
        "status": "available",
        "saturation_threshold": SNAP_SATURATION_THRESHOLD,
        "composition_status": composition.get("status"),
        "totals": totals,
        "states": [
            {
                "state_fips": state,
                **{measure: fit.get(measure) for measure in measures},
                "composition": beside.get(state),
            }
            for state, fit in sorted(fits.items())
        ],
        "rows_not_read": sorted(not_read),
    }


def _write_qa_report(path: Path, payload: dict) -> str:
    """Write one QA report as strict JSON; return the file's sha256."""

    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return _sha256(path)


def _qa_snap_reports(checkpoint_dir: Path, spine_qa: dict) -> dict[str, object]:
    """The QA stage's SNAP reports ``spine_qa.json`` records, to ship beside it.

    A QA run from before microcosm#1712 records none, and the release ships
    without them. A recorded report must still hold the bytes QA wrote.
    """

    recorded = spine_qa.get("snap_reports") or {}
    if not isinstance(recorded, dict):
        raise SystemExit(
            "spine_qa.json records its SNAP reports in no mapping; re-run --stage qa."
        )
    reports: dict[str, object] = {}
    for name, sha256 in recorded.items():
        if name not in QA_SNAP_REPORT_FILENAMES:
            raise SystemExit(
                f"spine_qa.json records an unknown SNAP report {name!r}; re-run "
                "--stage qa."
            )
        path = Path(checkpoint_dir) / name
        if not path.is_file() or _sha256(path) != sha256:
            raise SystemExit(
                f"{name} is missing or changed since --stage qa wrote it; re-run "
                "--stage qa."
            )
        reports[name] = _load_json(path)
    return reports


#: What the QA's SSI comparison with SSA is (microcosm#1973).
SSA_SSI_COMPARISON_DEFINITION = (
    "Weighted SSI recipients (people with a positive annual modeled ssi, the "
    "federal payment) and SSI dollars against SSA. SSA's state figures are "
    "the run's own SSA target rows (family ssa: roles ssi_recipients and "
    "ssi_state_payments; none when --families leaves ssa out), and its "
    "national figure is their sum. By age band, recipients are compared with "
    "SSA's December counts of federal-payment recipients under 18, 18 to 64 "
    "and 65 and over, the counts the take-up stage assigns receipt by "
    "(run_identity.json), with each person's age as the calibrated file "
    "gives it. Each ratio is the model's figure over SSA's. SSA's state "
    "recipient counts include people paid only a state supplement; its age "
    "bands do not. Recorded, never graded."
)


def _accumulate_qa_ssi(
    totals: dict, sub_frame, values, *, person_weight: np.ndarray
) -> None:
    """Add one QA chunk's weighted SSI to ``totals``, by state and age band.

    The state is the household's ``state_code_str``; the age band is one of
    the take-up stage's SSA bands, read from the person's ``age``. A file
    without ``age`` gives no band figures (``totals["age_missing"]``).
    """

    from microcosm.build.us_runtime.ssi_take_up import US_SSI_TAKE_UP_AGE_TARGETS

    person = sub_frame.table("person")
    ssi = np.asarray(values["ssi"], dtype=np.float64)
    receives = ssi > 0
    state = (
        pd.Series(
            np.asarray(values["state_code_str"]).astype(str),
            index=sub_frame.table("household")["household_id"].to_numpy(),
        )
        .reindex(person["person_household_id"].to_numpy())
        .to_numpy()
    )
    sums = (
        pd.DataFrame(
            {
                "state": state,
                "recipients": np.where(receives, person_weight, 0.0),
                "payments": np.where(receives, person_weight * ssi, 0.0),
            }
        )
        .groupby("state", sort=True)[["recipients", "payments"]]
        .sum()
    )
    by_state = totals.setdefault("by_state", {})
    for code, row in sums.iterrows():
        cell = by_state.setdefault(str(code), {"recipients": 0.0, "payments": 0.0})
        cell["recipients"] += float(row["recipients"])
        cell["payments"] += float(row["payments"])
    if "age" not in person:
        totals["age_missing"] = True
        return
    age = pd.to_numeric(person["age"], errors="coerce").to_numpy(dtype=np.float64)
    by_band = totals.setdefault(
        "by_age_band", {band.key: 0.0 for band in US_SSI_TAKE_UP_AGE_TARGETS}
    )
    for band in US_SSI_TAKE_UP_AGE_TARGETS:
        by_band[band.key] += float(person_weight[band.contains(age) & receives].sum())


def ssa_ssi_comparison(
    totals: dict, *, ssa_rows: list[dict], bands: list[dict]
) -> dict[str, object]:
    """SSI recipients and payments against SSA: by state, nationally, by age.

    ``totals`` is :func:`_accumulate_qa_ssi`'s sum over every QA chunk.
    ``ssa_rows`` are the run's SSA target records (``target_roles.json``,
    family ``ssa``), keyed by ``state_fips`` and ``source_measure_id``;
    ``bands`` the take-up stage's band records from the run identity
    (``age_band``, ``label``, ``national_target``). A figure SSA does not
    give, or gives as no finite number, is ``None``, as is its ratio: the
    record never stops QA. Recorded, never graded (microcosm#1973).
    """

    from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_POSTAL

    def number(value: object) -> float | None:
        try:
            result = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return result if np.isfinite(result) else None

    def pair(model: float, ssa: float | None) -> dict[str, float | None]:
        return {"model": model, "ssa": ssa, "ratio": model / ssa if ssa else None}

    measures = {"recipient_count": "recipients", "payment_amount": "payments"}
    ssa_by_state: dict[str, dict[str, float]] = {}
    for row in ssa_rows:
        measure = measures.get(str(row.get("source_measure_id")))
        postal = US_STATE_FIPS_TO_POSTAL.get(str(row.get("state_fips") or ""))
        value = number(row.get("value"))
        if measure is not None and postal is not None and value is not None:
            ssa_by_state.setdefault(postal, {})[measure] = value
    model_by_state = totals.get("by_state", {})
    by_state = {
        postal: {
            measure: pair(
                float(model_by_state.get(postal, {}).get(measure, 0.0)),
                ssa_by_state.get(postal, {}).get(measure),
            )
            for measure in ("recipients", "payments")
        }
        for postal in sorted(set(model_by_state) | set(ssa_by_state))
    }
    national = {}
    for measure in ("recipients", "payments"):
        given = [cells[measure] for cells in ssa_by_state.values() if measure in cells]
        national[measure] = pair(
            sum(float(cell[measure]) for cell in model_by_state.values()),
            sum(given) if given else None,
        )
    record: dict[str, object] = {
        "issue": "microcosm#1973",
        "graded": False,
        "definition": SSA_SSI_COMPARISON_DEFINITION,
        "ssa_state_rows": len(ssa_rows),
        "national": national,
        "by_state": by_state,
    }
    if totals.get("age_missing"):
        record["by_age_band"] = None
        record["by_age_band_note"] = "The calibrated file has no person age."
        return record
    ssa_by_band = {
        str(band.get("age_band")): band for band in bands if isinstance(band, dict)
    }
    model_by_band = totals.get("by_age_band", {})
    record["by_age_band"] = {
        key: {
            "label": ssa_by_band.get(key, {}).get("label"),
            **pair(model, number(ssa_by_band.get(key, {}).get("national_target"))),
        }
        for key, model in model_by_band.items()
    }
    record["recipients_outside_age_bands"] = national["recipients"]["model"] - sum(
        model_by_band.values()
    )
    return record


def do_qa(args) -> None:
    """Chunked engine probe on the calibrated artifact.

    Records per-spine SSI incidence and, informationally, a December-eligible
    SNAP take-up snapshot (unit- and person-weighted; not the FNS fiscal-year
    participation rate) by spine, state and household type (microcosm#1051
    review), and SSI recipients and payments against SSA by state, nationally
    and by age band (:func:`ssa_ssi_comparison`, microcosm#1973). Reads the
    packaged artifact bytes PLAIN — no
    private projection or fill — so the probe doubles as the proof that
    ordinary ``USSingleYearDataset``/``Microsimulation`` consumers can load
    the file (the engine-pass contract was applied at export).

    The file is read one chunk of ``--hh-chunk`` households at a time
    (``LegacyCalibratedUSH5Households``): each chunk holds every column of
    its households' rows, exactly the frame ``Frame.select`` gave on the
    whole loaded file, so the engine and the sums see what they saw then,
    in the same order. Opening the file applies the whole load's refusals;
    leaving it refuses a file that changed while qa read it.

    The same engine pass over each chunk feeds two SNAP reports
    (microcosm#1712), written before ``spine_qa.json``, which records each
    one's sha256 so that package ships them beside it: #1714's held-out
    caseload composition at the release's weights, for every row and each
    spine apart (``us_snap_caseload_composition_holdout.json``,
    :func:`_qa_snap_composition`), and the calibration's state SNAP rows,
    target against fitted, beside the composition's figures for each state
    (``us_snap_state_fit.json``, :func:`_qa_snap_state_fit`). Both are
    informational and never graded.
    """

    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

    # The reports name this checkpoint's materialization, so before the file is
    # opened it has to be the one this checkpoint's calibrate stage wrote, as
    # finalize and package require. One left from an earlier materialization
    # holds the take-up that one assigned.
    identity = _verify_run_identity(args)
    artifact_sha256 = _sha256(args.out_h5)
    _require_current_artifact(
        identity,
        consumer_export=_load_json(args.checkpoint_dir / "consumer_export.json"),
        summary=_stage_record(
            args.checkpoint_dir / "calibration_summary.json", "calibrate"
        ),
        spine_qa=None,
        out_h5=args.out_h5,
        out_h5_sha256=artifact_sha256,
        stage="qa",
    )
    with _open_calibrated_households(
        args.out_h5, expected_sha256=artifact_sha256
    ) as households:
        # The whole load read these tags before the first engine pass; a file
        # without them is refused at the same point.
        if spine_column("person") not in households.columns("person"):
            raise KeyError(spine_column("person"))
        n_households = households.n_households
        position_by_id = pd.Series(
            np.arange(n_households), index=households.household_ids
        )
        household_weights = np.asarray(households.household_weights, dtype=np.float64)

        adapter = PolicyEngineUSEngine()
        per_spine: dict[str, dict[str, float]] = {}
        snap_units: list[pd.DataFrame] = []
        composition_units: list[pd.DataFrame] = []
        ssi_totals: dict = {}
        n_chunks = (n_households + args.hh_chunk - 1) // args.hh_chunk
        for chunk_index, low in enumerate(range(0, n_households, args.hh_chunk)):
            high = min(low + args.hh_chunk, n_households)
            sub_frame = households.select(np.arange(low, high, dtype=np.int64))
            values = adapter.materialize(
                sub_frame,
                [
                    "ssi",
                    *_QA_SNAP_VARIABLES,
                    *_QA_SNAP_COMPOSITION_VARIABLES,
                    "state_code_str",
                ],
                PERIOD,
            )
            ssi = np.asarray(values["ssi"], dtype=np.float64)
            snap_units.append(
                _qa_snap_eligible_units(
                    sub_frame,
                    values,
                    household_weights=household_weights,
                    position_by_id=position_by_id,
                )
            )
            composition_units.append(
                _qa_snap_composition_units(
                    sub_frame,
                    values,
                    household_weights=household_weights,
                    position_by_id=position_by_id,
                )
            )
            sub_person_household = sub_frame.table("person")[
                "person_household_id"
            ].to_numpy()
            sub_positions = position_by_id.reindex(sub_person_household).to_numpy()
            person_weight = household_weights[sub_positions.astype(np.int64)]
            _accumulate_qa_ssi(
                ssi_totals, sub_frame, values, person_weight=person_weight
            )
            sub_tags = sub_frame.table("person")[spine_column("person")].to_numpy()
            for spine in np.unique(sub_tags):
                spine_mask = sub_tags == spine
                entry = per_spine.setdefault(
                    str(spine),
                    {
                        "person_weight": 0.0,
                        "ssi_recipient_weight": 0.0,
                        "ssi_dollars": 0.0,
                    },
                )
                entry["person_weight"] += float(person_weight[spine_mask].sum())
                recipients = spine_mask & (ssi > 0)
                entry["ssi_recipient_weight"] += float(person_weight[recipients].sum())
                entry["ssi_dollars"] += float(
                    (ssi[recipients] * person_weight[recipients]).sum()
                )
            del sub_frame, values
            gc.collect()
            log(f"qa chunk {chunk_index + 1}/{n_chunks}")

    for entry in per_spine.values():
        entry["ssi_incidence"] = (
            entry["ssi_recipient_weight"] / entry["person_weight"]
            if entry["person_weight"]
            else 0.0
        )
    run_identity_sha256 = _run_identity_digest(identity)
    # microcosm#1712: the SNAP reports first, so spine_qa.json, written last,
    # records the bytes of each.
    composition = _qa_snap_composition(
        pd.concat(composition_units, ignore_index=True) if composition_units else None
    )
    del composition_units
    state_fit = _qa_snap_state_fit(
        _load_json(args.checkpoint_dir / "calibration_diagnostics.json"), composition
    )
    snap_reports: dict[str, str] = {}
    for name, report in (
        (QA_SNAP_COMPOSITION_FILENAME, composition),
        (QA_SNAP_STATE_FIT_FILENAME, state_fit),
    ):
        report.update(
            run_identity_sha256=run_identity_sha256, artifact_sha256=artifact_sha256
        )
        snap_reports[name] = _write_qa_report(args.checkpoint_dir / name, report)
    log(
        f"qa SNAP reports: composition {composition['status']}, state fit "
        f"{state_fit['status']}"
    )
    roles_path = args.checkpoint_dir / TARGET_ROLES_FILENAME
    roles = json.loads(roles_path.read_text()) if roles_path.exists() else []
    take_up = identity.get("acs_local_ssi_medicaid_take_up") or {}
    ssa_ssi = ssa_ssi_comparison(
        ssi_totals,
        ssa_rows=[
            row for row in roles if isinstance(row, dict) and row.get("family") == "ssa"
        ],
        bands=list((take_up.get("ssi") or {}).get("bands") or []),
    )
    payload = {
        "engine_versions": _stage_versions("qa"),
        "run_identity_sha256": run_identity_sha256,
        "period": PERIOD,
        "variable": "ssi",
        "artifact": str(Path(args.out_h5).resolve()),
        "artifact_sha256": artifact_sha256,
        "snap_reports": snap_reports,
        "plain_consumption": True,
        "per_spine": per_spine,
        "snap_december_eligible_snapshot": {
            "issue": "microcosm#1051 review",
            "not_fns_participation_rate": SNAP_DECEMBER_SNAPSHOT_NOT_FNS,
            "definition": (
                "SPM units with is_snap_eligible in December (PolicyEngine "
                "reads a monthly boolean at a year period as its last month) "
                "and the people in them. unit_* fields weight each unit by "
                "its household weight; person_* fields weight it by household "
                "weight times member count, so person_take_up_rate is "
                "eligible persons who take up over eligible persons. "
                "*_take_up_rate reads the stored takes_up_snap_if_eligible; "
                "*_receiving_rate counts a positive annual modeled snap, a "
                "different window from the December eligibility. Household "
                "types overlap; childless_adults have no children and no "
                "elderly or disabled member."
            ),
            **snap_december_eligible_snapshot(
                pd.concat(snap_units, ignore_index=True)
                if snap_units
                else pd.DataFrame(columns=list(_QA_SNAP_UNIT_COLUMNS))
            ),
        },
        "ssa_ssi_comparison": ssa_ssi,
        "note": (
            "microcosm#403 re-measure: per-spine SSI incidence and intensity, "
            "computed by loading the packaged artifact bytes PLAIN (no "
            "private projection or fill) — the probe doubles as the "
            "consumer-loadability proof. A December-eligible SNAP take-up "
            "snapshot (unit- and person-weighted; not the FNS fiscal-year "
            "participation rate) is reported alongside (microcosm#1051 "
            "review). Recorded as evidence, not gated."
        ),
    }
    (args.checkpoint_dir / "spine_qa.json").write_text(json.dumps(payload, indent=2))
    ratios = {
        measure: "n/a" if cell["ratio"] is None else f"{cell['ratio']:.4f}"
        for measure, cell in ssa_ssi["national"].items()
    }
    log(
        "qa SSI against SSA's state rows (model/SSA): recipients "
        f"{ratios['recipients']}, payments {ratios['payments']} "
        f"({ssa_ssi['ssa_state_rows']} SSA rows)"
    )
    log(
        f"qa stage complete: {json.dumps({k: round(v['ssi_incidence'], 4) for k, v in per_spine.items()})}"
    )


def _require_artifact_written_by(
    consumer_export: dict, code: dict, *, allow_dirty: bool
) -> bool:
    """Refuse to give a build an ID that names code other than its writer.

    The calibrate stage writes the published bytes and records its code in
    ``consumer_export.json``; the build's ID names the packaging code. They
    must be the same commit, so the build's ID names the code that produced
    the artifact. A checkpoint that records no writer is refused, not
    trusted. A writer record that does not say ``dirty: false`` counts as
    dirty, so it needs ``allow_dirty``.

    Returns whether the writer's tree counts as dirty, so the build can
    record it even when packaging runs from a clean tree.
    """

    written_by = consumer_export.get("code")
    commit = written_by.get("commit") if isinstance(written_by, dict) else None
    # A commit is a non-empty string; anything else names no code.
    if not isinstance(commit, str) or not commit:
        raise SystemExit(
            "consumer_export.json records no code identity for the calibrated "
            "H5, so the build's ID cannot be shown to name the code that wrote "
            "it. Re-run --stage calibrate (then qa and finalize) with the "
            "current tool."
        )
    # Full commits: the abbreviated sha's length depends on the checkout (a
    # shallow clone abbreviates shorter), so it cannot be compared.
    if written_by["commit"] != code["commit"]:
        raise SystemExit(
            f"The calibrated H5 was written by code {written_by['commit']}, but "
            f"packaging runs {code['commit']}, and the build's ID names the "
            "packaging code. Package with the code that wrote the artifact, or "
            "re-run --stage calibrate (then qa and finalize) with this code."
        )
    # Only a record that says its tree was clean reads as clean.
    writer_dirty = written_by.get("dirty") is not False
    if writer_dirty and not allow_dirty:
        raise SystemExit(
            "The calibrated H5 was written from a dirty tree, or its record "
            f"does not say the tree was clean (dirty={written_by.get('dirty')!r}); "
            "a build's ID names a committed code vintage. Re-run --stage "
            "calibrate from a clean tree, or pass --allow-dirty."
        )
    return writer_dirty


def _repo_code_identity(allow_dirty: bool) -> dict[str, object]:
    def _git(*parts: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), *parts], text=True
        ).strip()

    sha = _git("rev-parse", "--short", "HEAD")
    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    if dirty and not allow_dirty:
        raise SystemExit(
            "Repository tree is dirty; a packaged release id must name a "
            "committed code vintage. Commit first or pass --allow-dirty "
            "(the manifest will record dirty=true)."
        )
    return {
        "sha": sha,
        "commit": commit,
        "dirty": dirty,
        "branch": _git("branch", "--show-current"),
    }


def _require_unchanged_code(started: dict) -> None:
    """Refuse to write the calibrated artifact from a checkout that moved.

    ``consumer_export.json`` records the code identity the calibrate stage
    read when it started. A solve can run for hours, so just before calibrate
    writes the H5 the checkout must still be at that commit and in that dirty
    state; otherwise the record would name code other than the code that ran.
    The branch's name may change: it names no code.
    """

    now = _repo_code_identity(allow_dirty=True)
    if (now["commit"], now["dirty"]) != (started["commit"], started["dirty"]):
        raise SystemExit(
            "The checkout changed while calibrate ran: it started at "
            f"{started['commit']} (dirty={started['dirty']}) and is now at "
            f"{now['commit']} (dirty={now['dirty']}). Refusing to write the "
            "calibrated H5 and consumer_export.json, whose record would name "
            "code other than the code that ran. Re-run --stage calibrate from "
            "a checkout that does not change during the run."
        )


def _ess_concentration_limitation(diagnostics: dict) -> dict:
    """The lineage's weight-concentration entry, true to the solve it describes.

    Only the historical solve (no penalty, projection mass parametrization,
    every target weighted equally) keeps the reviewed entry. A summary from
    before the loss weights records no ``target_loss``, which reads as equal
    weights. Any other solve, including an unpenalized softmax one or any
    loss-weighted one, records its own settings instead: its concentration is
    measured, but whether it is acceptable is a separate review this register
    cannot claim.
    """

    ess = diagnostics.get("effective_sample_size")
    ess_fraction = diagnostics.get("ess_fraction", 0.0)
    households = diagnostics.get("households") or 0
    l2_lambda = float(diagnostics.get("l2_lambda") or 0.0)
    parametrization = diagnostics.get(
        "mass_parametrization", HISTORICAL_PENALTY["mass_parametrization"]
    )
    target_loss = diagnostics.get("target_loss")
    if (
        l2_lambda == 0.0
        and parametrization == HISTORICAL_PENALTY["mass_parametrization"]
        and target_loss is None
    ):
        return {
            "id": "low_effective_sample_size_lambda_zero",
            "status": "reviewed_concentration",
            "reason": (
                f"Kish ESS is {ess} = {ess_fraction:.2%} of {households} "
                "households under the hard 5x weight cap with l2_lambda=0 "
                "(kept for consistency with the certified default and the "
                "Build L doctrine; no new calibration knobs per "
                "microcosm#492)."
            ),
            "calibration_blocker": False,
        }
    return {
        "id": "effective_sample_size_under_nondefault_solve",
        "status": "recorded_concentration",
        "reason": (
            f"Kish ESS is {ess} = {ess_fraction:.2%} of {households} "
            f"households with max_weight_ratio="
            f"{diagnostics.get('max_weight_ratio')}, l2_lambda={l2_lambda:g}, "
            f"l2_basis="
            f"{diagnostics.get('l2_basis', HISTORICAL_PENALTY['l2_basis'])!r} and "
            f"mass_parametrization={parametrization!r}; chi-square distance "
            f"from the design weights {diagnostics.get('chi_square_distance')}"
            + (
                "; target loss weights "
                f"{target_loss.get('weighting')!r} under row mapping "
                f"{target_loss.get('row_mapping')!r} with family multipliers "
                f"{target_loss.get('family_multipliers') or {}}."
                if isinstance(target_loss, dict)
                else "; every target weighted equally."
            )
        ),
        "calibration_blocker": False,
    }


#: Donor builds verified free of the microcosm#1178 Social Security erasure, by
#: build ID (a tag donor's ``release_id``, a build-folder donor's ``build``).
#: Before microcosm#1186 (merged 980282520), the PUF-support finalizer replaced
#: CPS-reported Social Security with the PUF prediction, so a zero prediction
#: erased a CPS reporter's benefit; on the national default
#: populace-us-2024-spm-20260915 that erased 4,495 PUF-support records. The
#: fix runs where a national base is built. The ACS staging takes its donor
#: as a finished H5 and never re-runs it, so a release inherits whatever its
#: donor carries. Add a donor's build ID by hand, and only after
#: ``tools/check_us_donor_social_security.py`` passes on its published H5.
#: A pass shows that no CPS reporter is erased in any role. Once the factors
#: inferred from native reporters are divided out, each primary PUF copy's
#: components cover its reported amount within tolerance. A pass does not
#: show that #1186 ran, that tail copies keep their amounts, or that the
#: components match the CPS split. Until the donor is registered the release
#: discloses the inherited erasure. The tool needs an H5 that marks its
#: PUF-support rows. Other donors need other evidence. The national build at
#: 12693b9db (after #1186) was checked on 30 Nov 2026 by #1186's own measure,
#: build-wide since its H5 marks no PUF-support rows. Of its weighted people
#: aged 65 and over, 83.2% receive Social Security, against 77.9% CPS-reported
#: and 55.9% modelled among the erasing default's PUF-support records only.
#: The build-wide and PUF-support shares cover different records.
#:
#: The national built at 36d85b031 was checked on 17 Dec 2026 on its
#: PUF-support records: 86.4% of their weighted people aged 65 and over receive
#: Social Security, against 80.0% CPS-reported, and none of their 74,883 CPS
#: reporters lacks a Social Security component.
#: ``tools/check_us_donor_social_security.py`` passes on its H5.
DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE: frozenset[str] = frozenset(
    {
        "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z",
        "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z",
    }
)

#: The inherited limitations ``finalize_reviewed_limitations`` writes about
#: the donor. Each describes the Build O lineage (the certified Build O sparse
#: release and the enrichments built on it): its aged SSI take-up, its
#: miscellaneous income loss side, its tip-return count, its 57,240-household
#: selection and its Social Security erasure.
BUILD_O_LINEAGE_LIMITATIONS = (
    "ssi_aged_band_collapse_inherited",
    "miscellaneous_income_loss_side_donor_defect",
    "tips_return_count_carrier_deficit_inherited",
    "donor_sparse_selection_training_set",
    "social_security_cps_reporters_erased_inherited",
)
#: Donor builds outside the Build O lineage, each mapping the
#: :data:`BUILD_O_LINEAGE_LIMITATIONS` that a review of its own evidence found
#: to hold for it to the reason that evidence gives; finalize writes that reason
#: in place of the Build O text, and the other limitations leave its releases'
#: register (microcosm#1661).
#:
#: The national built at 12693b9db, reviewed on 30 Nov 2026: its weighted SSI
#: recipients aged 65 and over meet SSA's count (2,384,997 against 2,382,142),
#: it is a dense full-row donor (345,942 households) and its Social Security
#: is not erased (:data:`DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE`), so those
#: three limitations drop; the two below hold.
#:
#: The national built at 36d85b031, reviewed on 17 Dec 2026: its weighted SSI
#: recipients aged 65 and over meet SSA's count (2,384,096 against 2,382,142),
#: it is a dense full-row donor (345,942 households) and its Social Security is
#: not erased (:data:`DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE`), so those three
#: limitations drop; the two below hold.
REVIEWED_DONOR_LINEAGES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z": MappingProxyType(
            {
                "miscellaneous_income_loss_side_donor_defect": (
                    "The donor's miscellaneous_income loss side remains "
                    "distorted (microcosm#393, open): 1.60M weighted tax units "
                    "carry a net loss, 5.0 times SOI's 318,839 TY2023 loss "
                    "returns before aging, and the column nets -$8.85B. The QRF "
                    "transfer replicates the donor distribution onto the ACS "
                    "spine."
                ),
                "tips_return_count_carrier_deficit_inherited": (
                    "The donor under-carries tip-return counts: 1.38M weighted "
                    "tax units carry tips against SOI's 6.04M Form W-2 Box 7 "
                    "returns (-77.2%), while the tips amount is calibrated "
                    "($28.29B against $28.28B). Donor rows keep their tips, but "
                    "pooling and calibration change their weights. ACS tips come "
                    "from the SIPP in a step of their own (microcosm#1720), so "
                    "this count doesn't describe the whole file."
                ),
            }
        ),
        "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z": MappingProxyType(
            {
                "miscellaneous_income_loss_side_donor_defect": (
                    "The donor's miscellaneous_income loss side remains "
                    "distorted (microcosm#393, open): 1.43M weighted tax units "
                    "carry a net loss, 4.5 times SOI's 318,839 TY2023 loss "
                    "returns before aging, and the column nets $8.00B. The QRF "
                    "transfer replicates the donor distribution onto the ACS "
                    "spine."
                ),
                "tips_return_count_carrier_deficit_inherited": (
                    "The donor under-carries tip-return counts: 1.69M weighted "
                    "tax units carry tips against SOI's 6.04M Form W-2 Box 7 "
                    "returns (-72.1%), while the tips amount is calibrated "
                    "($34.27B against $34.29B). Donor rows keep their tips, but "
                    "pooling and calibration change their weights. ACS tips come "
                    "from the SIPP in a step of their own (microcosm#1720), so "
                    "this count doesn't describe the whole file."
                ),
            }
        ),
    }
)
#: A national build published into a build folder of these releases (since
#: microcosm#1570 and #1585 item 11) is not of the Build O lineage, so a
#: staging from one is refused until it has a :data:`REVIEWED_DONOR_LINEAGES`
#: entry.
_REVIEWED_LINEAGE_DONOR_RELEASES = frozenset(
    {US_NATIONAL_RELEASE_ID, US_EVIDENCE_RELEASE_ID}
)


def _require_reviewed_donor_lineage(staging_summary: dict) -> None:
    """Refuse a national donor whose inherited limitations nobody reviewed.

    A release's register says what its donor carries. Without this, a donor
    of another lineage would publish the Build O lineage's limitations as its
    own (microcosm#1661).
    """

    donor = (staging_summary.get("base") or {}).get("donor_release") or {}
    if donor.get("release") not in _REVIEWED_LINEAGE_DONOR_RELEASES:
        return
    build = _donor_build_id(donor)
    if build not in REVIEWED_DONOR_LINEAGES:
        raise SystemExit(
            f"The staging's donor is national build {build!r} of "
            f"{donor.get('release')!r}, which is not of the Build O lineage "
            "that the release's inherited limitations "
            f"({', '.join(BUILD_O_LINEAGE_LIMITATIONS)}) describe. Review each "
            "against the donor's own evidence and add the build to "
            "REVIEWED_DONOR_LINEAGES with those that hold (microcosm#1661)."
        )


def _donor_build_id(donor_release: dict) -> str | None:
    """The donor build's ID from either reference form (microcosm#1570).

    A donor that keeps only its tag is recorded with its ID as
    ``release_id``; a donor in a build folder with it as ``build``, beside
    its ``release``.
    """

    return donor_release.get("release_id") or donor_release.get("build")


def _withheld_partner_flag_limitation(staging_summary: dict) -> dict | None:
    """Disclose withheld unmarried-partner input when staged on a pre-#38 base."""

    orchestration = staging_summary.get("orchestration") or {}
    provenance = orchestration.get("provenance") or {}
    withheld = (
        staging_summary.get("withheld_native_inputs")
        or orchestration.get("withheld_native_inputs")
        or provenance.get("withheld_native_inputs")
        or {}
    )
    if (
        not isinstance(withheld, dict)
        or "is_unmarried_partner_of_household_head" not in withheld
    ):
        return None
    return {
        "id": "acs_unmarried_partner_flag_withheld",
        "status": "reviewed_inherited_absence",
        "issue": "microcosm#38",
        "column": "is_unmarried_partner_of_household_head",
        "affected_spines": ["asec_puf", "acs_2024_1yr"],
        "withheld_native_inputs": dict(withheld),
        "reason": (
            "The staging donor base lacked "
            "is_unmarried_partner_of_household_head (built before "
            "microcosm#38), so staging withheld the ACS native RELSHIPP 22/24 "
            "flag and left the column off both spines. Packaged simulations "
            "therefore evaluate at the engine default False across both "
            "spines, affecting spm_unit_head_spouse_earned_cap and other "
            "unmarried-partner head/spouse logic."
        ),
        "treatment": (
            "Recorded in us_source_coverage.json (withheld_native_inputs). "
            "Rebuild staging against a post-#38 donor base carrying Census "
            "PERRP to populate both spines."
        ),
        "calibration_blocker": False,
    }


def _social_security_erasure_limitation(donor_release: dict) -> dict | None:
    """The inherited microcosm#1178 erasure, unless the donor is verified free."""

    donor_build = _donor_build_id(donor_release)
    if donor_build in DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE:
        return None
    return {
        "id": "social_security_cps_reporters_erased_inherited",
        "status": "reviewed_inherited_defect",
        "issue": "microcosm#1178",
        "fixed_by": "microcosm#1186 (980282520), in the national base build",
        "donor_release": donor_build,
        "affected_spines": ["asec_puf", "acs_2024_1yr"],
        "reason": (
            "The donor was built before microcosm#1186, so its PUF-support "
            "records carry the microcosm#1178 erasure of CPS-reported Social "
            "Security: on the national default populace-us-2024-spm-20260915 "
            "(the parent of the reported-receipt donor, which keeps every "
            "existing field's bytes and adds three receipt columns), 4,495 "
            "PUF-support records lost "
            "their reported benefit, while no ASEC-arm record did. Donor rows "
            "enter this artifact as they are, and the ACS transfer learns the "
            "Social Security components from those donor rows, so ACS rows "
            "can inherit the distortion; its size on this artifact is not "
            "measured."
        ),
        "treatment": (
            "Refresh this artifact against the first national release built "
            "after microcosm#1186 (its refresh_recipe re-runs the chain with "
            "that release as the donor), then add the donor's build ID to "
            "DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE once its PUF-support CPS "
            "reporters are checked."
        ),
        "calibration_blocker": False,
    }


def _acs_wic_takeup_limitation(consumer_export: dict | None) -> dict | None:
    """The interim WIC take-up assumption for ACS people, when it was applied."""

    wic = ((consumer_export or {}).get("live_stored_inputs") or {}).get("wic") or {}
    assumed = wic.get("people_assumed_true")
    if not assumed:
        return None
    # A receipt written before the count existed states no count.
    allowed = wic.get("people_allowed_without_decision")
    of_allowed = "" if allowed is None else f", of {allowed} ACS-spine people"
    return {
        "id": "acs_wic_takeup_assumed_interim",
        "status": "reviewed_interim_assumption",
        "issue": "microcosm#1154",
        "affected_spines": ["acs_2024_1yr"],
        "column": wic.get("to"),
        "people_assumed_true": assumed,
        "reason": (
            "The staging builder generates no WIC take-up decision for ACS "
            "people, and the donor stores its decisions under the retired "
            f"input name {wic.get('from')!r}, which the installed "
            "policyengine-us ignores. The consumer artifact stores them as "
            f"{wic.get('to')!r}: every stored decision is kept, and every "
            f"person without one ({assumed}, all on the ACS spine{of_allowed}) "
            "is set to take WIC up when eligible. That is the engine's "
            "default and the assumption policyengine.py applies to the same "
            "cells today; it is a modelling assumption, not observed "
            "participation."
        ),
        "treatment": wic.get("flip_condition"),
        "calibration_blocker": False,
    }


def _cd_population_marginal_levels(materialize_rss: dict | None) -> tuple[str, str]:
    """How a run's district population marginals are levelled, from its receipt.

    Returns the opening and the closing sentence of the
    ``cd_population_marginal_vintage_2020`` limitation. The materialize
    receipt names the sources of the population rows. Since microcosm#2036 a
    district's row is the sum of its ACS age bands nested in its state's
    Census age groups (``district_source``). A receipt from before it names
    the PUMA ladder's district shares of the compile's Census estimate
    (decision 4 of microcosm#1760), and one from before the compile made the
    population rows names the PUMA ladder as the state source.
    """

    state_population = (materialize_rss or {}).get("state_population") or {}
    source = state_population.get("source")
    district_source = state_population.get("district_source")
    if (
        source is not None
        and source != LADDER_POPULATION_SOURCE
        and district_source is not None
        and LADDER_DISTRICT_SHARE_SOURCE not in district_source
    ):
        return (
            "Congressional-district population marginals are each "
            "119th-boundary district's ACS age bands, nested in its state's "
            f"Census age groups and summed ({district_source}; microcosm#2036), "
            "so a state's districts sum to its Census estimate. They carry the "
            "ACS sampling error, and a household's district within its PUMA "
            "still comes from 2020 Census geography.",
            "Boundaries are 2020-census-drawn.",
        )
    if source is not None and source != LADDER_POPULATION_SOURCE:
        return (
            "Congressional-district population marginals keep each "
            "119th-boundary district's 2020 Census share of its state's "
            "population from the PUMA ladder and scale it to the state's "
            f"Census estimate ({source}; microcosm#1760): a district's level "
            "moves with its state, but growth that differs across a state's "
            "districts since 2020 is not captured.",
            "Boundaries are 2020-census-drawn.",
        )
    return (
        "Congressional-district population marginals use "
        "119th-boundary / 2020-apportionment Census populations from "
        "the PUMA ladder; the build period is 2024.",
        "Boundaries are 2020-census-drawn (honest v1).",
    )


def _cd_population_marginal_limitation(materialize_rss: dict | None) -> dict:
    """How the run's district population marginals date, from its receipt."""

    levels, boundaries = _cd_population_marginal_levels(materialize_rss)
    return {
        "id": "cd_population_marginal_vintage_2020",
        "status": "reviewed_vintage",
        "reason": f"{levels} {boundaries}",
        "calibration_blocker": False,
    }


def finalize_reviewed_limitations(
    staging_summary: dict,
    diagnostics: dict,
    spine_qa: dict,
    *,
    consumer_export: dict | None = None,
    materialize_rss: dict | None = None,
) -> list[dict]:
    """The reviewed-limitations register for the buildo-acs-local lineage.

    Carries the staging summary's reviewed limitations (GQ housing universe,
    native source-universe blanks, sub-PUMA precision) and adds the
    lineage-level entries, id-deduped so re-running finalize never
    duplicates. ``materialize_rss`` (the materialize stage's receipt) says
    where the district population marginals' levels come from.
    """

    donor_release = (staging_summary.get("base") or {}).get("donor_release") or {}
    household_location = staging_household_location(staging_summary)
    limitations = list(staging_summary.get("reviewed_limitations", []))
    aged_ssi = (spine_qa or {}).get("per_spine", {})
    register = reviewed_fill_register_summary(load_reviewed_fill_consumer_register())
    limitations += [
        {
            "id": "ssi_aged_band_collapse_inherited",
            "status": "reviewed_inherited_defect",
            "reason": (
                "The donor lineage (base-O via the certified Build O sparse "
                "release) carries the microcosm#507 SSI aged-band take-up "
                "collapse: the 65+ one-shot Bernoulli seed at 8.4% collapses "
                "the aged SSI baseline to roughly 0.94M against SSA's 2.42M. "
                "The QRF transfer replicates donor SSI participation onto "
                "the ACS spine, so both spines of this artifact inherit the "
                "defect by construction."
            ),
            "treatment": (
                "microcosm#508 owns the fix; when the corrected base "
                "certifies, this artifact's refresh_recipe re-runs the "
                "chain against the new certified release in one command."
            ),
            "measured_spine_ssi": {
                spine: round(entry.get("ssi_incidence", 0.0), 5)
                for spine, entry in aged_ssi.items()
            },
            "calibration_blocker": False,
        },
        {
            "id": "miscellaneous_income_loss_side_donor_defect",
            "status": "reviewed_inherited_distortion",
            "column": "miscellaneous_income",
            "affected_spines": ["asec_puf", "acs_2024_1yr"],
            "reason": (
                "The donor pool's miscellaneous_income loss side remains "
                "distorted (microcosm#393, open at build time; roughly 4.6x "
                "SOI's loss-return prevalence measured in the Build J dense "
                "remedy experiments). The QRF transfer replicates the donor "
                "distribution onto the ACS spine."
            ),
            "treatment": (
                "Tracked via microcosm#393; propagates on re-transfer. ACS "
                "dependents aged 15 and over don't carry it: their amount is "
                "capped at their own other-income answer "
                "(acs_dependent_income_set_to_answers)."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "tips_return_count_carrier_deficit_inherited",
            "status": "reviewed_inherited_defect",
            "reason": (
                "The certified Build O sparse donor under-carries tip-return "
                "counts (-50.25% against its ledger target, recorded in its "
                "own release evidence). Donor rows keep their tips, but pooling "
                "and calibration change their weights. ACS tips come from the "
                "SIPP in a step of their own (microcosm#1720), so this count "
                "doesn't describe the whole file."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_take_up_engine_defaults",
            "status": "reviewed_known_gap",
            "affected_spines": ["acs_2024_1yr"],
            "reason": (
                "TANF take-up on ACS rows is seeded by the local runtime and "
                "gated by acs_local_take_up_signal (microcosm#1019), "
                "Medicare take-up is native ACS HINS3 and Head Start take-up "
                "a keyed draw at the donor spine's share among ages 3-5 "
                "(acs_engine_free_default_fills), SSI and Medicaid take-up "
                "are assigned after an engine pre-pass "
                "(acs_local_ssi_medicaid_take_up), ACA take-up with the "
                "Marketplace plan ratio after one more "
                f"(acs_local_aca_take_up, {ACS_LOCAL_ACA_TAKE_UP_ISSUE}), and "
                "SNAP take-up after one more by the fiscal lane's state stage, "
                "over the local runtime's first draw "
                f"(acs_local_snap_take_up, {ACS_LOCAL_SNAP_TAKE_UP_ISSUE}; its "
                "reporters are the native household FS anchor, "
                "acs_snap_receipt_anchor). EITC "
                "take-up is the take-up contract's seeded draw by number of "
                "qualifying children (microcosm#1675), and WIC take-up the "
                "national generator's draw, made in staging (microcosm#1154). "
                "The other runtime-owned takes_up_* flags (CHIP and the "
                "rest) are neither transferred nor seeded on ACS rows, so "
                "they ship at the engine default, universal take-up; "
                "the reviewed-fill consumer register records their known "
                "biases (acs_reviewed_default_fill_consumers). Early Head "
                "Start's flag is not stored either, and from policyengine-us "
                "2.239.23 a dataset without it pays no Early Head Start. The QA "
                "probe's SNAP take-up table is a December-eligible snapshot "
                "(unit- and person-weighted), informational and never "
                "graded; it is not the FNS fiscal-year participation rate, "
                "which is among eligible people over a federal fiscal year."
            ),
            "treatment": f"Tracked via {ACS_LOCAL_ACA_TAKE_UP_ISSUE}.",
            "calibration_blocker": False,
        },
        {
            "id": "acs_engine_free_default_fills",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": [column for _, column in ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS],
            "reason": (
                "Four inputs are filled on ACS rows without the engine "
                f"({ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE}) instead of taking their "
                "engine defaults; the first three bias SNAP. "
                "is_snap_abawd_discretionary_exempt "
                "mirrors the donor seeding: every person aged 18-64 draws "
                "against the snap_abawd_discretionary_exemption manifest rate "
                "(the statutory cap), keyed on acs_2024_1yr:SERIALNO:SPORDER. "
                "It is a cap-based proxy, not an observed exemption assignment: "
                "seeding all adults rather than covered individuals only, at "
                "the cap rather than actual state usage, makes it an "
                "upper-bound propensity, as on the donor. "
                "receives_housing_assistance copies the transferred "
                "takes_up_housing_assistance_if_eligible (equal on the donor by "
                "construction) and is False in TYPEHUGQ 2/3 group quarters, "
                "where staging also sets the transferred take-up flag False "
                "(microcosm#975; reviewed limitation acs_local_staged_inputs). "
                "takes_up_medicare_if_eligible is ACS HINS3 == 1 "
                "(coverage at interview), as the donor maps ASEC MCARE == 1; a "
                "blank or invalid HINS3 reads as not covered. "
                "takes_up_head_start_if_eligible is True for a person aged 3-5 "
                "whose stable draw, keyed on acs_2024_1yr:SERIALNO:SPORDER, "
                "falls below the donor spine's weighted take-up share at those "
                "ages, the output of the donor's measured SIPP model "
                "(sipp_head_start) at its population rate but without its "
                "household and earnings conditioning; it is False at every "
                "other age, as on the donor, and the engine applies Head Start "
                "eligibility. ACS VEH is not filled into household_vehicles_owned "
                "(microcosm#1064 review): it counts vehicles available, long-term "
                "leased and employer-provided ones included, while the donor's "
                "SIPP TVEH_NUM counts vehicles owned, so the receipt records it "
                "as availability only and both vehicle columns keep their "
                "default (acs_household_vehicle_value_default)."
            ),
            "treatment": (
                "Filled by the release tool before both reviewed-null fills, "
                "digested in run_identity.json and re-derived at export; gated "
                "by acs_local_take_up_signal (exempt share of ages 18-64 around "
                "the manifest rate, receipt equal to the transferred take-up, "
                "Medicare equal to HINS3 with a high share at 65+, no ACS "
                "owned vehicle count but the default, Head Start "
                "take-up only at ages 3-5 and within half to one and a half "
                "times the donor spine's share there). Blank and invalid HINS3 "
                "counts (unweighted, weighted and at 65+) are reported in the "
                "receipt and the gate detail, not graded."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_household_vehicle_value_default",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": [US_VEHICLES_OWNED_COLUMN, US_VEHICLES_VALUE_COLUMN],
            "reason": (
                "Both ACS vehicle columns stay at the reviewed engine default, "
                f"0, on ACS rows ({ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE}). The ACS "
                "asks how many vehicles a household keeps (VEH) but not what "
                f"they are worth, so {US_VEHICLES_VALUE_COLUMN} has no ACS "
                f"source. {US_VEHICLES_OWNED_COLUMN} is not taken from VEH "
                "either (microcosm#1064 review): VEH counts the vehicles kept "
                "at home and available to the household, long-term leased and "
                "employer-provided ones included, while the donor's SIPP "
                "TVEH_NUM and the engine count vehicles owned. policyengine-us "
                "2.145.3 reads the owned count on its own only in San "
                "Francisco CAAP's one-vehicle limit for a single person "
                "(ca_sf_caap_vehicle_eligible), Los Angeles General Relief's "
                "vehicle cap (la_general_relief_motor_vehicle_value_eligible) "
                "and lives_in_vehicle, which Los Angeles and Marin General "
                "Relief read, so VEH as the owned count would deny a single San "
                "Francisco applicant who leases two cars and owns none. Its "
                "other readers only scale exemptions of the value by the count "
                "or average the value over it, which the zero value leaves at "
                "zero. The engine has no vehicles-available input, so VEH is "
                "recorded in "
                "the take-up receipt as availability only. A zero count always "
                "passes the San Francisco CAAP and Los Angeles General Relief "
                "count caps, so they overstate eligibility for households that "
                "own more vehicles than the cap, the same direction as the zero "
                "value; lives_in_vehicle is never true on ACS rows, which only "
                "picks Los Angeles's value limit and Marin's vehicle exemption, "
                "both applied to the zero value. In policyengine-us 2.145.3 the "
                "value's only SNAP consumer is Texas's broad-based categorical "
                "eligibility asset test (meets_tanf_non_cash_asset_test), which "
                "counts vehicle value above $22,500 for the first vehicle and "
                "$8,700 for each other against a $5,000 limit; SNAP's own asset "
                "test reads no vehicle, and the count there only scales the "
                "per-vehicle exclusions, so a zero count is harmless for SNAP. "
                "The value also feeds the TANF resource tests of Texas, "
                "Washington, Montana, Tennessee, California and Wisconsin (TANF "
                "is SNAP unearned income), Illinois AABD, California CAPI and "
                "California county general assistance. A zero value counts no "
                "vehicle equity, so those tests pass more often on ACS rows "
                "than on donor rows, whose count and value are the SIPP model's "
                "(sipp_vehicles). Through Illinois AABD it also passes the asset "
                "test of Illinois's Medicaid buy-in for workers with "
                "disabilities (HBWD), so modeled Medicaid eligibility is "
                "overstated there and, because Medicaid eligibility bars the "
                "premium tax credit (pays_aca_premium), the PTC is understated: "
                "an otherwise eligible Illinois Marketplace adult it reaches "
                "loses the whole credit (microcosm#1071 review)."
            ),
            "treatment": (
                "Reviewed-null fill to 0 for both, recorded in the consumer fill "
                "manifest; their per-program notes are in the reviewed-fill "
                "consumer register (acs_reviewed_default_fill_consumers). "
                "acs_local_take_up_signal fails on an ACS owned count other "
                "than 0, and the take-up receipt keeps VEH as "
                f"availability (engine_free_fills.{ACS_VEHICLES_AVAILABLE_RECEIPT}: "
                "code counts, top-coded rows and the weighted share of housing "
                "units with a vehicle available). If the count-limited county "
                "programs or the Texas asset test matter, the follow-up is the "
                "donor stage's SIPP vehicle model run at staging on the ACS rows "
                "for the owned count and value, with VEH as a predictor rather "
                "than the count, after reviewing the available-to-owned "
                "crosswalk and the 6-or-more top code."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_immigration_status_method",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr", "asec_puf"],
            "columns": list(ACS_LOCAL_IMMIGRATION_COLUMNS),
            "reason": (
                "ACS rows run the ASEC immigration stage's cited residual "
                "method through a CPS-named view of native ACS fields "
                "(microcosm#1020): CIT for citizenship, the exact YOEP entry "
                "year for the PEINUSYR bins, POBP for nativity, and HINS3-7 / "
                "COW / ESR / MIL / SSP / SSIP / SCHG for the legal-status "
                "indicators. ACS coverage is at interview (CPS: any time last "
                "year), and the federal-pension, Social Security reason and "
                "housing-subsidy indicators have no ACS field, so the ACS "
                "residual (likely undocumented) pool can only be as large or "
                "larger than the ASEC method would find for the same people. "
                "The ACS rows target the Pew worker and Higher Ed student "
                "controls less the donor rows' pooled delivered counts, "
                "floored at zero, so the pooled file meets each control "
                "whenever the ACS rows have the capacity. "
                "ssn_card_type says what the tax rules need, on both spines: "
                "a person whose status allows work by itself, a green card "
                "holder among them, holds NON_CITIZEN_VALID_EAD, and "
                "immigration_status_str tells a green card from a work permit. "
                "The exception is people with a work permit who fit no other "
                "status: they also hold LEGAL_PERMANENT_RESIDENT, and no column "
                "tells them from green card holders. "
                "years_since_us_entry is an arrival-based status-duration "
                "proxy: the period minus the measured arrival year (age for "
                "the US-born). Known limitation: neither the ACS nor the "
                "ASEC donor records the date qualified status was granted, "
                "so the clock runs from arrival, while 8 U.S.C. 1613(a) "
                "starts it at entry with qualified status. It can clear the "
                "five-year bar early for people who adjusted status after "
                "arriving (arrival in 2014 and status in 2023 gives 10 "
                "modeled years in 2024, against one qualifying year; "
                "policyengine-us#9658). That affects the policyengine-us "
                "2.145.3 tests that read the clock. SNAP's qualified-alien "
                "waiting period, the federal Medicaid and CHIP "
                "immigration-status tests, Medicare Part B for permanent "
                "residents, Washington TANF, Missouri and New Hampshire SSP, "
                "Nevada LIHEAP and Utah HEAT read it against a bar, five years "
                "for SNAP and Medicaid, so the long clock can clear the bar "
                "early; Washington RCA reads it as a window that closes "
                "(years_since_us_entry < window_years), so the long clock can "
                "wrongly exclude a recently qualified person from RCA. The "
                "receipt "
                "reports the size of the affected group under each lag of "
                "one to ten, 15 and 20 years; the real-data check is "
                "microcosm#1093."
            ),
            "treatment": (
                "Gated by acs_local_immigration_signal; the staging summary's "
                "acs_local_immigration receipt records the mapping, the "
                "per-status control, donor delivered, residual, ACS assigned "
                "and pooled counts, the adjustment-lag sensitivity of the "
                "entry clock (affected bar-status weight and its cumulative "
                "share for lags of one to ten, 15 and 20 years, and the "
                "largest observed clock), and an assignment digest. "
                "Packaging refuses a "
                "receipt whose targets are not the donor residual or that "
                "doesn't show that every ssn_card_type follows the status."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_work_disability_inputs",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": list(ACS_LOCAL_DISABILITY_COLUMNS),
            "reason": (
                "ACS rows read is_disabled and is_blind from their own "
                "disability-difficulty items (microcosm#1021), not the ASEC "
                "transfer: is_disabled is any of DEAR/DEYE/DOUT/DPHY/DREM/DDRS "
                "== 1, or SSIP > 0 under age 65 (the ASEC eligibility-inputs "
                "definition), and is_blind is DEYE == 1. An item below its "
                "minimum question age (5 for DPHY/DREM/DDRS, 15 for DOUT) is "
                "blank and reads as no difficulty. Native ACS weeks_worked "
                "(WKWN, under the WKHP universe rules) is exported on ACS "
                "rows: on policyengine-us 2.145.3 it is an input "
                f"({WEEKS_WORKED_INPUT_CHANGE}). Its blank cells, persons "
                "under 16 among them, take the reviewed fill 0, the value the "
                "donor gives its own not-in-universe rows. is_veteran "
                "(ACS MIL == 2) is not exported because policyengine-us "
                "computes it from veterans_benefits for every year; "
                "is_incapable_of_self_care stays on the ASEC transfer."
            ),
            "treatment": (
                "Gated by acs_local_work_disability_signal at staging and "
                "finalize; the staging summary's acs_local_work_disability "
                "receipt records the definitions, item universes, SSI "
                "increment, zero transfer-imputed cells and the weeks-worked "
                "counts."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_local_income_transfer",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": list(ACS_LOCAL_INCOME_TRANSFER_COLUMNS),
            "reason": (
                "ACS rows get child support received and paid, workers' "
                "compensation, non-SSA disability benefits and 401(k)/403(b)/"
                "SEP/Keogh/Roth-IRA distributions from a separate local-lane "
                f"QRF pass ({ACS_LOCAL_INCOME_TRANSFER_ISSUE}), outside the "
                "shared declared transfer plan and its execution contract. "
                "The ACS asks none of them separately (OIP and RETP are "
                "combined amounts), so the pass fits on the donor's ASEC "
                "observation role, the measured CPS values, never the PUF "
                "clone role's CPS-trained predictions. It uses the existing "
                "transfer predictors plus two local-only predictor "
                "extensions of its own transfer call, which leave the shared "
                "execution contract and the shared transfer's draws "
                "unchanged: ACS OIP (times ADJINC) for the child support "
                "family only, against a donor analog of UC, workers' "
                "compensation, VA, child support, alimony, strike and other "
                "ASEC other income (ASEC FIN_VAL, contributions from outside "
                "the household, is not carried); and, for the "
                "work/disability and retirement-distribution families, an "
                "ACS-aligned RETP analog that adds the five account "
                "distributions and disability benefits to the shared pension "
                "and regular-IRA analog (survivor income and other-account "
                "distributions are not carried). OIP is withheld from "
                "workers' compensation pending review. The shared plan "
                "already transfers "
                + ", ".join(ACS_LOCAL_INCOME_SHARED_RETIREMENT_COMPONENTS)
                + ", so this pass transfers only the other account types and "
                "refuses any overlap with the shared plan. For retirement and "
                "disability amounts, dependents aged 15 and over keep their "
                "own answers' totals instead "
                "(acs_dependent_income_set_to_answers)."
            ),
            "treatment": (
                "Gated by acs_local_income_transfer_signal at staging and "
                "finalize (complete, non-negative amounts on both spines, "
                "ACS signal where the donor has recipients, a complete "
                "ASEC-channel receipt with the reviewed method, each "
                "predictor extension on exactly its own families, and ACS "
                "OIP and donor coverage); ACS/donor recipient-share and "
                "recipient-mean ratios outside the review band are "
                "reported, not failed."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_local_ssi_disability_criteria",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": [ACS_LOCAL_SSI_DISABILITY_COLUMN],
            "reason": (
                "ACS rows get meets_ssi_disability_criteria from the donor "
                "release's archived SIPP QRF (the same pinned full SIPP 2023 "
                "file, screens, predictors, weighted sample and fixed forest), "
                "run on a CPS-named view of each ACS person "
                f"({ACS_LOCAL_SSI_DISABILITY_ISSUE}). The six ACS difficulty "
                "items stand in for the ASEC PEDIS* items, and a blank below "
                "an item's minimum question age reads as no difficulty; age, "
                "sex, wages and marriage are native; interest, dividend and "
                "rental income and Social Security disability come from the "
                "shared transfer, liquid assets from the redraw that reads SNAP "
                "receipt, and disability benefits from the local income pass. "
                "Dependents aged 15 and over keep their own answers' totals for "
                "interest, dividends, rent and disability benefits "
                "(acs_dependent_income_set_to_answers). ACS persons under 65 "
                "who report SSI "
                "(SSIP) are anchored, and the draws are keyed on "
                "acs_2024_1yr:SERIALNO:SPORDER and the build seed. SSI take-up "
                "on ACS rows is then assigned against these criteria "
                "(acs_local_ssi_medicaid_take_up)."
            ),
            "treatment": (
                "Gated by acs_local_ssi_disability_signal at staging and "
                "finalize (a complete boolean on both spines, non-constant with "
                "a positive weighted share among ACS persons aged 18-64, and a "
                "receipt pinned to the SIPP file with no unfilled ACS row); the "
                "ACS/donor 18-64 share ratio outside the review band and "
                "under-65 SSI reporters without the criteria are reported, not "
                "failed. Packaging is blocked while any ACS person meets the "
                "criteria and the run records no SSI take-up handling for ACS "
                "rows (the SSI take-up release block); the recorded "
                "acs_local_ssi_medicaid_take_up assignment is that handling."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_local_ssi_medicaid_take_up",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": list(ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS),
            "reason": (
                "ACS rows get takes_up_ssi_if_eligible and "
                "takes_up_medicaid_if_eligible from the donor stages' own "
                "methods at materialize "
                f"({ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE}), after a "
                "household-batched engine pre-pass over the ACS households "
                "(December 2024 uncapped_ssi > 0 as the SSI candidates, then "
                "is_medicaid_eligible with the SSI flags assigned). Each "
                "target is the residual of the donor stage's count (the SSA "
                "federal-payment recipients by age band; the CMS December "
                "2024 state enrollment) after the donor rows' pooled "
                "recipients: the donor H5 was assigned against the full "
                "count and pool assembly scaled its weights by 1 - acs_share, "
                "so the stage measures the donor's contribution with the same "
                "two engine passes over the donor households (stored flag x "
                "candidacy or eligibility x pre-calibration person weight) "
                "and targets count minus contribution, floored at zero "
                "(microcosm#1060 review). SSI: ssi_reported (SSIP, asked from "
                "age 15) reporters always take up, as a floor even above the "
                "residual, and everyone else draws at the ssi_take_up band "
                "prior; where the ACS candidate capacity is below the "
                "residual every candidate takes up and the shortfall is "
                "recorded. The under-18 band draws but is fenced from "
                "grading, as on the donor. Medicaid: the medicaid_take_up "
                "manifest stage fills and greedily calibrates each state to "
                "its residual among eligible non-anchored persons. ACS HINS4 "
                "== 1 is the anchor, but HINS4 also covers CHIP and "
                "state-funded means-tested plans, so it is not forced "
                "wholesale: where a state's anchored eligible weight exceeds "
                "its residual, each HINS4 record there stays anchored with "
                "probability residual / anchored eligible weight on a keyed "
                "draw, and the state's excess is recorded. The treatment is "
                "state-level because the CMS counts carry no child/adult "
                "split; policyengine-us 2.145.3 keeps CHIP take-up separate "
                "and CHIP eligibility exclusive of Medicaid eligibility. "
                "From policyengine-us 2.180.7 (microcosm#1985) the adult "
                "group's child-coverage test (42 CFR 435.119(c)) counts a "
                "child's medicaid_enrolled, so is_medicaid_eligible reads the "
                "children's Medicaid take-up. The pre-pass reads a missing "
                "ACS cell at True, so the stage can assign take-up to a "
                "caretaker who is eligible there only through a child it "
                "then assigns none; where that child has no other listed "
                "coverage, the final pass finds the caretaker ineligible and "
                "the state delivers less than the residual the receipt "
                "records (unmeasured, microcosm#2035). "
                "Draws are keyed on acs_2024_1yr:SERIALNO:SPORDER and the "
                "build seed. The targets bind the pre-calibration frame; the "
                "release solve does not carry the SSA band counts."
            ),
            "treatment": (
                "Gated by acs_local_ssi_medicaid_take_up_signal at "
                "materialize and finalize: both flags complete and "
                "non-constant on both spines, every ACS SSIP reporter taking "
                "up and every HINS4 anchor outside the thinned states taking "
                "up, every band and state target equal to its count minus "
                "the donor contribution, the 18-64 and 65+ SSI bands within "
                "5% of their residuals wherever the prior was count-truthful "
                "(every candidate assigned where saturated), and the donor "
                "medicaid_take_up gate passing on the ACS state diagnostics "
                "at the residuals. The under-18 band, SSI bands the donor "
                "meets or whose anchors exceed the residual, saturated "
                "Medicaid states and every shortfall and excess are "
                "reported, not failed. The consumer export applies the "
                "recorded assignment and must reproduce its digest."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_dependent_income_set_to_answers",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": list(ACS_LOCAL_DEPENDENT_INCOME_COLUMNS),
            "reason": (
                "ACS dependents aged 15 and over report their own investment "
                "and retirement totals. R1 uses positive tax draws to split "
                "INTP and RETP. With no positive draw it assigns the answer "
                "to taxable interest or a taxable private pension by convention. "
                "An investment loss goes to rent. Adjusted OIP caps alimony "
                "and miscellaneous income because it also includes benefits "
                "and child support. SEMP already includes business and farm "
                "earnings. The ACS does not ask about capital gains, so "
                "dependents' capital gains are zero, including losses."
            ),
            "treatment": (
                "R1 clears additional business draws, tax items outside the "
                "survey and business flags. The acs_local_dependent_income_signal "
                "gate checks the answers and zeros before staging export."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_farm_rent_holders",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": ["farm_rent_income"],
            "reason": (
                "The ACS asks about interest, dividends and rent together, so "
                "nothing there says who has farm rent. The shared transfer draws "
                "it for each ACS person and can give it to more returns than the "
                "donor has. Staging takes it off ACS heads and spouses, one "
                "return at a time in a seeded order that doesn't look at the "
                "amounts, until gains and losses are each as common as on the "
                "donor's returns, by weight. Dependents keep theirs, which is "
                "part of their own investment answer "
                "(acs_dependent_income_set_to_answers)."
            ),
            "treatment": (
                "The acs_local_farm_rent_holders_signal gate counts the holders "
                "on both spines before staging export. The step sets how many "
                "returns hold farm rent before calibration, not its total, and no "
                "target names farm rent alone. A return that loses farm rent keeps "
                "farm_rent_income_would_be_qualified, which has no effect without "
                "an amount."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_spm_unit_adult_nonrelatives",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "reason": (
                "The ACS has no SPM unit id, so the loader makes each ACS "
                "housing unit one SPM unit. Staging "
                f"({ACS_LOCAL_SPM_UNIT_ISSUE}) gives every roommate or "
                "housemate (RELSHIPP 34) aged 15 or over an SPM unit of their "
                "own, per the Census SPM unit definition (related people, "
                "co-resident unrelated children cared for by the family, and "
                "cohabiting partners and their children). An other "
                "nonrelative (36) aged 15 or over gets their own unit unless "
                "the household has an unmarried partner (22 or 24) whose age "
                "differs from theirs by at least 15 years (the closest-aged "
                "partner, if several): the ACS records relationship to the "
                "householder only, so a partner's child or parent is coded "
                "36, and a generation's age gap makes a 36 plausibly one "
                "(microcosm#1061 review, C2). This generational rule is a "
                "documented proxy, not an exact SPM partition: the ACS codes "
                "relationship to Person 1 only, so code 36 cannot separate a "
                "partner's kin from an unrelated adult, and no fixed age "
                "threshold can. Known misclassifications: a 31-year-old "
                "partner's 17-year-old child coded 36 (a gap under 15) is "
                "wrongly split from the couple, and a 50-year-old unrelated "
                "lodger coded 36 living with a 25-year-old partner (a gap of "
                "15 or more) is wrongly kept with them; a partner's sibling "
                "or cousin near the partner's age is also split. The staging "
                "receipt counts the 36s on each side, and benefit "
                "sensitivity is measured in the first real build "
                "(microcosm#1093). A build with the split also changes the "
                "transfer's SPM-unit draws in households the split does not "
                "touch, because the QRF draws by row; there, SNAP after the "
                "receipt anchor is set from FS and does not change. RELSHIPP "
                "relates each person to the reference person only, so a "
                "couple or a parent and child among the nonrelatives is not "
                "identifiable: each mover is a one-person unit, and a 36 "
                "moved from a household that also holds a roommate, who may "
                "be the roommate's child, is counted in the staging receipt, "
                "with the unit-size sensitivity under the 34-only, "
                "34-and-every-36 and 34-and-36-with-partner-kin rules. A "
                "mover aged 15 to 17 heads their own unit and holds the SPM "
                "independence role, as an independent minor "
                "(docs/us-acs-spm-role.md). Census keeps a teen whose parent "
                "also lives in the household as a nonrelative in that "
                "parent's unit, as a child; RELSHIPP cannot link the two, so "
                "the staging receipt counts the movers aged 15 to 17 and, as "
                "an upper bound on such teens, those sharing a household with "
                "a 34 or 36 at least 15 years older. Nonrelatives under 15 "
                "stay in the reference person's unit, whose tax unit claims "
                "them. Unmarried partners (22, 24), foster children (35) and "
                "every relative stay with the reference person. Foster "
                "children stay at every age, although the Census SPM unit "
                "includes foster children only under 22 (SPM technical "
                "documentation, footnote 12), so a foster child aged 22 or "
                "over is kept in a unit Census would not count them in. New "
                "units take the "
                "household's tenure through SPM membership; the household's "
                "measured housing amounts stay on the reference person, and "
                "the transferred pre_subsidy_rent is a person-level fit. "
                "ACS families remain whole households. Related adults who "
                "buy and prepare food apart are not split: SNAP-unit "
                "construction is option 2 of the same issue."
            ),
            "treatment": (
                "Gated by acs_local_spm_unit_signal at staging and finalize: "
                "no ACS SPM unit holds a mover together with the reference "
                "person (a roommate aged 15 or over, or an other nonrelative "
                "aged 15 or over in a household with no unmarried partner or "
                "within 15 years of the closest partner's age), no other "
                "nonrelative aged 15 or over at least 15 years from the "
                "closest partner's age is outside the reference person's "
                "unit, the ACS partition is exactly the rule, ACS tax units "
                "nest in SPM units, and the staging receipt moved and kept as "
                "many people as the packaged ACS rows hold."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_local_aca_take_up",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": list(ACS_LOCAL_ACA_TAKE_UP_COLUMNS),
            "reason": (
                "ACS tax units get the seven ACA inputs of the fiscal lane's "
                "own aca_marketplace_inputs manifest stage "
                "(takes_up_aca_if_eligible, "
                "takes_up_unsubsidized_aca_marketplace, "
                "selected_marketplace_plan_benchmark_ratio and the four "
                "Option E1 price-response inputs of policyengine-us 2.180.7, "
                "microcosm#1985) from that stage, run whole on them at "
                f"materialize ({ACS_LOCAL_ACA_TAKE_UP_ISSUE}), after one more "
                "household-batched engine pre-pass over the donor households "
                "and then the ACS households, with the ACS rows' SSI take-up "
                "assigned: Medicaid eligibility bars the credit and reads SSI "
                "receipt. Each state target is the residual of the stage's "
                "counts (the CMS 2024 APTC recipients, and the CMS 2024 OEP "
                "unsubsidized plan selections, QHP minus APTC, which the "
                "registry lacks and the stage reads from the manifest step's "
                "pinned asset, as its handler would) after the donor rows' "
                "contribution on the pooled weights, floored at zero. As on "
                "the donor since microcosm#1905 (decision d3800), each "
                "unit's keyed draw is divided by the propensity of its state "
                "and CMS 2024 OEP FPL band (from its aca_magi_fraction), "
                "computed against the residual after the kept anchors, so "
                "the takers follow the state's FPL-band mix, and the CMS "
                "APTC recipient residual binds; the stage reads no IRS SOI "
                "premium tax credit table. The CMS 2024 rows supersede the "
                "state SOI premium tax credit returns and amounts (TY2022), "
                "as in the national build. With the aca family, in the "
                "default --families since microcosm#1994, R2's solve fits "
                "the same CMS 2024 APTC recipient rows, so it targets each "
                "state's count also where the stage's pooled total misses "
                "it (a shortfall, an excess, or a thinned state's draw); a "
                "run without it fits no state ACA row, and the weights can "
                "move the takers away from those counts. The registry has "
                "no unsubsidized row, so the solve fits none, and the "
                "weights can move the unsubsidized takers away from the "
                "stage's count. Each take-up flag's anchor "
                "is the manifest stage's own column, which staging writes on "
                "ACS persons from the PUMS subsidy item HIMRKS: "
                "reported_has_subsidized_marketplace_health_coverage_at_interview "
                "for subsidized take-up and "
                "reported_has_unsubsidized_marketplace_health_coverage_at_interview "
                "for unsubsidized take-up (ruled 10 Dec 2026); each reads "
                "False where absent, the fiscal lane's rule. Where a state's "
                "anchors weigh more than their residual in the table their "
                "calibration binds to, each stays anchored with probability "
                "residual / anchored weight on its own keyed draw "
                "(acs_local_aca_subsidized_anchor_keep and "
                "acs_local_aca_unsubsidized_anchor_keep), the Medicaid stage's "
                "HINS4 rule in the shared microcosm.build.anchor_thinning; a "
                "unit not kept is an ordinary non-anchor. The draw meets the "
                "residual in expectation only, and the kept anchors' excess "
                "over each table is recorded. Unsubsidized take-up binds to "
                "its residual among the units with Marketplace enrollees and "
                "no credit. The derivation then sets take-up True for every "
                "unsubsidized buyer, so full-price enrollment reaches the "
                "engine, and places each unit's draw below its reference "
                "take-up probability exactly when it takes up: the staged ACS "
                "units' weighted take-up rate in its state and CMS FPL band "
                "(the derivation's rule over the rows it runs on), so the "
                "baseline keeps the assigned flags and a reform's net premium "
                "moves them, as on the donor. A unit with a stored take-up "
                "flag keeps the static price-response inputs (a draw of -1.0), "
                "so its flag stands. "
                "The plan ratio is (premium + credit) / SLCSP for takers, "
                "clipped to 0.5-1.5, and 1.0 otherwise; the feed carries no "
                "bronze count, so the ratio is not calibrated, as on the "
                "donor. Draws are keyed on acs_2024_1yr:SERIALNO and the "
                "unit's lowest SPORDER, with the build seed. The eligible pool "
                "reads the employer coverage staging writes from ACS HINS1 "
                "and the direct-purchase flags it bounds with HINS2 (reviewed "
                "limitation acs_local_staged_inputs), and the targets bind "
                "the pre-calibration frame. The SSI and Medicaid pre-pass and "
                "this stage's own pre-pass both read the ACS cells at their "
                "engine defaults (take-up True, no price response) before the "
                "stage assigns them, while the final pass reads the assigned "
                "inputs; from policyengine-us 2.180.7 Medicaid's "
                "adult-group child-coverage test reads takes_up_aca_if_eligible, "
                "so a parent whose child has no listed coverage and counts "
                "only through modeled Marketplace enrollment "
                "(is_aca_marketplace_enrollee with the tax unit's take-up "
                "flag) can count as adult-group eligible in the pre-pass but "
                "not in the final pass (unmeasured)."
            ),
            "treatment": (
                "Graded by acs_local_aca_take_up_signal at materialize, "
                "report-only: the grade and its diagnostic gate battery entry "
                "(us_local_aca_take_up_materialize) are recorded and "
                "materialize never stops on them. The receipt records each "
                "table's state residuals, ACS capacity and delivery, every "
                "shortfall and donor excess, each state's anchored weight, "
                "keep probability and thinned rows for each set of anchors, "
                "the share of ACS takers and of unsubsidized buyers that are "
                "anchors, the derived and static price-response rows and "
                "whether each derived draw reproduces its flag (graded), the "
                "people per taker unit of each set of rows (microcosm#168) and "
                "the ACS takers' FPL-band mix against the CMS 2024 OEP shares "
                "(microcosm#232). A thinned state is "
                "reported, not graded against the tolerance. The consumer "
                "export applies the recorded "
                "assignment and must reproduce its digest."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_local_snap_take_up",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": [ACS_LOCAL_SNAP_TAKE_UP_COLUMN],
            "reason": (
                "ACS SPM units get takes_up_snap_if_eligible from the fiscal "
                "lane's own snap_state_take_up stage, run on them at "
                f"materialize ({ACS_LOCAL_SNAP_TAKE_UP_ISSUE} part B) after one "
                "more household-batched engine pre-pass over the donor "
                "households and then the ACS households, with the ACS rows' "
                "SSI, Medicaid and ACA take-up assigned. The engine-free "
                "stage's national-rate draw (acs_local_take_up_signal) is the "
                "flag's first value only, an input of that pre-pass; this "
                "stage owns the final value on every ACS SPM unit. A unit is "
                "in the domain when its share of 2024's twelve months with "
                "snap_if_takes_up > 0 is positive, and counts by its weight "
                "times that share, as on the donor (microcosm#1713). Each "
                "state target is FNS's FY2024 average-monthly households (the "
                "usda_snap rows the release calibrates to) minus the donor "
                "rows' pooled take-up (stored flag x month share on the donor "
                "households x pre-calibration SPM-unit weight), floored at "
                "zero: the donor H5 was assigned against the full count and "
                "pool assembly scaled its weights by 1 - acs_share. A "
                "receives_snap reporter (the native household FS anchor, "
                "acs_snap_receipt_anchor) always takes up, as a floor even "
                "above the residual. Every other unit draws at the state's "
                "rate (a unit outside the domain keeps that draw, as on the "
                "donor), its draw divided by the fill propensity the donor "
                "release measured for the unit's income over its poverty "
                "threshold and its household's bank, stock and bond assets "
                "(the assets alone for a donor built before the joint "
                "table; the fill_propensity record of "
                "the donor's us_snap_state_take_up.json, read through "
                "--donor-snap-take-up and recorded by sha256), and the "
                "manifest's greedy calibration meets the residual among the "
                "non-anchored units in the domain; where the residual is at or "
                "above the "
                "state's ACS domain households, every unit in the domain "
                "takes up (saturated, recorded). Draws are keyed on "
                "acs_2024_1yr:SERIALNO and the unit's lowest SPORDER, with "
                "the build seed, so each of several SPM units in a housing "
                "unit draws on its own key and no draw moves with the pool's "
                "ids. The targets bind the pre-calibration frame."
            ),
            "treatment": (
                "Gated by acs_local_snap_take_up_signal at materialize "
                "(us_local_snap_take_up_materialize, which stops the stage): "
                "the ACS flags complete and equal to the recorded assignment, "
                "every ACS receives_snap reporter taking up, every state "
                "target equal to its FNS count minus the donor part, floored "
                "at zero, and the donor snap_state_take_up gate passing on "
                "the ACS state diagnostics at the residuals. The receipt "
                "records each state's FNS count, donor part, residual, ACS "
                "domain and anchored households, assigned households, "
                "saturation, anchored and filled units and take-up share in "
                "the domain, how many ACS units moved from the engine-free "
                "draw, and the weighted share of ACS units taking up against "
                "the band finalize's us_local_take_up gate grades. The "
                "consumer export applies the recorded assignment and must "
                "reproduce its digest."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_snap_receipt_anchor",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": ["receives_snap", "receives_tanf"],
            "reason": (
                "receives_snap on ACS rows is anchored by native household FS "
                "(anyone in the household received SNAP in the past 12 "
                "months), not left to the QRF transfer, whose predictors carry "
                f"no receipt signal ({ACS_LOCAL_RECEIPT_ANCHOR_ISSUE}). FS "
                "names the housing unit, not the SNAP household, so FS == 1 "
                "is a constraint that at least one SPM unit of the housing "
                "unit received SNAP (microcosm#1062 review): the only SPM "
                "unit of a single-unit housing unit is True. The ACS loader "
                "makes each ACS housing unit one SPM unit, and staging then "
                "gives every roommate or housemate (RELSHIPP 34) aged 15+ a "
                "unit of their own, and an other nonrelative (36) one too "
                "unless an unmarried partner is present and the two are at "
                "least 15 years apart (microcosm#1023, microcosm#1061). Where "
                "that puts several SPM units in a housing unit, each unit "
                "keeps its transferred QRF value, which is conditioned on the "
                "unit's own size, ages, income and tenure, and the reference "
                "person's unit is set True when the QRF names none, so a "
                "roommate who buys and prepares food apart, a SNAP household "
                "of their own (7 U.S.C. 2012(m)(1)), is not forced to report "
                "the family's receipt. Known limitation: a 36 the split keeps "
                "with an unmarried partner still shares the reference "
                "person's unit, which is right for a partner's child or "
                "parent and wrong for an unrelated lodger, whose income and "
                "size then enter the recipient's SNAP test when FS == 1. "
                "microcosm#1353 would replace that age-gap rule for code-36 "
                "adults in partner households with an ASEC-estimated "
                "probability. The size of the remaining error is unmeasured; "
                "microcosm#1093 lists it. Census "
                "prorates a household SNAP amount to every SPM unit (the "
                "donor's SPM_SNAPSUB > 0) to measure poverty resources, which "
                "does not establish that every unit enrolled. FS == 2 marks "
                "none; group quarters, outside the FS universe, are False. FS "
                "under-reports administrative SNAP, so the anchor is a floor: "
                "the ACS rows' SNAP take-up stage (acs_local_snap_take_up, "
                "microcosm#1712 part B) fills it to what the donor rows leave "
                "of each state's FNS households. "
                "receives_tanf keeps its QRF transfer: ACS PAP covers TANF and "
                "general assistance together, and PAP > 0 is not TANF receipt "
                "(microcosm#591); PAP is loaded and its overlap with the "
                "transferred receives_tanf is recorded, not applied, and the "
                "SNAP x TANF cross-tab of ACS units before and after the "
                "override is recorded beside the donor spine's."
            ),
            "treatment": (
                "Applied at staging after the transfer, whose declared plan "
                "is unchanged, and before pooling, so donor rows keep their "
                "ASEC receipt. Gated by acs_local_receipt_anchor_signal at "
                "staging and finalize: no unit of an FS == 2 housing unit or "
                "of group quarters reports SNAP, the only SPM unit of an FS "
                "== 1 housing unit does, every FS == 1 housing unit with "
                "several SPM units has at least one reporting unit, every ACS "
                "housing unit carries FS 1 or 2, and the staging receipt "
                "counts the households, units, anchors, non-reference "
                "reporters, resolution paths and PAP recipients the packaged "
                "ACS rows hold. The "
                "weighted FS == 1 share of ACS housing units is reported "
                "against the 2023 ACS figure (12.2%), not graded."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_local_staged_inputs",
            "status": "reviewed_modeling_decision",
            "affected_spines": ["acs_2024_1yr"],
            "columns": [
                *ACS_LOCAL_STATUS_INPUTS_COLUMNS,
                *ACS_LOCAL_SE_HEALTH_PREMIUM_COLUMNS,
                *ACS_LOCAL_WEEKS_DEFERRALS_COLUMNS,
                ACS_LOCAL_VOLUNTARY_FILING_COLUMN,
                "takes_up_housing_assistance_if_eligible",
                *ACS_LOCAL_COVERAGE_ANCHOR_COLUMNS,
                *ACS_LOCAL_TIPS_COLUMNS,
                *ACS_LOCAL_OVERTIME_COLUMNS,
                *ACS_LOCAL_AUTO_LOANS_COLUMNS,
            ],
            "reason": (
                "Staging writes these inputs on ACS rows from ACS items or the "
                "donor's own rules instead of leaving the engine default "
                f"({ACS_LOCAL_STATUS_INPUTS_ISSUE}). is_separated and "
                "is_surviving_spouse follow the donor's relationship_inputs "
                "rule on the ACS rows' A_MARITL (ACS MAR 4, separated, and MAR "
                "2, widowed; as on the donor, widowed is wider than the "
                "surviving-spouse tax status). policyengine-us's "
                "surviving_spouse_eligible does not check that the spouse died "
                "in one of the two prior tax years (IRC section 2(a)), so on "
                "both spines every widowed, unmarried tax unit head with a "
                "child dependent files as a surviving spouse, with the joint "
                "brackets and standard deduction, not as a head of household. "
                "policyengine-us#10059 tracks the missing window: the engine "
                "has no input for when the spouse died. On ACS rows, MARHW "
                "(widowed in the past 12 months) could feed one, though it "
                "overlaps the window only in part. "
                "is_military is ACS MIL == 1, now "
                "on active duty, and MIL's blank under 17 reads False; the "
                "donor reads a military occupation (POCCU2 52), which on ACS "
                "rows would also mark a veteran whose last job was military. "
                "has_never_worked, is_computer_scientist, is_farmer_fisher and "
                "is_executive_administrative_professional follow the donor's "
                "org_wages rule on the native detailed_occupation_recode. "
                "is_self_employed and health_insurance_premiums come from the "
                "donor's own attribution (attribute_us_se_health_premiums), run "
                "on the ACS rows after the shared transfer: the flag marks "
                "positive Schedule C income (SEMP plus the transferred SSTB "
                "leaf), not ACS COW 6 or 7, and the premium is the transferred "
                "non-Part-B premium of a flagged person under 65 with no Social "
                "Security disability and no employer coverage. The ACS rows' "
                "MAGI is then final before materialize assigns Medicaid take-up; "
                "the national build applies the attribution in another order "
                "(microcosm#1689). weeks_unemployed and the traditional and "
                "Roth 401(k) and Roth IRA deferrals come from a separate local "
                "QRF pass on the donor's ASEC observation role (measured "
                "LKWEEKS, and RETCB_VAL split by the archived shares), run after "
                "the shared transfer so the weeks read its "
                "unemployment_compensation, with the donor's own "
                "post-processing: weeks 0 without UC, 401(k) deferrals 0 "
                "without wages. The shared plan keeps the traditional IRA and "
                "self-employed pension leaves. The deferrals lower the ACS rows' "
                "AGI. would_file_taxes_voluntarily (tax unit) comes from the "
                "donor release's own SIPP model (voluntary_filing: the weighted "
                "QRF on the pinned full SIPP 2023 file's December filing "
                "answers), run on the ACS tax units with tax-unit wages, the "
                "head's age and sex, JOINT filing status and the household's "
                "persons under 18 as predictors; it reads the file staging "
                "already verifies for the SSI disability model. Last, staging "
                "sets the transferred takes_up_housing_assistance_if_eligible "
                "False on every group-quarters SPM unit (TYPEHUGQ 2/3), which "
                "has no housing unit (microcosm#975): a lane-own step after "
                "the shared transfer, whose plan is unchanged, rather than the "
                "structural policy inside the shared transfer that "
                "microcosm#975 proposed. has_esi is ACS HINS1 == 1 (employer "
                "or union coverage, current or former, own or a family "
                "member's, at interview; the donor reads ASEC NOW_GRP), written "
                "over the shared transfer's draw after every transfer, so no "
                "other draw moves, and before the self-employed premium "
                "attribution reads it. HINS2 (any direct purchase) sets both "
                "direct-purchase flags False where it is 2; where it is 1 the "
                "draws stand unless both are False, and then one keyed draw "
                "picks the type at the donor ASEC role's shares among direct "
                "purchasers by age band, except that HIMRKS (Subsidized "
                "Marketplace Coverage) code 1, direct purchase with a premium "
                "subsidy, sets the Marketplace flag True (ruled 25 Nov 2026). "
                "Staging also writes the ACA stage's anchor columns on ACS "
                "rows: reported_has_subsidized_marketplace_health_coverage_at_"
                "interview, True where HINS2 is 1 and HIMRKS is 1 (ruled 25 "
                "Nov 2026), and reported_has_unsubsidized_marketplace_health_"
                "coverage_at_interview, True where HINS2 is 1, HIMRKS is 2 "
                "(direct purchase without a subsidy) and the Marketplace flag "
                "above is True (ruled 10 Dec 2026), Census-allocated values "
                "included. Donor rows are not written, so they carry both "
                "columns missing, although the donor release derives its own "
                "anchors from ASEC NOW_MRKS and, since microcosm#1985, "
                "NOW_MRKUN; this lane's ACA stage reads them on ACS rows "
                "only. "
                "The inputs of the tip, overtime and car-loan interest "
                f"deductions (tax years 2025 to 2028; {ACS_LOCAL_TIPS_ISSUE}) "
                "come from the donor release's own functions, run unchanged "
                "on the ACS-only frame after every other staging step and "
                "before pooling, on their pinned donor files: tip_income and "
                "treasury_tipped_occupation_code from impute_us_sipp_tips "
                "(SIPP 2023 tip extract); hourly_wage, is_paid_hourly, "
                "is_union_member_or_covered, cps_race and is_hispanic from "
                "impute_us_org_wages (2024 CPS ORG), and fsla_overtime_premium "
                "from derive_flsa_overtime_premium; auto_loan_balance and "
                "auto_loan_interest (household) from impute_us_scf_auto_loans "
                "(SCF 2022), and qualified_passenger_vehicle_loan_interest "
                "from qualified_auto_loan_interest_proxy. The models' "
                "CPS-named predictors come from the ACS rows' own items "
                "through the release predictor crosswalk, for the model call "
                "only: PEIOOCC, POCCU2, WEIND, WEMIND and WKSWORK from OCCP, "
                "INDP and WKWN, and PRDTRACE and PRDTHSP from RAC1P and HISP. "
                "impute_us_org_wages carries those two into cps_race and "
                "is_hispanic, so policyengine-us's race splits ACS people into "
                "White, Black, Hispanic and Other. policyengine-us reads "
                "cps_race and is_hispanic only in race, and no tax or benefit "
                "formula reads race. cps_race holds the crosswalk's bins on ACS "
                "rows (1 White, 2 Black, 4 Asian, 3 every other race, two or "
                "more races included) and CPS PRDTRACE's detailed codes on "
                "donor rows, where 3 is American Indian or Alaska Native alone; "
                "race reads only codes 1 and 2, so it means the same on both "
                "spines. "
                "The overtime premium reads WAGP, WKHP, WKWN, the shared "
                "transfer's reference-week hours, the drawn is_paid_hourly and "
                "the exemption flags above, so is_military is ACS MIL == 1 "
                "there, where the donor reads POCCU2 52. tip_income is the "
                "tipped part of wages, which ACS WAGP already includes. "
                "policyengine-us's Florida School Readiness income counts "
                "employment_income and tip_income from October 2025, so it "
                "counts tips twice on ACS rows, as it does on donor rows (ASEC "
                "wages include tips too): School Readiness eligibility and "
                "benefits are understated for Florida families with tips from "
                "October 2025 (known bias, understates; the reviewed default 0 "
                "avoided it on ACS rows only). The qualified car-loan interest "
                "is the drawn interest times one share, 6 million qualifying "
                "loans a year over the weighted households with positive "
                "interest (capped at 1), computed on the ACS rows' own design "
                "weights before pooling, while donor rows keep the donor "
                "release's own share; the receipt records both. "
                "Group-quarters households draw car loans as any other "
                "household does. The three federal deductions start in tax "
                "year 2025."
            ),
            "treatment": (
                "Written at staging only in missing ACS cells, except the "
                "group-quarters housing take-up flag and the three coverage "
                "flags, which override the shared transfer's draws; donor rows "
                "keep the donor release's values. The staging summary's "
                "receipts record each rule, its "
                "source columns and the filled and true rows "
                "(acs_local_status_inputs: also the agreement of is_military "
                "with POCCU2 52 and ESR 4 or 5; acs_local_se_health_premiums: "
                "also the premiums the Medicare proxy and employer coverage "
                "withheld, and the agreement of the flag with COW 6 or 7; "
                "acs_local_weeks_deferrals: the donor's ASEC coverage and the "
                "post-processing counts; acs_local_voluntary_filing: the SIPP "
                "identity and the ACS and donor true shares; "
                "acs_local_group_quarters_housing: the units turned False by "
                "TYPEHUGQ; acs_local_coverage_anchors: the agreement of each "
                "native value with the draw it replaces and the donor's type "
                "shares; acs_local_tips, acs_local_overtime and "
                "acs_local_auto_loans: the donor files' identities, the blanks "
                "read as 0, the weighted incidences and totals and the "
                "donor's own summary, with the staged exemption flags' "
                "agreement with the donor's occupation rule and the "
                "thresholds for overtime, and the share's basis and the donor "
                "release's share for car loans). Recorded, not graded. A null "
                "in any column that "
                "replaced an engine default stops materialize "
                "(NEVER_DEFAULT_FILLED), so a staging run from before them is "
                "refused there."
            ),
            "calibration_blocker": False,
        },
        {
            "id": "acs_reviewed_default_fill_consumers",
            "status": "reviewed_modeling_decision",
            "register": register["register"],
            "register_sha256": register["sha256"],
            "reason": (
                "The engine inputs the lane still fills with their "
                f"policyengine-us defaults are listed in {register['register']} "
                f"({register['entries']} entries, reviewed against "
                "policyengine-us "
                f"{register['reviewed_against']['policyengine_us']}; "
                f"{ACS_LOCAL_REVIEWED_FILL_CONSUMERS_ISSUE}), each with the "
                "means-tested programs that read it in the engine's static "
                "dependency graph and, for every one of them, a note that the "
                "default is harmless there (and why) or biases it in a stated "
                "direction. Known biases: "
                + "; ".join(
                    f"{column} ({', '.join(programs)})"
                    for column, programs in register["known_bias"].items()
                )
                + "."
            ),
            "treatment": (
                "Gated by acs_local_reviewed_fill_consumers at finalize and "
                "package: a fill either engine pass applied without an entry, "
                "an entry whose fill value or spines differ from the fill "
                "manifests, a declared consumer without a note, a Medicaid, "
                "CHIP, SSI or TANF known bias that leaves the PTC or SNAP "
                "harmless, and a policyengine-us other than the one the "
                "register was reviewed against fail; an entry the release did "
                "not use is reported. The engine-tier test recomputes every "
                "entry's consumers from the installed engine."
            ),
            "known_bias": register["known_bias"],
            "calibration_blocker": False,
        },
        (
            _block_v1_cd_population_limitation(
                household_location, materialize_rss=materialize_rss
            )
            if household_location is not None
            else _cd_population_marginal_limitation(materialize_rss)
        ),
        _ess_concentration_limitation(diagnostics),
        {
            "id": "donor_sparse_selection_training_set",
            "status": "reviewed_construction",
            "reason": (
                "The QRF transfer donor is the certified Build O sparse "
                "release "
                f"({_donor_build_id(donor_release) or 'unknown donor id'}): "
                "the 57,240-household certified selection rather than a "
                "dense full-row donor (buildl trained on the June dense "
                "artifact). The conditioning set is thinner; per-fit donor "
                "row counts are recorded in the staging provenance."
            ),
            "calibration_blocker": False,
        },
        (
            _block_v1_sub_puma_column_limitation(household_location)
            if household_location is not None
            else {
                "id": "mixed_sub_puma_column_coverage",
                "status": "reviewed_construction",
                "columns": [
                    "block_geoid",
                    "tract_geoid",
                    "cbsa_code",
                    "place_fips",
                    "sldl",
                    "sldu",
                ],
                "reason": (
                    "Donor rows keep their certified block-ladder geography "
                    "columns; ACS rows carry no sub-PUMA geography, so these "
                    "columns are donor-spine-only. Consumers filtering on them "
                    "must scope to the asec_puf spine."
                ),
                "calibration_blocker": False,
            }
        ),
    ]
    social_security = _social_security_erasure_limitation(donor_release)
    if social_security is not None:
        limitations.append(social_security)
    acs_wic = _acs_wic_takeup_limitation(consumer_export)
    if acs_wic is not None:
        limitations.append(acs_wic)
    withheld_partner = _withheld_partner_flag_limitation(staging_summary)
    if withheld_partner is not None:
        limitations.append(withheld_partner)
    # A donor outside the Build O lineage keeps only the inherited
    # limitations its review found to hold, each with the reason its own
    # evidence gives rather than the Build O text (microcosm#1661).
    reviewed = REVIEWED_DONOR_LINEAGES.get(_donor_build_id(donor_release))
    if reviewed is not None:
        limitations = [
            {**item, "reason": reviewed[item["id"]]} if item["id"] in reviewed else item
            for item in limitations
            if item["id"] not in BUILD_O_LINEAGE_LIMITATIONS or item["id"] in reviewed
        ]
    deduped: dict[str, dict] = {}
    for limitation in limitations:
        deduped[limitation["id"]] = limitation
    return list(deduped.values())


def state_cd_reviewed_limitations(materialize_rss: dict) -> list[dict]:
    """Reviewed limitations a ``state_cd`` surface adds to the register."""

    if materialize_rss.get("soi_mode") != SOI_MODE_STATE_CD:
        return []
    from microcosm.build.us_runtime.fiscal_targets import (
        US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES,
    )

    surface = materialize_rss.get("soi_surface") or {}
    # A receipt of older code names its factors under another field, and the
    # limitation below would record nothing for them.
    cd_surface.refuse_surface_receipt_of_older_code(
        surface, where="materialize_rss.json (soi_surface)"
    )
    holdout = materialize_rss.get("cd_holdout") or {}
    scored_only = materialize_rss.get("cd_scored_only")
    excluded = surface.get("excluded_cd_states") or {}
    exclusion = (
        " District rows of state(s) "
        + ", ".join(sorted(excluded))
        + " are excluded: "
        + "; ".join(f"{state}: {why}" for state, why in sorted(excluded.items()))
        if excluded
        else " No state's district rows are excluded for the mapping."
    )
    # The plan of the district file, as the compile read it from its crosswalk.
    source_plan = str((surface.get("crosswalk") or {}).get("source_plan"))
    ordinal = source_plan.removesuffix("_congress")
    return [
        {
            "id": "cd_soi_source_plan_population_crosswalk",
            "status": "reviewed_construction",
            "reason": (
                "The SOI congressional-district file is tabulated on the "
                f"{ordinal}-Congress plan, the plan of the Congress in office "
                "in its tax year. Its district rows are mapped onto the "
                "households' 119th-plan districts by the packaged 2020-block "
                "population crosswalk of that plan (built from the block plan "
                "registry), so each 119th district target assumes returns "
                f"spread with population inside every {ordinal}/119th "
                "intersection." + exclusion
            ),
            "treatment": (
                f"A household {ordinal}-plan district column "
                f"(congressional_district_geoid__{source_plan}, from the "
                "location v1 block draw with the plan registry attached) lets "
                "these targets bind as exact block sums with no crosswalk."
            ),
            "excluded_states": surface.get("excluded_cd_states"),
            "crosswalk": surface.get("crosswalk"),
            "calibration_blocker": False,
        },
        {
            "id": "cd_soi_one_vintage_per_state_concept",
            "status": "reviewed_construction",
            "reason": surface.get("vintage_rule_description"),
            "factor_by_measure": surface.get("factor_by_measure"),
            "paired_measure_ids": surface.get("paired_measure_ids"),
            "dropped": surface.get("dropped"),
            "calibration_blocker": False,
        },
        {
            "id": "cd_soi_deferred_district_measures",
            "status": "reviewed_exclusion",
            "reason": (
                "District-file measures whose district rows have no state "
                "parent on the local surface, or that bind no variable under "
                "their id, compile to no target. Each entry gives its reason "
                "and where it is decided (microcosm#1731)."
            ),
            "measures": dict(
                sorted(US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES.items())
            ),
            "calibration_blocker": False,
        },
        {
            "id": "cd_holdout_sealed",
            "status": "reviewed_construction",
            "reason": (
                f"{holdout.get('held_targets')} district SOI targets in "
                f"{holdout.get('held_units')} (state x concept family) units "
                f"(fraction {holdout.get('fraction')}, salt "
                f"{holdout.get('salt')}) never reach the calibrator; they are "
                "scored against a pro-rata baseline in calibration_summary.json "
                "(cd_holdout) and gate_summary.json (gates.cd_holdout)."
            ),
            "calibration_blocker": False,
        },
        *(
            [
                {
                    "id": "cd_soi_scored_only_measures",
                    "status": "reviewed_construction",
                    "reason": (
                        f"{scored_only.get('scored_only_targets')} district SOI "
                        "targets of the measures in the "
                        "scored_only_district_measures register never reach the "
                        "calibrator, whatever the draw: an open issue or pull "
                        "request says that the district row and the household "
                        "measure count different things (microcosm#1731). Their "
                        "state rows train. They are scored against the pro-rata "
                        "baseline, apart from the random holdout, in "
                        "calibration_summary.json (cd_scored_only) and "
                        "gate_summary.json (gates.cd_scored_only). Each entry "
                        "gives its reason and references."
                    ),
                    "measures": scored_only.get("measures"),
                    "calibration_blocker": False,
                }
            ]
            if scored_only
            else []
        ),
        {
            "id": "cd_soi_sigma_absent",
            "status": "reviewed_data_gap",
            "reason": (
                "The pinned facts feed carries no uncertainty for any IRS SOI "
                "fact, so no target carries sigma and the loss is unchanged "
                "(fixed-scale capped relative error)."
            ),
            "calibration_blocker": False,
        },
    ]


#: Finalize's district ESS gate. A congressional district collapses when
#: calibration leaves its Kish ESS below this share of its Kish ESS at the
#: design weights. At the release's ACS share (0.5), microcosm#1078's solves
#: (full surface and two holdout folds) leave 15-24 districts below a quarter
#: unpenalized, and none with the chi-square design-weight penalty.
DISTRICT_ESS_RELATIVE_FLOOR = 0.25
#: The absolute floor on a district's calibrated Kish ESS (0 turns it off).
#: Those solves' smallest district ESS is 7.8-11.7 unpenalized and at least
#: 18.5 penalized.
DISTRICT_ESS_FLOOR = 15.0
DISTRICT_ESS_GATE = "district_ess_collapse"
#: The geography level the district gate declares to the shared area support
#: gate (``microcosm.build.area_support``).
DISTRICT_ESS_LEVEL = "congressional_district"


def _district_ess(
    weight_summary, key: str = "effective_sample_size_by_district"
) -> dict[str, float] | None:
    """A weight summary's per-district Kish ESS as finite, nonnegative floats.

    ``key`` names the map: ESS over rows by default, or over distinct source
    households (``cd_surface.DISTINCT_ESS_BY_DISTRICT``). None when the
    summary records none, or any value is not such a number.
    """

    by_district = weight_summary.get(key) if isinstance(weight_summary, dict) else None
    if not isinstance(by_district, dict) or not by_district:
        return None
    values = {}
    for district, ess in by_district.items():
        if isinstance(ess, bool) or not isinstance(ess, (int, float)):
            return None
        try:
            value = float(ess)
        except OverflowError:  # a JSON integer too large for a float
            return None
        if not np.isfinite(value) or value < 0:
            return None
        values[str(district)] = value
    return values


def _district_ess_floors(relative_floor: float, absolute_floor: float) -> dict:
    """The district floors as the shared area support gate takes them.

    A floor of 0 is a floor that is not declared.
    """

    return {
        "minimum_effective_sample_size": absolute_floor or None,
        "minimum_effective_sample_size_ratio": relative_floor or None,
    }


def _district_ess_support(design: dict, calibrated: dict) -> pd.DataFrame:
    """The shared area support table of per-district ESS, districts sorted."""

    districts = sorted(design)
    return pd.DataFrame(
        {
            "geography_level": DISTRICT_ESS_LEVEL,
            "area_code": districts,
            "effective_sample_size": [calibrated[district] for district in districts],
            "starting_effective_sample_size": [
                design[district] for district in districts
            ],
        }
    )


def _district_ess_findings(checked: pd.DataFrame) -> dict:
    """The districts the shared floor table flags, laid out as the gate entry.

    ``checked`` is :func:`microcosm.build.area_support.area_support_floor_table`
    of :func:`_district_ess_support`: the collapsed districts worst ratio
    first, the districts below the floor smallest first, and the smallest
    calibrated ESS and ratio, each with its district.
    """

    rows = [
        {
            "district": row.area_code,
            "calibrated_ess": float(row.effective_sample_size),
            "design_ess": float(row.starting_effective_sample_size),
            "ratio": (
                None
                if np.isnan(row.effective_sample_size_ratio)
                else float(row.effective_sample_size_ratio)
            ),
        }
        for row in checked.itertuples(index=False)
    ]

    def flagged(floor: str) -> list[dict]:
        column = f"below_{floor}"
        if column not in checked.columns:
            return []
        return [row for row, below in zip(rows, checked[column], strict=True) if below]

    collapsed = sorted(
        flagged("minimum_effective_sample_size_ratio"),
        key=lambda row: (row["ratio"], row["district"]),
    )
    below_floor = sorted(
        flagged("minimum_effective_sample_size"),
        key=lambda row: (row["calibrated_ess"], row["district"]),
    )
    smallest = min(rows, key=lambda row: (row["calibrated_ess"], row["district"]))
    rated = [row for row in rows if row["ratio"] is not None]
    lowest = (
        min(rated, key=lambda row: (row["ratio"], row["district"])) if rated else None
    )
    return {
        "n_districts": len(rows),
        "n_collapsed": len(collapsed),
        "n_below_floor": len(below_floor),
        "min_calibrated_ess": smallest["calibrated_ess"],
        "min_calibrated_ess_district": smallest["district"],
        "min_ess_ratio": lowest["ratio"] if lowest else None,
        "min_ess_ratio_district": lowest["district"] if lowest else None,
        "collapsed": collapsed,
        "below_floor": below_floor,
    }


def _distinct_household_ess_entry(origin: dict, floors: dict) -> dict:
    """The gate entry's report on district ESS over distinct source households.

    ``{}`` when the calibration summary records no such ESS at either weight
    vector (a summary written before it), so the entry is what it was.
    Otherwise ``{"distinct_households": ...}``: the gate's own floors checked
    on ESS over distinct source households by the shared area support
    table, laid out as the entry lays out rows. It is report only: the
    entry's verdict, ``passed`` and ``criteria_met`` read ESS over rows.
    """

    key = cd_surface.DISTINCT_ESS_BY_DISTRICT
    halves = [origin.get("design"), origin.get("calibrated")]
    if not any(isinstance(half, dict) and key in half for half in halves):
        return {}
    report = {
        "report_only": True,
        "note": (
            "Kish ESS over distinct source households (copies of one "
            "household_spine x household_source_id in a district pooled) "
            "against the gate's floors. Report only: the gate's verdict reads "
            "ESS over rows."
        ),
    }
    design, calibrated = (_district_ess(half, key) for half in halves)
    if design is None or calibrated is None:
        return {
            "distinct_households": {
                **report,
                "unavailable": (
                    f"calibration_summary.json weight_origin records no finite, "
                    f"nonnegative {key} at both the design and the calibrated "
                    "weights"
                ),
            }
        }
    if set(design) != set(calibrated):
        return {
            "distinct_households": {
                **report,
                "unavailable": (
                    "the design and calibrated per-district ESS over distinct "
                    "households cover different districts"
                ),
            }
        }
    from microcosm.build.area_support import area_support_floor_table

    checked = area_support_floor_table(
        _district_ess_support(design, calibrated), **floors
    )
    return {"distinct_households": {**report, **_district_ess_findings(checked)}}


def district_ess_collapse_gate(
    weight_origin: dict | None,
    *,
    relative_floor: float = DISTRICT_ESS_RELATIVE_FLOOR,
    absolute_floor: float = DISTRICT_ESS_FLOOR,
    blocking: bool = False,
) -> dict:
    """The district ESS gate entry, from the calibration summary's weight origin.

    Reads ``effective_sample_size_by_district`` at the design and the
    calibrated weights. A district collapses when its calibrated Kish ESS is
    below ``relative_floor`` times its design-weight Kish ESS, and is below
    the floor when its calibrated Kish ESS is below ``absolute_floor``; a
    floor of 0 turns its check off. ``criteria_met`` says whether no district
    does either (None when the evidence is missing or malformed).

    The release contract publishes only gates that pass, so a report-only
    entry passes whatever it measured. Under ``blocking`` the entry passes
    only when the criteria are met.

    When the summary records ESS over distinct source households by district
    too, the entry also reports the same floors on it
    (``distinct_households``, :func:`_distinct_household_ess_entry`), report
    only: it changes neither ``passed`` nor ``criteria_met``.
    """

    if not 0.0 <= relative_floor <= 1.0:
        raise ValueError(f"relative_floor must be in [0, 1], got {relative_floor!r}.")
    if not (np.isfinite(absolute_floor) and absolute_floor >= 0.0):
        raise ValueError(
            f"absolute_floor must be finite and >= 0, got {absolute_floor!r}."
        )
    origin = weight_origin if isinstance(weight_origin, dict) else {}
    design = _district_ess(origin.get("design"))
    calibrated = _district_ess(origin.get("calibrated"))
    floors = _district_ess_floors(relative_floor, absolute_floor)
    distinct = _distinct_household_ess_entry(origin, floors)
    gate = {
        "blocking": bool(blocking),
        "report_only": not blocking,
        "relative_floor": float(relative_floor),
        "absolute_floor": float(absolute_floor),
        "note": (
            "A congressional district collapses when its calibrated Kish ESS "
            "is below relative_floor x its design-weight Kish ESS, and is "
            "below the floor when its calibrated Kish ESS is below "
            "absolute_floor (0 turns a check off); from "
            "calibration_summary.json weight_origin."
        ),
    }
    failures = []
    if design is None or calibrated is None:
        failures.append(
            "calibration_summary.json weight_origin records no finite, "
            "nonnegative effective_sample_size_by_district at both the design "
            "and the calibrated weights"
        )
    elif set(design) != set(calibrated):
        failures.append(
            "the design and calibrated per-district ESS cover different districts"
        )
    if failures:
        return {
            **gate,
            "passed": not blocking,
            "criteria_met": None,
            "failures": failures,
            **distinct,
        }

    # The floors, the comparisons and the verdict are the shared area support
    # gate's (microcosm#1729): this function declares the district floors to
    # it and lays its answer out as the release's gate entry. A floor of 0 is
    # a floor that is not declared.
    from microcosm.build.area_support import (
        area_support_floor_table,
        area_support_gate,
    )

    districts = sorted(design)
    support = _district_ess_support(design, calibrated)
    verdict = area_support_gate(
        support,
        area_roster={DISTRICT_ESS_LEVEL: districts},
        geography_levels=(DISTRICT_ESS_LEVEL,),
        **floors,
    )
    findings = _district_ess_findings(area_support_floor_table(support, **floors))
    criteria_met = verdict.passed
    return {
        **gate,
        "passed": criteria_met or not blocking,
        "criteria_met": criteria_met,
        "failures": [],
        **findings,
        **distinct,
    }


def district_ess_collapse_failures(gate: dict) -> list[str]:
    """The district ESS gate entry's failure lines; none when it passes.

    An entry that could not be evaluated names why. A blocking entry whose
    criteria are not met records only its counts, so its line is made from
    them, naming each check that is on, as the reviewed limitation does. The
    entry's binding reads it (microcosm#1585 item 11).
    """

    if gate.get("passed"):
        return []
    if gate.get("failures"):
        return [str(line) for line in gate["failures"]]
    n = gate["n_districts"]
    checks = []
    if gate["relative_floor"] > 0:
        checks.append(
            f"{gate['n_collapsed']} of {n} below {gate['relative_floor']:g} x "
            "their design-weight Kish ESS"
        )
    if gate["absolute_floor"] > 0:
        checks.append(
            f"{gate['n_below_floor']} of {n} below {gate['absolute_floor']:g}"
        )
    return [
        "blocking district ESS gate: congressional districts with a calibrated "
        "Kish ESS " + "; ".join(checks)
    ]


def _distinct_household_ess_sentence(gate: dict) -> str:
    """The limitation's sentence on the gate's report over distinct households.

    Empty when the entry carries no such report (a summary written before it).
    """

    report = gate.get("distinct_households")
    if not isinstance(report, dict):
        return ""
    if "unavailable" in report:
        return (
            " Over distinct source households (report only), the district ESS "
            f"could not be read: {report['unavailable']}."
        )
    n = report["n_districts"]
    checks = []
    if gate["relative_floor"] > 0:
        checks.append(
            f"below {gate['relative_floor']:g} x their design-weight Kish ESS: "
            f"{report['n_collapsed']} of {n}"
        )
    if gate["absolute_floor"] > 0:
        checks.append(
            f"below {gate['absolute_floor']:g}: {report['n_below_floor']} of {n}"
        )
    ratio = report["min_ess_ratio"]
    return (
        (
            " Over distinct source households (report only), congressional "
            "districts with a calibrated Kish ESS " + "; ".join(checks) + "."
            if checks
            else " Over distinct source households (report only), no check is on."
        )
        + " Smallest calibrated district ESS over distinct households: "
        f"{report['min_calibrated_ess']:.1f} "
        f"({report['min_calibrated_ess_district']})"
        + (
            f"; smallest ratio to design: {ratio:.3f} "
            f"({report['min_ess_ratio_district']})."
            if ratio is not None
            else "."
        )
    )


def district_ess_collapse_limitation(gate: dict) -> dict:
    """The reviewed-limitations entry stating the district ESS gate's result.

    When the entry reports ESS over distinct source households too, a sentence
    says what it found, before whether the gate blocks.
    """

    if gate["criteria_met"] is None:
        measured = (
            "The district ESS gate could not be evaluated: "
            + "; ".join(gate["failures"])
            + "."
        )
    else:
        n = gate["n_districts"]
        checks = []
        if gate["relative_floor"] > 0:
            checks.append(
                f"below {gate['relative_floor']:g} x their design-weight Kish "
                f"ESS: {gate['n_collapsed']} of {n}"
            )
        if gate["absolute_floor"] > 0:
            checks.append(
                f"below {gate['absolute_floor']:g}: {gate['n_below_floor']} of {n}"
            )
        ratio = gate["min_ess_ratio"]
        measured = (
            (
                "Congressional districts with a calibrated Kish ESS "
                + "; ".join(checks)
                + "."
                if checks
                else f"No district ESS check is on for the {n} districts."
            )
            + f" Smallest calibrated district ESS: "
            f"{gate['min_calibrated_ess']:.1f} "
            f"({gate['min_calibrated_ess_district']})"
            + (
                f"; smallest ratio to design ESS: {ratio:.3f} "
                f"({gate['min_ess_ratio_district']})."
                if ratio is not None
                else "."
            )
        )
    if not gate["blocking"]:
        mode = (
            " The gate is report-only for this build; "
            "--district-ess-gate-blocking makes it a hard failure."
        )
    elif gate["passed"]:
        mode = " The gate is blocking for this build and passed."
    else:
        mode = (
            " The gate is blocking for this build and fails, so the build is "
            "not simulation-ready."
        )
    return {
        "id": "district_effective_sample_size_gate",
        "status": "recorded_concentration",
        "reason": measured + _distinct_household_ess_sentence(gate) + mode,
        "gate": DISTRICT_ESS_GATE,
        "criteria_met": gate["criteria_met"],
        "n_collapsed": gate.get("n_collapsed"),
        "n_below_floor": gate.get("n_below_floor"),
        "relative_floor": gate["relative_floor"],
        "absolute_floor": gate["absolute_floor"],
        "blocking": gate["blocking"],
        "calibration_blocker": not gate["passed"],
    }


def _require_blocking_district_ess_gate(gate_report: dict, args) -> None:
    """Under ``--district-ess-gate-blocking``, refuse a report finalize did not block on.

    A finalize run without the flag (or at other floors, or from before the
    gate existed) records a gate that passes whatever it measured, so
    packaging its report under the flag would ship what the flag refuses.
    """

    if not args.district_ess_gate_blocking:
        return
    gates = gate_report.get("gates")
    gate = gates.get(DISTRICT_ESS_GATE) if isinstance(gates, dict) else None
    if not (
        isinstance(gate, dict)
        and gate.get("blocking") is True
        and gate.get("passed") is True
        and gate.get("relative_floor") == args.district_ess_relative_floor
        and gate.get("absolute_floor") == args.district_ess_floor
    ):
        raise SystemExit(
            f"--district-ess-gate-blocking: the finalize gate report carries no "
            f"passing blocking {DISTRICT_ESS_GATE} gate at relative floor "
            f"{args.district_ess_relative_floor:g} and floor "
            f"{args.district_ess_floor:g}; re-run --stage finalize with the "
            "same flags."
        )


def district_ess_refresh_flags(gate) -> str:
    """The recorded district ESS gate's non-default flags, for the refresh recipe."""

    if not isinstance(gate, dict):
        return ""
    flags = ""
    for key, flag, default in (
        (
            "relative_floor",
            "--district-ess-relative-floor",
            DISTRICT_ESS_RELATIVE_FLOOR,
        ),
        ("absolute_floor", "--district-ess-floor", DISTRICT_ESS_FLOOR),
    ):
        value = gate.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if float(value) != default:
                flags += f" {flag} {float(value)!r}"
    if gate.get("blocking") is True:
        flags += " --district-ess-gate-blocking"
    return flags


def _block_v1_cd_population_limitation(
    household_location: dict, *, materialize_rss: dict | None = None
) -> dict:
    """``cd_population_marginal_vintage_2020`` for a ``block_v1`` staging run.

    ``materialize_rss`` (the materialize stage's receipt) says where the
    marginals' levels come from (:func:`_cd_population_marginal_levels`).
    """

    levels, boundaries = _cd_population_marginal_levels(materialize_rss)
    vintages = (household_location.get("block_ladder") or {}).get(
        "layer_vintages"
    ) or {}
    plan = vintages.get("congressional_district", "unrecorded")
    agreement = household_location.get("ladder_agreement")
    districts = (
        agreement.get("congressional_districts")
        if isinstance(agreement, dict)
        else None
    )
    checked = (
        (
            " The staging run checked that the two ladders carry the same "
            "PUMAs, states and districts; the largest per-district population "
            "difference between them was "
            f"{districts.get('max_abs_population_difference')}."
        )
        if isinstance(districts, dict)
        else ""
    )
    return {
        "id": "cd_population_marginal_vintage_2020",
        "status": "reviewed_vintage",
        "reason": (
            f"{levels} Each household's "
            "congressional district is the block ladder's "
            f"{plan!r} district of its one 2020 census block "
            f"({household_location.get('rule')}).{checked} {boundaries}"
        ),
        "location_rule": BLOCK_V1_LOCATION_RULE,
        "household_district_plan": plan,
        "ladder_agreement": agreement,
        "calibration_blocker": False,
    }


def _block_v1_sub_puma_column_limitation(household_location: dict) -> dict:
    """``mixed_sub_puma_column_coverage`` for a ``block_v1`` staging run."""

    donor_blocks = household_location.get("donor_blocks") or {}
    return {
        "id": "mixed_sub_puma_column_coverage",
        "status": "reviewed_construction",
        "location_rule": BLOCK_V1_LOCATION_RULE,
        "columns": [
            "block_geoid",
            "tract_geoid",
            "cbsa_code",
            "place_fips",
            "sldl",
            "sldu",
        ],
        "reason": (
            "Every household on both spines carries these columns, derived "
            "from its one 2020 census block through the block ladder: ACS "
            "rows from a block drawn with probability proportional to 2020 "
            "block population within their observed PUMA; donor rows from "
            "the block their block_v1 base-H5 build drew within their CPS "
            "source geography. On ACS rows they are draws, "
            "not observations; the PUMS record identifies only state and "
            "PUMA."
        ),
        "donor_blocks": dict(donor_blocks),
        "calibration_blocker": False,
    }


def _local_hours_gate(frame, staging_summary: dict):
    audit = staging_summary.get("reviewed_engine_input_nulls")
    if not isinstance(audit, list) or not all(isinstance(item, dict) for item in audit):
        raise SystemExit("Local hours gate requires the staging input-null audit.")
    return acs_local_hours_signal_gate(frame, source_null_audit=audit)


def _require_local_hours(frame, staging_summary: dict) -> None:
    gate = _local_hours_gate(frame, staging_summary)
    if not gate.passed:
        raise SystemExit("Local hours coverage failed: " + "; ".join(gate.failures))


def _require_local_immigration(staging_summary: dict) -> dict:
    """The staging immigration receipt (microcosm#1020), or refuse the staging.

    Staging runs the ACS local immigration stage and its gate before writing
    the H5. A summary without both is a pre-#1020 staging run, whose ACS
    persons would all be default-filled citizens with a valid SSN and whose
    entry clocks would all be the engine default of 5 years. A receipt whose
    targets are not the donor residuals
    (:func:`acs_local_immigration_receipt_failures`) predates the #1052
    review or the microcosm#767 humanitarian residuals and is refused too, as
    is one that doesn't show that every ``ssn_card_type`` follows the status:
    the pinned engine refuses the older cards of green card holders for the
    EITC and the child tax credit. Every stage that takes the staging run or
    ships what came from it asks, so a resumed run can't pass on old cards.
    """

    receipt = staging_summary.get("acs_local_immigration")
    gate = staging_summary.get("acs_local_immigration_gate")
    if (
        not isinstance(receipt, dict)
        or receipt.get("issue") != ACS_LOCAL_IMMIGRATION_ISSUE
        or not isinstance(receipt.get("assigned_sha256"), str)
        or not isinstance(gate, dict)
        or gate.get("passed") is not True
    ):
        raise SystemExit(
            "The staging summary records no passing ACS local immigration stage "
            f"({ACS_LOCAL_IMMIGRATION_ISSUE}): every ACS person would reach the "
            "engine as a citizen with a valid SSN and every years_since_us_entry "
            "as the engine default. Re-run staging "
            "(tools/build_us_acs_multispine_base.py) with the current builder."
        )
    failures = acs_local_immigration_receipt_failures(receipt)
    if failures:
        raise SystemExit(
            "The staging summary's ACS local immigration receipt does not "
            "target the donor residuals (microcosm#1052 review, microcosm#767) "
            "with cards that follow the status: "
            + "; ".join(failures)
            + ". Re-run staging (tools/build_us_acs_multispine_base.py) with "
            "the current builder."
        )
    return receipt


def _require_local_work_disability(staging_summary: dict) -> dict:
    """The staging work/disability receipt (microcosm#1021), or refuse it.

    Staging maps ACS ``is_disabled``/``is_blind``/``weeks_worked`` natively
    before the transfer and gates them before writing the H5. A summary
    without a passing receipt and gate is a pre-#1021 staging run, whose ACS
    disability flags were imputed from ASEC donors and whose ACS rows carry
    no weeks worked.
    """

    receipt = staging_summary.get("acs_local_work_disability")
    gate = staging_summary.get("acs_local_work_disability_gate")
    native = isinstance(receipt, dict) and all(
        isinstance(receipt.get(column), dict)
        and receipt[column].get("source") == ACS_NATIVE_PROVENANCE
        and type(receipt[column].get("imputed_rows")) is int
        and receipt[column]["imputed_rows"] == 0
        for column in ACS_LOCAL_DISABILITY_COLUMNS
    )
    if (
        not native
        or receipt.get("issue") != ACS_LOCAL_WORK_DISABILITY_ISSUE
        or not isinstance(gate, dict)
        or gate.get("passed") is not True
    ):
        raise SystemExit(
            "The staging summary records no passing native ACS work/disability "
            f"stage ({ACS_LOCAL_WORK_DISABILITY_ISSUE}): the ACS rows' "
            "is_disabled and is_blind would be ASEC-imputed rather than read "
            "from the ACS difficulty items, and weeks_worked would be absent. "
            "Re-run staging (tools/build_us_acs_multispine_base.py) with the "
            "current builder."
        )
    return receipt


def _require_local_income_transfer(staging_summary: dict) -> dict:
    """The staging income-transfer receipt (microcosm#1022), or refuse it.

    Staging runs a separate ASEC-channel QRF pass for the SNAP-relevant income
    leaves the shared plan does not carry, and gates them before writing the
    H5. A summary without a passing receipt and gate is a pre-#1022 staging
    run, whose ACS rows reach the reviewed-null fill with no child support,
    workers' compensation, disability benefits or account distributions. A
    receipt with another method predates the reviewed OIP and aligned-RETP
    predictors and is refused too.
    """

    receipt = staging_summary.get("acs_local_income_transfer")
    gate = staging_summary.get("acs_local_income_transfer_gate")
    columns = receipt.get("columns") if isinstance(receipt, dict) else None
    complete = isinstance(columns, dict) and all(
        isinstance(columns.get(column), dict)
        and type(columns[column].get("imputed_rows")) is int
        and columns[column].get("unmodeled_rows") == 0
        for column in ACS_LOCAL_INCOME_TRANSFER_COLUMNS
    )
    if (
        not complete
        or receipt.get("issue") != ACS_LOCAL_INCOME_TRANSFER_ISSUE
        or receipt.get("method") != ACS_LOCAL_INCOME_TRANSFER_METHOD
        or receipt.get("donor_channel") != ACS_LOCAL_INCOME_DONOR_CHANNEL
        or not isinstance(gate, dict)
        or gate.get("passed") is not True
    ):
        raise SystemExit(
            "The staging summary records no passing ACS local income transfer "
            f"({ACS_LOCAL_INCOME_TRANSFER_ISSUE}): the ACS rows' child support, "
            "workers' compensation, disability benefits and 401(k)/403(b)/SEP/"
            "Keogh/Roth-IRA distributions would be the engine default 0. Re-run "
            "staging (tools/build_us_acs_multispine_base.py) with the current "
            "builder."
        )
    return receipt


def _require_summary_of_staging(staging_summary: dict, staging_sha256: str) -> None:
    """Refuse a staging summary written with another staging H5.

    Every staging check here reads the summary, so its evidence has to be about
    the file in use. The staging builder records that file's digest in it. Pass
    the summary the stage goes on to use: a second read could find another one.
    """

    output = staging_summary.get("output")
    recorded = output.get("sha256") if isinstance(output, dict) else None
    if recorded != staging_sha256:
        raise SystemExit(
            "The staging summary describes another file: it records a staging H5 "
            f"with sha256 {recorded}, and the one in use has {staging_sha256}. "
            "Use the summary the staging builder wrote with this file, or re-run "
            "staging (tools/build_us_acs_multispine_base.py)."
        )


def _family_links(staging_summary: dict) -> dict:
    """Return counts of linked and skipped patterns before tax units are formed."""
    if "acs_family_links" not in staging_summary:
        return {"enabled": False, "status": "not recorded"}
    record = staging_summary["acs_family_links"]
    try:
        if not isinstance(record["enabled"], bool):
            raise ValueError
        if record["enabled"]:
            for field in ("patterns", "skipped", "people_by_relshipp"):
                for counts in record[field].values():
                    rows, weighted = counts["records"], counts["weighted"]
                    if (
                        type(rows) is not int
                        or rows < 0
                        or type(weighted) not in (int, float)
                        or not math.isfinite(weighted)
                        or weighted < 0
                    ):
                        raise ValueError
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise SystemExit(
            "Incomplete acs_family_links receipt. Re-run staging."
        ) from exc
    return record


def _family_rules(staging_summary: dict) -> dict:
    """Keep older staging usable and require receipts for every enabled rule."""
    from microcosm.build.us_runtime.acs_local_student_flag import AGES, WORK

    if "acs_family_rules" not in staging_summary:
        return {
            "student_rule": False,
            "own_children_from_relationship": False,
            "status": "not recorded",
        }
    record = staging_summary["acs_family_rules"]

    def require(row, *fields):
        if not isinstance(row, dict) or any(row.get(k) is None for k in fields):
            raise ValueError

    try:
        for key in ("student_rule", "own_children_from_relationship"):
            if not isinstance(record[key], bool):
                raise ValueError
        if record["student_rule"]:
            units, flag = record["units"], record["flag"]
            require(units, "rule", "claimed", "unclaimed_19_23", "married_excluded")
            require(units["married_excluded"], "records", "people")
            for counts in units["unclaimed_19_23"].values():
                require(counts, "records", "people")
            for levels in units["claimed"].values():
                for level in ("1", "2"):
                    require(levels[level], "records", "people")
            require(flag, "channel", "agreement", "cells", "by_age")
            require(flag["agreement"], "matches", "records")
            for age in AGES:
                require(flag["by_age"][age], "before", "after", "records")
                for work in WORK:
                    cell = flag["cells"][age][work]
                    require(cell, "share", "source", "records", "cell_records")
                    if not 0 <= cell["share"] <= 1 or cell["records"] <= 0:
                        raise ValueError
        if record["own_children_from_relationship"]:
            children = record["children"]
            require(children, "changed", "transitions")
            changes = children["transitions"]
            if not isinstance(changes, list):
                raise ValueError
            for change in changes:
                require(change, "old", "new", "records")
            if sum(c["records"] for c in changes) != children["changed"]:
                raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(
            "Incomplete acs_family_rules receipt. Re-run staging."
        ) from exc
    return record


def _family_records(staging_summary: dict) -> dict:
    return {
        "acs_family_rules": _family_rules(staging_summary),
        "acs_family_links": _family_links(staging_summary),
    }


def _require_same_family_records(records: dict, calibration: dict) -> None:
    legacy = records.keys().isdisjoint(calibration)
    for name, record in records.items():
        if legacy:
            # A calibration from before these records can't show that its
            # staging file was built with a rule on.
            if name == "acs_family_rules":
                changed = (
                    record["student_rule"] or record["own_children_from_relationship"]
                )
            else:
                changed = record["enabled"]
        else:
            # JSON distinguishes switches from integer counts (True == 1 in Python).
            changed = json.dumps(record, sort_keys=True) != json.dumps(
                calibration.get(name), sort_keys=True
            )
        if changed:
            raise SystemExit(
                f"{name} differs between staging and calibration. "
                "Re-run --stage calibrate without --resume."
            )


def _require_local_dependent_income(staging_summary: dict) -> dict:
    """The staging dependent income receipt, or refuse the staging run.

    Staging sets the drawn income of ACS dependents aged 15 and over to their
    own answers and gates the result before writing the H5. A summary without
    the current rule's receipt and a passing gate comes from an earlier run,
    whose dependents still hold their draws, while this release's limitations
    say they don't.
    """

    failures = acs_local_dependent_income_record_failures(staging_summary)
    if failures:
        raise SystemExit(
            "The staging summary records no passing ACS dependent income step: "
            "dependents aged 15 and over would keep income drawn from the donor "
            f"in place of their own answers. {' '.join(failures)} Re-run staging "
            "(tools/build_us_acs_multispine_base.py) with the current builder."
        )
    return staging_summary[ACS_LOCAL_DEPENDENT_INCOME_KEY]


def _require_local_farm_rent_holders(staging_summary: dict) -> dict:
    """The staging farm rent holder receipt, or refuse the staging run.

    Staging takes farm rent off ACS returns until it's as common as on the
    donor's and gates the shares before writing the H5. A summary without the
    current rule's receipt and a passing gate comes from an earlier run, whose
    ACS returns still hold every farm rent they drew.
    """

    failures = acs_local_farm_rent_holders_record_failures(staging_summary)
    if failures:
        raise SystemExit(
            "The staging summary records no passing ACS farm rent holder step: "
            "more ACS returns than the donor's share could keep farm rent. "
            f"{' '.join(failures)} Re-run staging "
            "(tools/build_us_acs_multispine_base.py) with the current builder."
        )
    return staging_summary[ACS_LOCAL_FARM_RENT_HOLDERS_KEY]


def _require_local_pensions(
    staging_summary: dict, person_columns: Sequence[str] | None = None
) -> None:
    """Check the shared pension transfer before loading, then the stored schema."""

    coverage = staging_summary.get("transfer_coverage")
    registered = (
        coverage.get("registered_inputs") if isinstance(coverage, dict) else None
    )
    orchestration = staging_summary.get("orchestration")
    provenance = (
        orchestration.get("provenance") if isinstance(orchestration, dict) else None
    )
    inputs = provenance.get("imputed_inputs") if isinstance(provenance, dict) else None
    transferred = {
        entry["column"]
        for entry in (inputs if isinstance(inputs, list) else ())
        if isinstance(entry, dict)
        and entry.get("entity") == "person"
        and isinstance(entry.get("column"), str)
        and entry.get("unmodeled_recipient_rows") == 0
    }
    for column in ("taxable_public_pension_income", "taxable_federal_pension_income"):
        if (
            not isinstance(registered, list)
            or column not in registered
            or column not in transferred
            or (person_columns is not None and column not in person_columns)
        ):
            raise SystemExit(
                f"ACS staging requires {column} in the person table and its "
                "transfer receipt. Rebuild staging with "
                "tools/build_us_acs_multispine_base.py."
            )


def _require_local_ssi_disability(staging_summary: dict) -> dict:
    """The staging SSI disability-criteria receipt (microcosm#1022), or refuse it.

    Staging runs the donor release's archived SIPP model on the ACS rows and
    gates it before writing the H5. A summary without a passing receipt and
    gate, pinned to the SIPP file, is a pre-change staging run, whose ACS rows
    reach the reviewed-null fill with ``meets_ssi_disability_criteria`` False.
    """

    receipt = staging_summary.get("acs_local_ssi_disability")
    gate = staging_summary.get("acs_local_ssi_disability_gate")
    donor = receipt.get("sipp_donor") if isinstance(receipt, dict) else None
    if (
        not isinstance(receipt, dict)
        or receipt.get("issue") != ACS_LOCAL_SSI_DISABILITY_ISSUE
        or receipt.get("column") != ACS_LOCAL_SSI_DISABILITY_COLUMN
        or receipt.get("method") != ACS_LOCAL_SSI_DISABILITY_METHOD
        or type(receipt.get("filled_rows")) is not int
        or receipt.get("unfilled_acs_rows") != 0
        or not isinstance(donor, dict)
        or donor.get("sha256") != SIPP_2023_SSI_DISABILITY_DONOR_SHA256
        or not isinstance(gate, dict)
        or gate.get("passed") is not True
    ):
        raise SystemExit(
            "The staging summary records no passing ACS local SSI "
            f"disability-criteria stage ({ACS_LOCAL_SSI_DISABILITY_ISSUE}): "
            "every ACS person under 65 who is not blind would fail the SSI "
            "disability test (the engine default False). Re-run staging "
            "(tools/build_us_acs_multispine_base.py) with the current builder "
            "and the pinned SIPP donor."
        )
    return receipt


def _require_local_receipt_anchors(staging_summary: dict) -> dict:
    """The staging ACS receipt-anchor receipt (microcosm#1022), or refuse it.

    Staging constrains the transferred ``receives_snap`` on ACS SPM units by
    native household ``FS`` (at least one unit of an FS == 1 housing unit,
    none of an FS == 2 one) and gates it before writing the H5. A summary
    without a passing receipt and gate is a pre-change staging run, whose ACS
    SNAP reporters are the QRF transfer's; one with an earlier method marked
    every SPM unit of an FS == 1 housing unit, not at least one.
    """

    receipt = staging_summary.get("acs_local_receipt_anchors")
    gate = staging_summary.get("acs_local_receipt_anchors_gate")
    snap = receipt.get("snap") if isinstance(receipt, dict) else None
    counted = isinstance(snap, dict) and all(
        type(snap.get(key)) is int for key in ("fs_yes_households", "units_anchored")
    )
    if (
        not counted
        or receipt.get("issue") != ACS_LOCAL_RECEIPT_ANCHOR_ISSUE
        or receipt.get("method") != ACS_LOCAL_RECEIPT_ANCHOR_METHOD
        or not isinstance(gate, dict)
        or gate.get("passed") is not True
    ):
        raise SystemExit(
            "The staging summary records no passing native SNAP receipt anchor "
            f"({ACS_LOCAL_RECEIPT_ANCHOR_ISSUE}): the ACS rows' receives_snap "
            "would be the QRF transfer, not household FS. Re-run staging "
            "(tools/build_us_acs_multispine_base.py) with the current builder."
        )
    return receipt


def _require_local_spm_units(staging_summary: dict) -> dict:
    """The staging ACS SPM-unit receipt (microcosm#1023), or refuse it.

    Staging gives every ACS roommate (``RELSHIPP`` 34) aged 15 or over, and
    every other nonrelative (36) aged 15 or over unless an unmarried partner
    (22/24) in the household is a generation (15+ years) from their age, an
    SPM unit of their own, per the Census SPM unit definition, and gates the
    partition before writing the H5. A summary without a passing receipt and
    gate, or with an earlier method, is a pre-change staging run:
    whole-household ACS SPM units, a partner's child split from the partner,
    or an independent adult merged into a partner's household.
    """

    receipt = staging_summary.get("acs_local_spm_units")
    gate = staging_summary.get("acs_local_spm_units_gate")
    counted = (
        isinstance(receipt, dict)
        and type(receipt.get("persons_moved")) is int
        and type(receipt.get("units_created")) is int
        and receipt["persons_moved"] == receipt["units_created"]
    )
    if (
        not counted
        or receipt.get("issue") != ACS_LOCAL_SPM_UNIT_ISSUE
        or receipt.get("method") != ACS_LOCAL_SPM_UNIT_METHOD
        or not isinstance(gate, dict)
        or gate.get("passed") is not True
    ):
        raise SystemExit(
            "The staging summary records no passing ACS SPM-unit split "
            f"({ACS_LOCAL_SPM_UNIT_ISSUE}): every ACS household would be one "
            "SPM unit, with adult roommates and other nonrelatives in the "
            "reference person's unit. Re-run staging "
            "(tools/build_us_acs_multispine_base.py) with the current builder."
        )
    return receipt


#: The fill manifests of the two engine passes: materialize's (the calibrated
#: surface) and the consumer export's (the published H5).
REVIEWED_FILL_MANIFESTS = (
    "reviewed_null_fills.json",
    "consumer_reviewed_null_fills.json",
)


def _stage_versions(stage: str) -> dict[str, str]:
    return {
        "policyengine_us": _installed_engine_version(),
        "policyengine_core": checked_core(_REPO_ROOT / "uv.lock", stage=stage),
    }


def _require_stage_core(record: dict, filename: str, stage: str) -> None:
    expected = checked_core(_REPO_ROOT / "uv.lock", stage=stage)
    versions = record.get("engine_versions")
    found = versions.get("policyengine_core") if isinstance(versions, dict) else None
    if found != expected:
        raise SystemExit(
            f"{filename}: expected policyengine-core {expected}, found {found!r}. "
            f"Re-run {stage} on this engine and then the following stages."
        )


def _require_staging_engine(
    staging_summary: dict, *, installed: str | None = None
) -> None:
    """Require staging's US engine and core to match this installation.

    Staging audits the nulls of every input its own engine defines
    (``reviewed_engine_input_nulls``), so on another engine the fill step
    meets inputs that audit never listed, hours into materialize, and package
    refuses the columns that engine retired. A staging summary that records
    no engine predates the record, so it is refused too: re-run staging on
    this engine. ``installed`` defaults to the installed policyengine-us (the
    reviewed-fill pre-check passes its own).
    """

    versions = staging_summary.get("engine_versions")
    recorded = versions.get("policyengine_us") if isinstance(versions, dict) else None
    if installed is None:
        installed = _installed_engine_version()
    if recorded != installed:
        raise SystemExit(
            f"The staging summary records policyengine-us {recorded!r} and this "
            f"release runs {installed!r}. Staging audits the nulls of the "
            "inputs its own engine defines, so re-run staging on this engine "
            "(the summary's engine_versions)."
        )
    output = staging_summary.get("output") or {}
    filename = output.get("summary_path") if isinstance(output, dict) else None
    _require_stage_core(staging_summary, filename or "staging.summary.json", "staging")


def _require_started_engine(
    started_on: str | tuple[str, str], *, refusal: type[BaseException] = RuntimeError
) -> None:
    """Refuse a change of US engine or core while the stage runs.

    It compares the installed version and, in a process that has already loaded
    the engine, the loaded one, which stays what it was when another is
    installed. Each worker of materialize, and of the county AGI pre-check's
    take-up runs, calls this when it is made, in a pool's process or in the
    run's own. A pool's worker loads the engine with its first batch or chunk,
    so each calls it again after every one, before it hands back the values.
    Materialize also calls it before it writes the run identity. A pool passes
    on what a worker raises only if that is an ``Exception``, which
    ``SystemExit`` is not, so the workers raise ``RuntimeError``.
    """

    core = None
    if isinstance(started_on, tuple):
        started_on, core = started_on
    loaded = getattr(sys.modules.get("policyengine_us"), "__version__", started_on)
    for found in (_installed_engine_version(), loaded):
        if found != started_on:
            raise refusal(
                f"policyengine-us changed from {started_on} to {found} while "
                "this was running, so its results may hold answers of both. "
                "Run it again."
            )
    checked_core(
        _REPO_ROOT / "uv.lock",
        expected=core,
        stage="materialize or the county AGI check",
        refusal=refusal,
    )


def _require_materialize_engine(identity: dict) -> None:
    """Require the US engine and core that materialized the checkpoint.

    The target matrix and the recorded take-up are answers of the engine
    materialize ran on, and no file digest shows that the installed engine
    changed since. The stages after it would ship those answers under the
    installed engine's name, which package records. A run identity that
    records no engine predates the record, so it is refused too.
    """

    versions = identity.get("engine_versions")
    recorded = versions.get("policyengine_us") if isinstance(versions, dict) else None
    installed = _installed_engine_version()
    if recorded == installed:
        _require_stage_core(identity, "run_identity.json", "--stage materialize")
        return
    if recorded is None:
        record = "records no policyengine-us version for materialize"
        advice = (
            "Re-run --stage materialize on this engine, then the stages after "
            "it; if the staging summary records another engine, re-run staging "
            "first."
        )
    else:
        record = f"records that materialize ran on policyengine-us {recorded}"
        advice = (
            "Re-run staging on this engine, then --stage materialize and the "
            "stages after it. To finish this checkpoint instead, run the stage "
            f"where policyengine-us {recorded} is installed."
        )
    raise SystemExit(
        f"The run identity {record}, and this stage runs {installed}. The "
        "checkpoint's target matrix and its SSI, Medicaid, ACA and SNAP take-up "
        f"are the answers of the engine materialize ran on. {advice}"
    )


def _installed_engine_version() -> str:
    try:
        from importlib.metadata import version

        return version("policyengine-us")
    except Exception:
        return "unknown"


def _reviewed_fill_consumer_gate(
    manifests: dict[str, object], document: object | None = None
):
    """microcosm#1022: grade the reviewed default fills the manifests record.

    Every fill an engine pass applied must have an entry in the packaged
    register ``acs_local_reviewed_fill_consumers.yaml`` (or ``document``) whose
    fill value and spines match, and every means-tested consumer the entry
    declares must carry a harmless or known-bias note. The installed
    policyengine-us, the engine the release runs and records as
    ``built_with_model_package``, must be the register's ``reviewed_against``
    (microcosm#1071 review). Engine-free otherwise.
    """

    return acs_local_reviewed_fill_consumer_gate(
        manifests,
        document=document,
        never_default_filled=NEVER_DEFAULT_FILLED,
        installed_engine_version=_installed_engine_version(),
    )


def _checkpoint_fill_manifests(checkpoint_dir: Path) -> dict[str, object]:
    return {name: _load_json(checkpoint_dir / name) for name in REVIEWED_FILL_MANIFESTS}


def _recorded_ssi_take_up_handling(identity: dict, checkpoint_dir: Path) -> dict | None:
    """The run's recorded SSI take-up handling for ACS rows, or ``None``.

    The ACS SSI/Medicaid take-up stage assigns ``takes_up_ssi_if_eligible`` on
    ACS rows at materialize (microcosm#1022) and records the assignment in
    ``run_identity.json``. That receipt, with its assignment file unchanged,
    is the handling; a run without it has none. A present receipt that is
    not a passing one, or whose file changed, is refused outright. Packaging
    separately requires the ``acs_local_ssi_medicaid_take_up_signal``
    finalize gate bound to the packaged bytes.
    """

    if "acs_local_ssi_medicaid_take_up" not in identity:
        return None
    receipt, _ = _recorded_ssi_medicaid_take_up(identity, checkpoint_dir)
    return {
        "stage": "acs_local_ssi_medicaid_take_up",
        "issue": receipt["issue"],
        "method": receipt["method"],
        "assigned_sha256": receipt["assigned_sha256"],
        "assignment_file": dict(receipt["assignment_file"]),
        "finalize_gate": ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME,
    }


def _require_ssi_take_up_handling(
    staging_summary: dict, identity: dict, checkpoint_dir: Path
) -> dict:
    """Refuse to package SSI criteria that universal SSI take-up would pay.

    The SSI disability-criteria stage makes ACS persons under 65
    criteria-positive. With ``takes_up_ssi_if_eligible`` at the engine default
    ``True``, every one of them who passes the income and resource tests
    receives SSI, which overstates ACS SSI under 65 and moves SNAP through SSI
    income, the elderly-or-disabled definition and categorical eligibility.
    Packaging is therefore blocked while the staged ACS rows carry any
    criteria-positive person (the staging receipt's ``outcome.acs_true_rows``)
    and the run records no SSI take-up handling (microcosm#1022, review of
    PR #1058). A summary that cannot count those persons is refused too.

    Returns the block's evidence for the build manifest.
    """

    receipt = staging_summary.get("acs_local_ssi_disability")
    outcome = receipt.get("outcome") if isinstance(receipt, dict) else None
    positive = outcome.get("acs_true_rows") if isinstance(outcome, dict) else None
    if type(positive) is not int or positive < 0:
        raise SystemExit(
            "The staging summary's acs_local_ssi_disability receipt records no "
            "count of criteria-positive ACS persons (outcome.acs_true_rows), so "
            "packaging cannot show that no ACS person ships SSI disability "
            f"criteria at universal SSI take-up ({ACS_LOCAL_SSI_DISABILITY_ISSUE})."
            " Re-run staging with the current builder."
        )
    block: dict[str, object] = {
        "criteria_positive_acs_rows": positive,
        "filled_true_rows": outcome.get("filled_true_rows"),
        "take_up_handling": None,
    }
    if positive == 0:
        return block
    handling = _recorded_ssi_take_up_handling(identity, checkpoint_dir)
    if handling is None:
        raise SystemExit(
            f"Refusing to package: {positive:,} ACS person(s) meet "
            f"{ACS_LOCAL_SSI_DISABILITY_COLUMN} after the SSI disability-criteria "
            "stage, but the run records no SSI take-up handling for ACS rows. "
            "takes_up_ssi_if_eligible would ship at the engine default True, so "
            "every one of them who passes the income and resource tests would "
            "receive SSI and ACS SSI under 65 would be overstated "
            f"({ACS_LOCAL_SSI_DISABILITY_ISSUE}). Land the ACS SSI/Medicaid "
            "take-up stage (microcosm PR #1060), then re-run --stage "
            "materialize through --stage finalize before packaging."
        )
    return {**block, "take_up_handling": handling}


def _require_acs_self_employment_identity(frame):
    """Refuse a frame whose ACS self-employment double-counts SEMP.

    Staging built before the ACS transfer zeroed donor self-employment
    components (#1380) carries them on top of SEMP, and staging built before
    it kept partnership_income at zero where SEMP already holds it (#1387)
    carries that on top too; so does any checkpoint calibrated from either.
    Materialize and calibrate check the staging frame; package checks the
    calibrated H5 it ships, so a historical checkpoint cannot reach a
    release through qa and finalize alone. Returns the passing gate.
    """

    person = frame.table("person")
    tag = spine_column("person")
    if tag not in person.columns:
        raise SystemExit(
            f"The frame has no {tag}; cannot select the ACS rows the "
            "self-employment identity covers."
        )
    gate = acs_self_employment_identity_gate(
        person,
        rows=(
            person[tag]
            .astype("string")
            .eq(ACS_2024_1YR_SPINE)
            .fillna(False)
            .to_numpy(dtype=bool)
        ),
    )
    if not gate.passed:
        double_counted = any(
            gate.details.get(key, 0) for key in _SELF_EMPLOYMENT_DOUBLE_COUNT_DETAILS
        )
        raise SystemExit(
            "ACS self-employment identity failed: "
            + "; ".join(gate.failures)
            + (
                ". Staging, or a checkpoint calibrated from staging, built before "
                "microcosm#1380 or #1387 must be rebuilt with the current ACS base "
                "builder."
                if double_counted
                else "."
            )
        )
    return gate


#: Gate detail counts that mean income counted twice, which staging built
#: before microcosm#1380 or #1387 carries; other failures (a malformed role,
#: a blank or non-numeric value) need their input fixed, not a rebuild.
_SELF_EMPLOYMENT_DOUBLE_COUNT_DETAILS = (
    "mismatched_rows",
    "blank_semp_nonzero_rows",
    "non_acs_component_rows",
    "base_and_sstb_rows",
    "partnership_on_semp_rows",
    "partnership_on_spouse_rows",
    "partnership_on_blank_semp_rows",
    "passive_without_line_32_rows",
)


#: The lane's verdict on the ESI employer premium (microcosm#454), in the
#: gate report finalize writes and package requires.
ESI_PREMIUM_GATE_NAMES = ("esi_premiums_signal", "esi_premiums_anchor")


def _esi_premium_gate_entry(gate, *, artifact_sha256: str, enforced: bool) -> dict:
    """One ESI premium verdict, bound to the artifact bytes it graded."""

    payload = acs_local_esi_premium_gate_payload(gate)
    return {
        "passed": payload["passed"],
        "failures": payload["failures"],
        "detail": payload["details"],
        "artifact_sha256": artifact_sha256,
        "enforced": enforced,
    }


def _require_esi_premium_gates(gates, *, h5_sha: str, allow_gaps: bool) -> None:
    """Refuse to package without the lane's ESI premium verdict on these bytes.

    Without ``--allow-esi-premium-gaps`` both gates must be present, passing
    and bound to the bytes being packaged, the check every other finalize
    gate gets (:func:`_require_bound_finalize_gate`). With it, each gate must
    still carry a boolean verdict bound to these bytes: a report finalized
    before the gates existed carries neither and is always refused. A red
    gate then packages only as the waiver finalize recorded (``enforced:
    false``), so the shipped report says the waiver was taken; a red gate
    finalize enforced is refused, whatever this stage's flag says.
    """

    for name in ESI_PREMIUM_GATE_NAMES:
        if not allow_gaps:
            _require_bound_finalize_gate(gates, name, h5_sha)
            continue
        gate = gates.get(name) if isinstance(gates, dict) else None
        if not isinstance(gate, dict) or not isinstance(gate.get("passed"), bool):
            raise SystemExit(
                f"The finalize gate report carries no {name} verdict "
                "(microcosm#454); an old simulation_ready summary is "
                "insufficient. Re-run --stage finalize."
            )
        if gate.get("artifact_sha256") != h5_sha:
            raise SystemExit(
                f"The {name} gate is missing its artifact binding or certifies "
                "different H5 bytes. Re-run --stage finalize against the "
                "current artifact."
            )
        if not gate["passed"] and gate.get("enforced") is not False:
            raise SystemExit(
                f"The {name} gate is red and finalize did not record a waiver "
                "for it (enforced is not false), so the report would ship a "
                "red verdict marked enforced. --allow-esi-premium-gaps at "
                "package admits only a waiver finalize recorded: re-run --stage "
                "finalize with --allow-esi-premium-gaps."
            )


@_local_gate_stage("finalize")
def do_finalize(args) -> None:
    from microcosm.build.us_runtime.hours_worked import (
        US_HOURS_WORKED_POOL_OUTPUT_COLUMNS,
    )
    from microcosm.build.us_runtime.puma_ladder import load_us_puma_ladder
    from microcosm.calibrate import TargetRegistry

    staging_summary = _stage_record(_staging_summary_path(args), "staging")
    _require_reviewed_donor_lineage(staging_summary)
    diagnostics = _stage_record(
        args.checkpoint_dir / "calibration_summary.json", "calibrate"
    )
    if not diagnostics:
        raise SystemExit(
            f"No calibration summary under {args.checkpoint_dir}; run "
            "--stage calibrate first."
        )
    identity = _verify_run_identity(args)
    _require_summary_of_staging(staging_summary, identity["staging_sha256"])
    _require_local_immigration(staging_summary)
    _require_local_dependent_income(staging_summary)
    _require_local_farm_rent_holders(staging_summary)
    _require_staging_engine(staging_summary)
    _require_current_calibration(identity, diagnostics, stage="finalize")
    if "target_roles_sha256" in identity:
        _verify_checkpoint_digests(args.checkpoint_dir, identity)
    ladder_sha = _sha256(args.ladder)
    if ladder_sha != identity.get("ladder_sha256"):
        raise SystemExit(
            f"--ladder {args.ladder} (sha {ladder_sha[:12]}…) is not the "
            "ladder the surface was materialized with "
            f"({str(identity.get('ladder_sha256'))[:12]}…)."
        )
    materialize_rss = _load_json(args.checkpoint_dir / "materialize_rss.json")
    registry_path = args.checkpoint_dir / "target_registry.json"
    roles_path = args.checkpoint_dir / TARGET_ROLES_FILENAME
    if roles_path.is_file():
        targets = json.loads(roles_path.read_text())
        cd_surface.refuse_targets_of_older_code(targets, where=TARGET_ROLES_FILENAME)
    elif registry_path.is_file():
        registry = TargetRegistry.from_json(registry_path)
        targets = [
            {"name": spec.name, "family": spec.family} for spec in registry.specs
        ]
    else:
        # Read-only compatibility for checkpoints created before the target
        # registry became the materialize-stage artifact. Current materialize
        # runs always write target_registry.json.
        targets = _load_json(args.checkpoint_dir / "targets.json") or []
    spine_qa = _stage_record(args.checkpoint_dir / "spine_qa.json", "qa")
    consumer_export = _load_json(args.checkpoint_dir / "consumer_export.json")

    # The hours gate certifies specific artifact bytes. Hash the calibrated
    # H5 before loading it, so the binding the package stage checks is the
    # bytes the gate actually evaluated, and refuse if they moved meanwhile.
    if not args.out_h5.exists():
        raise SystemExit(f"Calibrated H5 not found: {args.out_h5}.")
    hours_artifact_sha = _sha256(args.out_h5)
    _require_current_artifact(
        identity,
        consumer_export=consumer_export,
        summary=diagnostics,
        spine_qa=spine_qa or None,
        out_h5=args.out_h5,
        out_h5_sha256=hours_artifact_sha,
        stage="finalize",
    )
    frame = _load_calibrated_columns(
        args.out_h5, _finalize_columns(), _finalize_column_prefixes()
    )
    # Finalize's checks are the check run's. Each place runs its stage without
    # deciding it; finalize writes its summary and gate report, then stops
    # where an entry of these stages blocks (_decide_finalize_stages).
    stage_results: list[StageResult] = []
    local_hours_gate = _finalize_check(
        "local.hours_finalize",
        EvidenceContext(frame=frame, artifacts={"staging_summary": staging_summary}),
        stage_results,
    )
    households = frame.table("household")
    weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    load_us_puma_ladder(args.ladder)
    ladder_gate = _finalize_check(
        "local.puma_ladder",
        EvidenceContext(
            artifacts={"household": households, "household_weights": weights}
        ),
        stage_results,
    )
    block_location_gate = None
    require_block_v1_targets_ladder(staging_summary, ladder_sha)
    block_ladder = load_staging_block_ladder(
        staging_summary, getattr(args, "block_ladder", None)
    )
    # The entry applies on block_v1 staging only: its run condition, which
    # the check run takes from the location rule the staging summary records
    # (_local_gate_conditions). On legacy staging there is no block ladder,
    # and the check run records the entry not_applicable.
    if block_ladder is not None:
        block_location_gate = _finalize_check(
            "local.block_location",
            EvidenceContext(
                artifacts={"household": households, "location_ladder": block_ladder}
            ),
            stage_results,
        )
    composition = spine_composition(households, frame.table("person"), weights)
    # microcosm#765: refuse to package an artifact whose usual-weekly-hours
    # surface is the engine's constant-40 default (or otherwise out of band),
    # which silently no-ops SNAP's ABAWD and general work-requirement tests.
    # weeks_worked is dropped from the pool/ACS surface, so scope the gate to
    # the two hours columns it carries.
    hours_gate = _finalize_check(
        "local.hours_worked",
        EvidenceContext(
            frame=frame,
            artifacts={"hours_required_columns": US_HOURS_WORKED_POOL_OUTPUT_COLUMNS},
        ),
        stage_results,
    )
    # microcosm#1019: likewise refuse SNAP/TANF take-up that is missing or
    # constant (the engine-default universal take-up) on either spine, or on
    # the ACS spine this tool seeds unanchored SNAP or a TANF share out of
    # band. It reports the ACS SNAP share: materialize's SNAP stage gate
    # grades the counts (microcosm#1712).
    take_up_gate = _finalize_check(
        "local.take_up", EvidenceContext(frame=frame), stage_results
    )
    # microcosm#1020: refuse immigration labels or entry clocks that are
    # missing, all-CITIZEN or all at the engine default on either spine,
    # labels that contradict measured ACS CIT citizenship, and a file outside
    # the non-citizen, undocumented-anchor and humanitarian-stock bands
    # (microcosm#767).
    immigration_gate = _finalize_check(
        "local.immigration",
        EvidenceContext(frame=frame, artifacts={"time_period": PERIOD}),
        stage_results,
    )
    # microcosm#1021: refuse ACS disability flags that are missing, constant,
    # or not the native ACS difficulty items on the packaged bytes, or a
    # staging receipt that shows them imputed. weeks_worked is graded at
    # staging, where its blanks are the ACS universe's; the packaged file
    # carries it with the reviewed fill in those cells.
    work_disability_gate = _finalize_check(
        "local.work_disability",
        EvidenceContext(
            frame=frame,
            artifacts={
                "work_disability_receipt": staging_summary.get(
                    "acs_local_work_disability"
                ),
                "require_weeks_worked": False,
            },
        ),
        stage_results,
    )
    # microcosm#1022: refuse transferred ACS income leaves that are missing,
    # negative or carry no signal on the packaged bytes, or a staging receipt
    # that is not the complete ASEC-channel pass.
    income_gate = _finalize_check(
        "local.income_transfer",
        EvidenceContext(
            frame=frame,
            artifacts={
                "income_transfer_receipt": staging_summary.get(
                    "acs_local_income_transfer"
                )
            },
        ),
        stage_results,
    )
    # microcosm#1022: refuse ACS SSI disability criteria that are missing or
    # carry no working-age signal on the packaged bytes, or a staging receipt
    # that is not the complete SIPP-pinned pass.
    ssi_disability_gate = _finalize_check(
        "local.ssi_disability",
        EvidenceContext(
            frame=frame,
            artifacts={
                "ssi_disability_receipt": staging_summary.get(
                    "acs_local_ssi_disability"
                )
            },
        ),
        stage_results,
    )
    # microcosm#1022: refuse ACS SSI or Medicaid take-up that is missing,
    # constant or unanchored on the packaged bytes, or a materialize receipt
    # whose enforced SSI bands or Medicaid states miss their donor residuals.
    ssi_medicaid_gate = _finalize_check(
        "local.ssi_medicaid_take_up_finalize",
        EvidenceContext(
            frame=frame,
            artifacts={
                "ssi_medicaid_receipt": identity.get("acs_local_ssi_medicaid_take_up")
            },
        ),
        stage_results,
    )
    # microcosm#1022: refuse ACS SNAP reporters that are not the native
    # household FS on the packaged bytes, or a staging receipt that counts
    # other households, units or anchors.
    receipt_anchor_gate = _finalize_check(
        "local.receipt_anchors",
        EvidenceContext(
            frame=frame,
            artifacts={
                "receipt_anchors_receipt": staging_summary.get(
                    "acs_local_receipt_anchors"
                )
            },
        ),
        stage_results,
    )
    # microcosm#454: the lane's own verdict on the ESI employer premium, on
    # the calibrated bytes. The donor rows get the MEPS-IC recomputation, the
    # ACS rows are compared with them, and the anchor-universe total is held
    # to the stage's national anchor at the calibrated weights.
    esi_signal_gate = _finalize_check(
        "local.esi_premiums_signal", EvidenceContext(frame=frame), stage_results
    )
    esi_anchor_gate = _finalize_check(
        "local.esi_premiums_anchor",
        EvidenceContext(frame=frame, artifacts={"time_period": PERIOD}),
        stage_results,
    )
    # microcosm#1023: refuse ACS SPM units that keep an adult roommate or
    # other nonrelative with the reference person on the packaged bytes, or a
    # staging receipt that did not split them.
    spm_unit_gate = _finalize_check(
        "local.spm_units",
        EvidenceContext(
            frame=frame,
            artifacts={"spm_units_receipt": staging_summary.get("acs_local_spm_units")},
        ),
        stage_results,
    )
    del frame
    gc.collect()
    if _sha256(args.out_h5) != hours_artifact_sha:
        raise SystemExit(
            "The calibrated H5 changed during hours_worked_signal validation. "
            "Re-run --stage qa and --stage finalize against the current artifact."
        )

    # microcosm#1022: refuse a reviewed default fill either engine pass applied
    # without a register entry, or a declared means-tested consumer of one
    # without a harmless or known-bias note.
    fill_manifests = _checkpoint_fill_manifests(args.checkpoint_dir)
    reviewed_fill_gate = _finalize_check(
        "local.reviewed_fill_consumers_finalize",
        EvidenceContext(
            artifacts={"fill_manifests": fill_manifests, "fill_register": None}
        ),
        stage_results,
    )

    breakdown: dict[str, int] = {}
    for target in targets:
        name = target["name"]
        if target.get("role") == cd_surface.ROLE_HOLDOUT:
            key = "cd_holdout"
        elif target.get("role") == cd_surface.ROLE_SCORED_ONLY:
            key = "cd_scored_only"
        elif name.startswith("irs_soi") and (
            target.get("geography_level") == cd_surface.GEOGRAPHY_CD
        ):
            key = "soi_congressional_district"
        elif name.startswith("pop_state"):
            key = "population_state"
        elif name.startswith("pop_cd"):
            key = "population_cd"
        elif name.startswith("usda_snap") and (
            "average_monthly_households" in name or "average_monthly_persons" in name
        ):
            key = "snap_caseloads"
        elif name.startswith("usda_snap"):
            key = "snap_benefits"
        elif name.startswith("cms_medicaid"):
            key = "medicaid_enrollment"
        elif name.startswith("cms_aca"):
            # microcosm#1994: the CMS 2024 ACA rows of the aca family.
            key = "aca"
        elif name.startswith("irs_soi"):
            key = "soi"
        else:
            key = "other"
        breakdown[key] = breakdown.get(key, 0) + 1

    mass = diagnostics.get("mass_conserved_ratio", 0.0)
    gates = {
        "acs_local_hours_signal": {
            "passed": local_hours_gate.passed,
            "failures": list(local_hours_gate.failures),
            "detail": dict(local_hours_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        "us_puma_ladder_gate": {
            "passed": bool(ladder_gate.passed),
            "failures": list(ladder_gate.failures),
            "detail": dict(ladder_gate.details),
        },
        "hours_worked_signal": {
            "passed": bool(hours_gate.passed),
            "failures": list(hours_gate.failures),
            "detail": dict(hours_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        ACS_LOCAL_TAKE_UP_GATE_NAME: {
            "passed": bool(take_up_gate.passed),
            "failures": list(take_up_gate.failures),
            "detail": dict(take_up_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        ACS_LOCAL_IMMIGRATION_GATE_NAME: {
            "passed": bool(immigration_gate.passed),
            "failures": list(immigration_gate.failures),
            "detail": dict(immigration_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        ACS_LOCAL_WORK_DISABILITY_GATE_NAME: {
            "passed": bool(work_disability_gate.passed),
            "failures": list(work_disability_gate.failures),
            "detail": dict(work_disability_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        ACS_LOCAL_INCOME_TRANSFER_GATE_NAME: {
            "passed": bool(income_gate.passed),
            "failures": list(income_gate.failures),
            "detail": dict(income_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        ACS_LOCAL_SSI_DISABILITY_GATE_NAME: {
            "passed": bool(ssi_disability_gate.passed),
            "failures": list(ssi_disability_gate.failures),
            "detail": dict(ssi_disability_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME: {
            "passed": bool(ssi_medicaid_gate.passed),
            "failures": list(ssi_medicaid_gate.failures),
            "detail": dict(ssi_medicaid_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        ACS_LOCAL_RECEIPT_ANCHOR_GATE_NAME: {
            "passed": bool(receipt_anchor_gate.passed),
            "failures": list(receipt_anchor_gate.failures),
            "detail": dict(receipt_anchor_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        ACS_LOCAL_REVIEWED_FILL_CONSUMER_GATE_NAME: {
            "passed": bool(reviewed_fill_gate.passed),
            "failures": list(reviewed_fill_gate.failures),
            "detail": dict(reviewed_fill_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        ACS_LOCAL_SPM_UNIT_GATE_NAME: {
            "passed": bool(spm_unit_gate.passed),
            "failures": list(spm_unit_gate.failures),
            "detail": dict(spm_unit_gate.details),
            "artifact_sha256": hours_artifact_sha,
        },
        "calibration": {
            # The cap criterion alone is near-tautological (the solver clips
            # per-row losses at the same cap); the solve must also have
            # actually improved on the design weights and conserved mass.
            # Numeric acceptance thresholds beyond that (within-10% floors,
            # per-target error bars) are maintainer-adjudicated surface
            # policy (#398-class), recorded here rather than invented.
            "passed": bool(
                diagnostics.get("final_loss", 1.0)
                < diagnostics.get("target_loss_cap", args.target_loss_cap)
                and diagnostics.get("final_loss", 1.0)
                < diagnostics.get("initial_loss", 0.0)
                and abs(mass - 1.0) < 1e-3
            ),
            "initial_loss": diagnostics.get("initial_loss"),
            "final_loss": diagnostics.get("final_loss"),
            "fraction_within_10pct": diagnostics.get("fraction_within_10pct"),
            "effective_sample_size": diagnostics.get("effective_sample_size"),
            "ess_fraction": diagnostics.get("ess_fraction"),
            "realized_max_weight_ratio": diagnostics.get("realized_max_weight_ratio"),
            "mass_conserved_ratio": mass,
            "n_targets": diagnostics.get("n_targets"),
            "calibrated_surface": {
                "soi_mode": materialize_rss.get("soi_mode"),
                "n_targets": len(targets),
                "n_admin": materialize_rss.get("n_admin"),
                "n_population": materialize_rss.get("n_population"),
                "n_trained": diagnostics.get("n_targets"),
                "n_holdout": diagnostics.get("n_holdout_targets"),
                "n_scored_only": diagnostics.get("n_scored_only_targets"),
                "breakdown": breakdown,
                "target_matrix": materialize_rss.get("target_matrix"),
                "rung": (identity.get("sampling") or {}).get("rung"),
            },
        },
        "cd_holdout": {
            # Report-only: held-out district targets never reach the solve;
            # the comparison with the pro-rata baseline is evidence, not a
            # bound (d487 asks whether district fidelity beats pro-rata).
            "passed": True,
            "report_only": True,
            "detail": {
                key: value
                for key, value in (diagnostics.get("cd_holdout") or {}).items()
                if key != "targets"
            },
        },
        "cd_scored_only": {
            # Report-only: the district rows of the scored-only measures never
            # reach the solve, whatever the draw (microcosm#1731); like the
            # holdout's, their comparison with pro-rata is evidence, not a bound.
            "passed": True,
            "report_only": True,
            "detail": {
                key: value
                for key, value in (diagnostics.get("cd_scored_only") or {}).items()
                if key != "targets"
            },
        },
        "weight_origin": {
            "passed": True,
            "report_only": True,
            "note": (
                "Household-weight share by spine and Kish ESS over rows and "
                "over distinct households (household_spine, "
                "household_source_id), and by congressional district the "
                "weight share of the 5 heaviest rows and of the heaviest 1%, "
                "the rows holding half the weight and the donor rows' share, "
                "at design and calibrated weights."
            ),
            "detail": diagnostics.get("weight_origin"),
        },
        "esi_premiums_signal": _esi_premium_gate_entry(
            esi_signal_gate,
            artifact_sha256=hours_artifact_sha,
            enforced=not args.allow_esi_premium_gaps,
        ),
        "esi_premiums_anchor": _esi_premium_gate_entry(
            esi_anchor_gate,
            artifact_sha256=hours_artifact_sha,
            enforced=not args.allow_esi_premium_gaps,
        ),
        "input_coverage": {
            # The donor's own coverage is enforced upstream: the staging
            # driver's donor-coverage gate hard-fails before transfer, so
            # reaching finalize means it held. That says nothing about a
            # required input on the ACS spine, so the one this lane produces
            # there from a stage output, the ESI employer premium, is graded
            # on this artifact by the two gates above (microcosm#454).
            "passed": bool(esi_signal_gate.passed and esi_anchor_gate.passed),
            "binds": "donor_certified_release",
            "graded_on_artifact": list(ESI_PREMIUM_GATE_NAMES),
            "note": (
                "Input coverage is enforced on the certified donor release "
                "before transfer; the ACS spine inherits required inputs via "
                "QRF transfer. The ESI employer premium (microcosm#454) is "
                "also graded on the calibrated artifact: esi_premiums_signal "
                "and esi_premiums_anchor. ACS native GQ-housing / "
                "source-universe nulls are reviewed_limitations "
                "(calibration_blocker: false) and are NOT re-imposed on the "
                "ACS spine. Take-up draws are not "
                "transferred: ACS SNAP/TANF take-up is seeded by this tool "
                "and gated by acs_local_take_up_signal (microcosm#1019). The "
                "same stage fills the ACS rows' discretionary ABAWD exemption "
                "(a cap-based proxy: the donor's seeded 18-64 draw at the "
                "statutory-cap manifest rate, not an observed assignment), "
                "housing-assistance receipt (the transferred housing take-up "
                "flag; False in group quarters), Medicare take-up (native "
                "HINS3) and Head Start take-up (a keyed draw at the donor "
                "spine's share among ages 3-5) without the engine, gated by the "
                f"same gate ({ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE}; reviewed "
                "limitation acs_engine_free_default_fills); ACS VEH is recorded "
                "as vehicle availability only and the ACS vehicle count and "
                "value keep their default, 0 (reviewed limitation "
                "acs_household_vehicle_value_default); the other ACS "
                "take-up flags are the reviewed limitation "
                "acs_take_up_engine_defaults. "
                "Immigration "
                "labels are not transferred either: staging derives ACS "
                "ssn_card_type/immigration_status_str from native ACS fields "
                "(the card follows the status, as on the donor's rows) "
                "and years_since_us_entry on both spines, gated by "
                "acs_local_immigration_signal (microcosm#1020; reviewed "
                "limitation acs_immigration_status_method). ACS "
                "is_disabled/is_blind are not transferred: staging reads them "
                "from the native ACS difficulty items (and SSIP) on every ACS "
                "row, gated by acs_local_work_disability_signal "
                "(microcosm#1021; reviewed limitation "
                "acs_work_disability_inputs). Native ACS weeks_worked is "
                "exported: on policyengine-us 2.145.3 it is an input "
                f"({WEEKS_WORKED_INPUT_CHANGE}). ACS child support "
                "received/paid, workers' compensation, disability benefits "
                "and 401(k)/403(b)/SEP/Keogh/Roth-IRA distributions come from "
                "a separate local QRF pass on the donor's ASEC observation "
                "role, outside the shared transfer plan, gated by "
                "acs_local_income_transfer_signal "
                f"({ACS_LOCAL_INCOME_TRANSFER_ISSUE}; reviewed limitation "
                "acs_local_income_transfer). ACS "
                "meets_ssi_disability_criteria is not transferred: staging "
                "runs the donor release's archived SIPP SSI disability model "
                "on the ACS rows, with the native ACS difficulty items as its "
                "difficulty predictors, gated by "
                "acs_local_ssi_disability_signal "
                f"({ACS_LOCAL_SSI_DISABILITY_ISSUE}; reviewed limitation "
                "acs_local_ssi_disability_criteria). ACS SSI and Medicaid "
                "take-up are not transferred either: materialize assigns them "
                "on the ACS rows after an engine pre-pass, against the SSA "
                "band and CMS state counts scaled to the ACS rows' weight "
                "share, gated by acs_local_ssi_medicaid_take_up_signal "
                f"({ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE}; reviewed limitation "
                "acs_local_ssi_medicaid_take_up). ACS receives_snap is not "
                "the transfer's either: staging replaces it with native "
                "household FS on every ACS SPM unit before pooling, gated by "
                "acs_local_receipt_anchor_signal "
                f"({ACS_LOCAL_RECEIPT_ANCHOR_ISSUE}; reviewed limitation "
                "acs_snap_receipt_anchor). The inputs that remain reviewed "
                "engine-default fills are listed, with each means-tested "
                "consumer and a harmless or known-bias note, in "
                "acs_local_reviewed_fill_consumers.yaml, gated by "
                "acs_local_reviewed_fill_consumers "
                f"({ACS_LOCAL_REVIEWED_FILL_CONSUMERS_ISSUE}; reviewed limitation "
                "acs_reviewed_default_fill_consumers). ACS SPM units are not the "
                "loader's whole households: staging gives each ACS roommate "
                "and other nonrelative aged 15 or over (except a 36 a "
                "generation from an unmarried partner's age) an SPM unit of "
                "their own before the transfer, gated by "
                "acs_local_spm_unit_signal "
                f"({ACS_LOCAL_SPM_UNIT_ISSUE}; reviewed limitation "
                "acs_spm_unit_adult_nonrelatives)."
            ),
        },
        "spine_composition": {
            "passed": True,
            "note": (
                "Recorded evidence for the microcosm#403 weight-composition "
                "signature; not a pass/fail bound."
            ),
            "detail": composition,
        },
    }
    if block_location_gate is not None:
        gates["us_block_location_gate"] = {
            "passed": bool(block_location_gate.passed),
            "failures": list(block_location_gate.failures),
            "detail": dict(block_location_gate.details),
        }
    if spine_qa:
        gates["spine_ssi_qa"] = {
            "passed": True,
            "note": spine_qa.get("note"),
            "detail": spine_qa.get("per_spine"),
        }
    # Consumer-loadability: the export applied the engine-pass contract to
    # the artifact bytes, and the QA probe loaded those bytes plain.
    gates["consumer_ready"] = {
        "passed": bool(consumer_export)
        and bool(spine_qa.get("plain_consumption"))
        and spine_qa.get("artifact_sha256") is not None,
        "consumer_export": {
            key: consumer_export.get(key)
            for key in (
                "held_back_total",
                "filled_columns",
                "total_values_filled",
                "staging_sha256",
                "live_stored_inputs",
                "code",
            )
        }
        if consumer_export
        else None,
        "plain_load_proven_by": "spine_ssi_qa"
        if spine_qa.get("plain_consumption")
        else None,
        "artifact_sha256": spine_qa.get("artifact_sha256"),
    }

    # The district ESS entry is diagnostic: the check run records it and never
    # stops on it. Until its blocking is decided in the check file
    # (microcosm#1585 item 11), --district-ess-gate-blocking still makes this
    # code stop finalize on a collapse, graded at the flags' floors (below).
    gates[DISTRICT_ESS_GATE] = district_ess_collapse_gate(
        diagnostics.get("weight_origin"),
        relative_floor=args.district_ess_relative_floor,
        absolute_floor=args.district_ess_floor,
        blocking=args.district_ess_gate_blocking,
    )
    _finalize_check(
        "local.district_ess_collapse",
        EvidenceContext(
            artifacts={
                "weight_origin": diagnostics.get("weight_origin"),
                "district_ess_blocking": args.district_ess_gate_blocking,
            }
        ),
        stage_results,
    )

    limitations = finalize_reviewed_limitations(
        staging_summary,
        diagnostics,
        spine_qa,
        consumer_export=consumer_export,
        materialize_rss=materialize_rss,
    )
    limitations += state_cd_reviewed_limitations(materialize_rss)
    limitations.append(district_ess_collapse_limitation(gates[DISTRICT_ESS_GATE]))
    # The summary's blockers, in the gate report's names: each entry of
    # us/checks.json whose outcome blocks, and each check this code still
    # decides (calibration, consumer readiness and, under
    # --district-ess-gate-blocking, the district ESS gate).
    blocked = frozenset(
        entry_id for result in stage_results for entry_id in result.blocking
    )
    hard_failures = [
        name
        for name in (
            "us_puma_ladder_gate",
            "hours_worked_signal",
            "acs_local_hours_signal",
            ACS_LOCAL_TAKE_UP_GATE_NAME,
            ACS_LOCAL_IMMIGRATION_GATE_NAME,
            ACS_LOCAL_WORK_DISABILITY_GATE_NAME,
            ACS_LOCAL_INCOME_TRANSFER_GATE_NAME,
            ACS_LOCAL_SSI_DISABILITY_GATE_NAME,
            ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME,
            ACS_LOCAL_RECEIPT_ANCHOR_GATE_NAME,
            ACS_LOCAL_REVIEWED_FILL_CONSUMER_GATE_NAME,
            ACS_LOCAL_SPM_UNIT_GATE_NAME,
            "calibration",
            "consumer_ready",
        )
        if (
            _FINALIZE_GATE_ENTRIES[name] in blocked
            if name in _FINALIZE_GATE_ENTRIES
            else not gates[name]["passed"]
        )
    ]
    # Report-only unless --district-ess-gate-blocking, so it passes otherwise.
    if not gates[DISTRICT_ESS_GATE]["passed"]:
        hard_failures.append(DISTRICT_ESS_GATE)
    if _FINALIZE_GATE_ENTRIES["us_block_location_gate"] in blocked:
        hard_failures.append("us_block_location_gate")
    # microcosm#454: --allow-esi-premium-gaps waives a failure either ESI
    # premium gate measured, so a diagnostic build records the red gate and
    # goes on; the gate entries keep what was red.
    hard_failures += [
        name
        for name in ESI_PREMIUM_GATE_NAMES
        if _FINALIZE_GATE_ENTRIES[name] in blocked
    ]
    updated_summary = dict(staging_summary)
    updated_summary.update(
        {
            "calibration_applied": True,
            "engine_versions": _stage_versions("finalize"),
            "simulation_ready": not hard_failures,
            "simulation_ready_except_calibration": True,
            "simulation_readiness_blockers": hard_failures,
            "reviewed_limitations": limitations,
            "calibration_diagnostics": {
                key: value for key, value in diagnostics.items() if key != "targets"
            },
        }
    )
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(updated_summary, indent=2))
    gate_report = {
        "gates": gates,
        "reviewed_limitations": limitations,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    args.gate_report.write_text(json.dumps(gate_report, indent=2))
    blocked_message = (
        f"finalize: hard gate failure(s): {hard_failures} — see {args.gate_report}."
    )
    _decide_finalize_stages(hint=blocked_message)
    if hard_failures:
        raise SystemExit(blocked_message)
    log(f"finalize stage complete: gates green, {len(limitations)} limitations")


#: Staging settings a packaged build manifest records, so a reader can see how
#: the ACS spine was built without opening the staging summary.
_STAGING_ORCHESTRATION_KEYS = (
    "max_households",
    "n_estimators",
    "max_targets_per_fit",
    "acs_share",
    "chunksize",
    "seed",
    "geography_seed",
    "donor_channel",
)
#: Staging location settings a ``block_v1`` staging run records. A legacy
#: summary has none of them, and they are projected only when present (with
#: the run's ``household_location`` record), so a legacy build manifest's
#: ``staging_orchestration`` is unchanged.
_STAGING_LOCATION_ORCHESTRATION_KEYS = (
    "location_rule",
    "location_seed",
    "location_clones",
    "block_ladder_sha256",
)


def _require_uncapped_staging(staging_summary: dict) -> dict[str, object]:
    """Refuse to package a staging run that was capped, or cannot show it was not.

    ``tools/build_us_acs_multispine_base.py --max-households`` caps the ACS
    spine for smokes. The donor spine keeps every state and congressional
    district populated, so a capped run drops no ladder population cell and
    passes every finalize gate; without this check it packages into a release
    directory with a publish command and nothing in either manifest says it
    is a smoke. A summary that does not record the cap cannot establish that
    the spine is whole, so it is refused too.
    """

    orchestration = staging_summary.get("orchestration")
    if not isinstance(orchestration, dict) or "max_households" not in orchestration:
        raise SystemExit(
            "The staging summary does not record orchestration.max_households, "
            "so packaging cannot establish that the ACS spine is uncapped. "
            "Re-run staging with the current builder; a smoke's output must "
            "not be packaged."
        )
    cap = orchestration["max_households"]
    if cap is not None:
        raise SystemExit(
            f"The staging run was capped at {cap} ACS household(s) "
            "(--max-households); a smoke's output must not be packaged."
        )
    projected = {key: orchestration.get(key) for key in _STAGING_ORCHESTRATION_KEYS}
    projected.update(
        {
            key: orchestration[key]
            for key in _STAGING_LOCATION_ORCHESTRATION_KEYS
            if key in orchestration
        }
    )
    # A block_v1 staging run's full location record (rule, seed, clones,
    # ladders, donor-block accounting, gate) rides into the build manifest
    # with the settings above; a legacy run records none.
    household_location = staging_household_location(staging_summary)
    if household_location is not None:
        projected["household_location"] = household_location
    if "acs_family_rules" in staging_summary:
        projected["acs_family_rules"] = _family_rules(staging_summary)
    if "acs_family_links" in staging_summary:
        projected["acs_family_links"] = _family_links(staging_summary)
    return projected


def _require_recorded_soi_mode(materialize_rss: dict) -> str:
    """The SOI surface the checkpoint was materialized with, or refuse.

    Later stages never re-select targets, so the mode that counts is the one
    ``--stage materialize`` recorded, not this invocation's ``--soi-mode``.
    A checkpoint that does not record a known mode cannot say which surface
    was calibrated, and its refresh recipe could not reproduce it.
    """

    soi_mode = materialize_rss.get("soi_mode")
    if soi_mode not in SOI_MODES:
        raise SystemExit(
            f"materialize_rss.json records soi_mode={soi_mode!r}, not one of "
            f"{SOI_MODES}; packaging cannot record which SOI surface was "
            "calibrated. Re-run --stage materialize with the current tool."
        )
    return soi_mode


def _require_full_rung(identity: dict) -> dict:
    """Refuse to package a development rung, or a run that cannot show its rung.

    ``--sample-fraction`` below 1 is for development runs (DESIGN.md
    "Production US stacked spine"); a release is always full scale.
    """

    sampling = identity.get("sampling")
    if not isinstance(sampling, dict) or "sampled" not in sampling:
        raise SystemExit(
            "run_identity.json records no sampling block, so packaging cannot "
            "establish that the surface was materialized at full scale. "
            "Re-run --stage materialize with the current tool."
        )
    if sampling.get("sampled") or sampling.get("rung") != "f100":
        raise SystemExit(
            f"The checkpoint was materialized on the {sampling.get('rung')} "
            "development rung; a release is packaged only at full scale "
            "(--sample-fraction 1)."
        )
    return sampling


def _require_stored_inputs(calibrated_h5: Path) -> dict[str, object]:
    """Refuse an artifact that stores a model input the installed engine lacks.

    microcosm#1026: the ACS local-area release of 2026-09-23 records
    policyengine-us 2.2.1 as its built-with engine but stores the WIC take-up
    draw under its retired name, ``would_claim_wic``, which 2.2.1 ignores.
    :mod:`microcosm.data.stored_inputs` owns the rule and the reviewed register
    of deliberately non-variable columns. The engine is the installed
    policyengine-us, the one :func:`do_package` records as
    ``build.built_with_model_package``. Only HDF metadata is read.

    Returns the gate entry the release's gate summary records.
    """

    from microcosm.data import stored_inputs

    try:
        engine = stored_inputs.installed_us_engine()
    except ImportError as error:
        raise SystemExit(
            "Refusing to package: the installed policyengine-us cannot be "
            "imported, so the artifact cannot be checked against the engine "
            f"the release records as built-with: {error}"
        ) from error
    try:
        summary = stored_inputs.require_h5_stored_inputs(calibrated_h5, engine=engine)
    except (
        stored_inputs.StoredInputRefusalError,
        stored_inputs.StoredTableLayoutError,
    ) as error:
        raise SystemExit(f"Refusing to package: {error}") from error
    return {"passed": True, "failures": [], "engine": engine.label, **summary}


def _require_bound_finalize_gate(gates: object, name: str, h5_sha: str) -> None:
    """Refuse packaging unless the finalize report's ``name`` gate passed on
    exactly the H5 bytes being packaged.

    A report finalized before the gate existed, a failed gate, or one bound to
    other bytes (a recalibrate without re-running finalize) cannot vouch for
    the packaged surface.
    """

    gate = gates.get(name) if isinstance(gates, dict) else None
    if (
        not isinstance(gate, dict)
        or gate.get("passed") is not True
        or gate.get("artifact_sha256") != h5_sha
    ):
        raise SystemExit(
            f"Packaging requires a present, passing {name} gate bound to the "
            "packaged H5; an old simulation_ready summary is insufficient. "
            "Re-run --stage finalize against the current artifact."
        )


def _require_spm_measurement(frame) -> dict[str, object]:
    """Refuse an artifact on which an SPM measurement would crash.

    microcosm#1263: spm-calculator refuses a whole simulation's SPM measurement
    when one unit it measures has no classified adult, and every US state
    region on the 2026-09-23 release did. The gate
    (:func:`microcosm.build.us_runtime.spm_measurement_gate.check_release_spm_measurement`)
    grades the calibrated frame against the installed policyengine-us, the
    engine the release records as built-with: it measures every unit unless it
    scopes SPM by measurement universe. The gate also requires the stored SPM
    independence role to be complete. Whether the engine scopes is read from
    its variables and must agree with the publisher's reviewed register
    (``microcosm.data.contract.US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS``).

    Returns the gate entry the release's gate summary records.
    """

    from microcosm.build.us_runtime import spm_measurement_gate
    from microcosm.data import stored_inputs

    try:
        engine = stored_inputs.installed_us_engine()
    except ImportError as error:
        raise SystemExit(
            "Refusing to package: the installed policyengine-us cannot be "
            "imported, so the SPM measurement cannot be graded against the "
            f"engine the release records as built-with: {error}"
        ) from error
    scopes = spm_measurement_gate.engine_scopes_spm_universe(engine.variables)
    reviewed = us_engine_scopes_spm_universe(engine.label)
    if scopes != reviewed:
        # The publisher reads JSON only and trusts the reviewed register, so
        # the engine's behaviour and the register must agree before a verdict
        # graded on either is recorded.
        raise SystemExit(
            f"Refusing to package: {engine.label} "
            f"{'defines' if scopes else 'does not define'} "
            "spm_unit_spm_universe_status, but the reviewed register "
            "microcosm.data.contract.US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS "
            f"says it {'scopes' if reviewed else 'does not scope'} SPM "
            "measurement by universe. Read that engine's scoped threshold "
            "formulas and update the register before packaging against it."
        )
    result = spm_measurement_gate.check_release_spm_measurement(
        frame, engine_scopes_universe=scopes
    )
    if not result.passed:
        raise SystemExit(
            "Refusing to package: the SPM measurement gate failed: "
            + "; ".join(result.failures)
        )
    return {
        "passed": True,
        "failures": [],
        "engine": engine.label,
        "details": dict(result.details),
    }


def _new_release_dir(args) -> Path:
    """The release directory the package stage will write, which must not exist.

    It is named after the release, not the build (microcosm#1570), so an
    earlier package's directory under the same ``--out`` would mix two
    builds' files.
    """

    release_dir = args.out.joinpath(*RELEASE_DIR_PARTS)
    if release_dir.exists() or release_dir.is_symlink():
        raise SystemExit(
            f"{release_dir} already exists from an earlier package; remove it, "
            "or package into another --out."
        )
    return release_dir


@_local_gate_stage("package")
def do_package(
    args, *, resource_plans: Sequence[Mapping[str, object]] | None = None
) -> dict:
    """Write the release directory and its manifests.

    ``resource_plans`` are the invocations' resource plans the manifests
    record (tracker task 1.8 · 4): the command hands this stage the
    checkpoint directory's entries with its own added, which the plans file
    takes only once this stage returns; without them, the file's entries.
    """
    release_dir = _new_release_dir(args)
    diagnostics = _stage_record(
        args.checkpoint_dir / "calibration_summary.json", "calibrate"
    )
    diagnostics_status = diagnostics.get("calibration_diagnostics")
    if not isinstance(diagnostics_status, dict) or diagnostics_status.get(
        "status"
    ) not in {"available", "failed"}:
        raise SystemExit(
            "calibration_summary.json has no valid calibration_diagnostics status; "
            "run --stage calibrate with the current builder."
        )
    gate_report = _load_json(args.gate_report)
    staging_summary = _stage_record(_staging_summary_path(args), "staging")
    final_summary = _stage_record(args.out_summary, "finalize")
    held_back = _load_json(args.checkpoint_dir / "held_back_columns.json")
    null_fills = _load_json(args.checkpoint_dir / "reviewed_null_fills.json")
    materialize_rss = _load_json(args.checkpoint_dir / "materialize_rss.json")
    spine_qa = _stage_record(args.checkpoint_dir / "spine_qa.json", "qa")
    consumer_export = _load_json(args.checkpoint_dir / "consumer_export.json")
    identity = _verify_run_identity(args)
    _require_summary_of_staging(staging_summary, identity["staging_sha256"])
    if not gate_report:
        raise SystemExit("No gate report; run --stage finalize first.")
    if not final_summary.get("simulation_ready"):
        raise SystemExit(
            "Refusing to package: the finalized summary is not simulation_ready."
        )
    # Before any release directory exists: a refused smoke leaves nothing.
    staging_orchestration = _require_uncapped_staging(staging_summary)
    _require_same_family_records(_family_records(staging_summary), diagnostics)
    _require_local_immigration(staging_summary)
    _require_local_dependent_income(staging_summary)
    _require_local_farm_rent_holders(staging_summary)
    _require_staging_engine(staging_summary)
    soi_mode = _require_recorded_soi_mode(materialize_rss)
    _require_full_rung(identity)
    _require_current_calibration(identity, diagnostics, stage="package")
    _require_exact_cap_step_summary(diagnostics, stage="package")
    _require_blocking_district_ess_gate(gate_report, args)
    calibrated_h5 = Path(args.out_h5)
    if not calibrated_h5.exists():
        raise SystemExit(f"Calibrated H5 not found: {calibrated_h5}.")
    # microcosm#1026: the manifest below records the installed policyengine-us
    # as build.built_with_model_package, so the artifact may store no model
    # input that engine does not define. A refused artifact leaves nothing.
    stored_inputs_gate = _gate_entry_mapping(
        _local_check(
            "local.stored_inputs",
            EvidenceContext(artifacts={"calibrated_h5": calibrated_h5}),
        )
    )
    # microcosm#1022 (review of #1058): ACS persons the SSI disability-criteria
    # stage made criteria-positive must not ship at universal SSI take-up.
    ssi_take_up_block = _require_ssi_take_up_handling(
        staging_summary, identity, args.checkpoint_dir
    )
    log("hashing calibrated H5 …")
    h5_sha = _sha256(calibrated_h5)
    # The H5 and its evidence must come from this checkpoint's calibration;
    # a refused artifact leaves no release directory behind.
    # The gate report certifies specific artifact bytes: the QA probe
    # recorded the sha it loaded plain. Packaging different bytes (a
    # recalibrate without re-running qa+finalize) is refused.
    # Package-time evidence is REQUIRED, not conditional: absent files must
    # never read as vacuously green (a stale finalized summary could
    # otherwise pair with deleted or never-produced evidence).
    if not spine_qa:
        raise SystemExit(
            "spine_qa.json is missing or empty; the packaged bytes have no "
            "plain-consumption certification. Run --stage qa (then "
            "finalize) before packaging."
        )
    if not consumer_export:
        raise SystemExit(
            "consumer_export.json is missing or empty; the artifact's "
            "engine-pass export evidence is required. Run --stage calibrate "
            "before packaging."
        )
    qa_sha = spine_qa.get("artifact_sha256")
    if qa_sha is None:
        raise SystemExit(
            "spine_qa.json carries no artifact_sha256; the gate report "
            "cannot be bound to these bytes. Re-run --stage qa."
        )
    if qa_sha != h5_sha:
        raise SystemExit(
            "The calibrated H5 does not match the bytes the QA probe "
            f"certified ({h5_sha[:12]}… vs {str(qa_sha)[:12]}…). Re-run "
            "--stage qa and --stage finalize against the current artifact."
        )
    _require_current_artifact(
        identity,
        consumer_export=consumer_export,
        summary=diagnostics,
        spine_qa=spine_qa,
        out_h5=calibrated_h5,
        out_h5_sha256=h5_sha,
        stage="package",
    )
    _require_stage_core(final_summary, str(args.out_summary), "--stage finalize")
    # microcosm#1712: the SNAP reports QA wrote for these bytes ship beside
    # spine_qa.json; a QA run from before them records none.
    qa_snap_reports = _qa_snap_reports(args.checkpoint_dir, spine_qa)
    # microcosm#454: the lane's verdict on the ESI employer premium must be
    # in the report and bound to these bytes. A refusal leaves no release
    # directory behind.
    _require_esi_premium_gates(
        gate_report.get("gates"),
        h5_sha=h5_sha,
        allow_gaps=args.allow_esi_premium_gaps,
    )

    code = _repo_code_identity(args.allow_dirty)
    writer_dirty = _require_artifact_written_by(
        consumer_export, code, allow_dirty=args.allow_dirty
    )
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    # The build's ID; it names the build within the local-area release.
    build_id = f"{RELEASE_ID_PREFIX}-{code['sha']}-{timestamp}"

    gates = gate_report.get("gates")
    hours_gate = gates.get("hours_worked_signal") if isinstance(gates, dict) else None
    if not isinstance(hours_gate, dict) or hours_gate.get("passed") is not True:
        raise SystemExit(
            "Packaging requires a present, passing hours_worked_signal gate; "
            "an old simulation_ready summary is insufficient. Re-run --stage finalize."
        )
    if hours_gate.get("artifact_sha256") != h5_sha:
        raise SystemExit(
            "The hours_worked_signal gate is missing its artifact binding or "
            "certifies different H5 bytes. Re-run --stage finalize against the "
            "current artifact."
        )
    # microcosm#1019: a report finalized before the take-up gate existed (or
    # against other bytes) cannot vouch for the packaged ACS take-up surface.
    _require_bound_finalize_gate(gates, ACS_LOCAL_TAKE_UP_GATE_NAME, h5_sha)
    # microcosm#1020: nor, before the immigration gate existed, for the
    # packaged immigration labels and years_since_us_entry clock.
    _require_bound_finalize_gate(gates, ACS_LOCAL_IMMIGRATION_GATE_NAME, h5_sha)
    # microcosm#1021: nor, before the work/disability gate existed, for the
    # packaged native ACS disability flags.
    _require_bound_finalize_gate(gates, ACS_LOCAL_WORK_DISABILITY_GATE_NAME, h5_sha)
    # microcosm#1022: nor, before the income-transfer gate existed, for the
    # packaged ACS child support, disability and distribution income.
    _require_bound_finalize_gate(gates, ACS_LOCAL_INCOME_TRANSFER_GATE_NAME, h5_sha)
    # microcosm#1022: nor, before the SSI disability gate existed, for the
    # packaged ACS SSI disability criteria.
    _require_bound_finalize_gate(gates, ACS_LOCAL_SSI_DISABILITY_GATE_NAME, h5_sha)
    # microcosm#1022: nor, before the SSI/Medicaid take-up gate existed, for
    # the packaged ACS SSI and Medicaid take-up.
    _require_bound_finalize_gate(
        gates, ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME, h5_sha
    )
    # microcosm#1022: nor, before the receipt-anchor gate existed, for the
    # packaged ACS SNAP reporters.
    _require_bound_finalize_gate(gates, ACS_LOCAL_RECEIPT_ANCHOR_GATE_NAME, h5_sha)
    # microcosm#1022: nor, before the reviewed-fill consumer gate existed, for
    # the notes on the packaged fills.
    _require_bound_finalize_gate(
        gates, ACS_LOCAL_REVIEWED_FILL_CONSUMER_GATE_NAME, h5_sha
    )
    # microcosm#1023: nor, before the SPM-unit gate existed, for the packaged
    # ACS SPM units.
    _require_bound_finalize_gate(gates, ACS_LOCAL_SPM_UNIT_GATE_NAME, h5_sha)
    # Old summaries can say simulation_ready despite #765. Recheck the
    # actual artifact and the source-null evidence before packaging it, and
    # bind that result to the bytes being packaged: the finalize-time report
    # is copied into the release, so a checkpoint finalized before this gate
    # existed must not ship as if it had passed it.
    finalize_hours = gate_report.get("gates", {}).get("acs_local_hours_signal")
    if not isinstance(finalize_hours, dict) or finalize_hours.get("passed") is not True:
        raise SystemExit(
            "The finalize gate report carries no passing acs_local_hours_signal; "
            "an old simulation_ready summary is insufficient. Re-run --stage "
            "finalize."
        )
    artifact_frame = _load_calibrated_columns(calibrated_h5, _package_columns())
    # Historical staging can predate the donor/native work-experience gates.
    # Grade the actual final rows, even when its old summary is green.
    work_experience_gate = _local_check(
        "local.work_experience_inputs",
        EvidenceContext(
            artifacts={
                "person": artifact_frame.table("person"),
                "work_experience_label": "ACS local-area release",
            }
        ),
        hint=(
            "Rebuild staging with a complete ASEC donor and the native ACS "
            "occupation/work-experience mapping."
        ),
    )
    work_experience_rows = artifact_frame.n("person")
    # microcosm#1263: the bytes must also be measurable by the engine the
    # release records as built-with.
    spm_measurement_gate = _gate_entry_mapping(
        _local_check("local.spm_measurement", EvidenceContext(frame=artifact_frame))
    )
    # The local hours signal, and microcosm#1380, #1387: a checkpoint
    # calibrated from pre-fix staging stacks donor self-employment or
    # partnership income on SEMP; grade the bytes being packaged. Both are
    # evaluated before either stops the stage.
    package_hours_gate, self_employment_gate = _local_stage(
        "local.package_frame",
        EvidenceContext(
            frame=artifact_frame, artifacts={"staging_summary": staging_summary}
        ),
    ).verdicts.values()
    del artifact_frame
    gc.collect()
    consumer_fills = _load_json(
        args.checkpoint_dir / "consumer_reviewed_null_fills.json"
    )
    if not consumer_fills:
        raise SystemExit(
            "The per-column consumer fill ledger "
            "(consumer_reviewed_null_fills.json) is missing; the published "
            "fills must ship with their evidence."
        )
    # microcosm#1022: re-grade the manifests being packaged against the
    # register being packaged; the finalize verdict covered earlier copies.
    fill_register = load_reviewed_fill_consumer_register()
    package_fill_manifests = {
        "reviewed_null_fills.json": null_fills,
        "consumer_reviewed_null_fills.json": consumer_fills,
    }
    package_fill_gate = _local_check(
        "local.reviewed_fill_consumers_package",
        EvidenceContext(
            artifacts={
                "fill_manifests": package_fill_manifests,
                "fill_register": fill_register,
            }
        ),
    )
    # Each package entry records its verdict as the check run returned it: the
    # run stops a release candidate on a failed one before here, and a rule
    # that let one through would still be recorded as failed.
    gate_report = {
        **gate_report,
        "gates": {
            **gate_report.get("gates", {}),
            "work_experience_inputs": {
                "passed": work_experience_gate.passed,
                "failures": list(work_experience_gate.failures),
                "columns": list(US_ORG_OCCUPATION_AND_WORK_EXPERIENCE_OUTPUT_COLUMNS),
                "person_rows": work_experience_rows,
                "artifact_sha256": h5_sha,
                "checked_at_stage": "package",
            },
            "acs_local_hours_signal": {
                "passed": package_hours_gate.passed,
                "failures": list(package_hours_gate.failures),
                "detail": dict(package_hours_gate.details),
                "artifact_sha256": h5_sha,
                "checked_at_stage": "package",
            },
            ACS_SELF_EMPLOYMENT_IDENTITY_GATE_NAME: {
                "passed": self_employment_gate.passed,
                "failures": list(self_employment_gate.failures),
                "detail": dict(self_employment_gate.details),
                "artifact_sha256": h5_sha,
                "checked_at_stage": "package",
            },
            # microcosm#1034: the publisher requires this gate of every US
            # local-area release, bound to the built-with engine and to the
            # microdata sha the manifest below pins.
            US_STORED_INPUTS_EVIDENCE_KEY: {
                **stored_inputs_gate,
                "artifact_sha256": h5_sha,
                "checked_at_stage": US_LOCAL_AREA_STORED_INPUTS_STAGE,
            },
            # microcosm#1263: the publisher requires this gate of every US
            # local-area release too, bound to the same bytes.
            US_SPM_MEASUREMENT_EVIDENCE_KEY: {
                **spm_measurement_gate,
                "artifact_sha256": h5_sha,
                "checked_at_stage": US_LOCAL_AREA_SPM_MEASUREMENT_STAGE,
            },
            ACS_LOCAL_REVIEWED_FILL_CONSUMER_GATE_NAME: {
                "passed": package_fill_gate.passed,
                "failures": list(package_fill_gate.failures),
                "detail": dict(package_fill_gate.details),
                "artifact_sha256": h5_sha,
                "checked_at_stage": "package",
            },
        },
    }
    dropped_cells = identity.get("population_cells_dropped") or []
    if dropped_cells:
        raise SystemExit(
            f"The materialized surface dropped {len(dropped_cells)} ladder "
            "population cell(s); a release never ships a shrunken surface "
            "(--allow-partial-geography is for capped smokes only, and a "
            "smoke's output must not be packaged)."
        )

    def _version(package: str) -> str:
        try:
            from importlib.metadata import version

            return version(package)
        except Exception:
            return "unknown"

    donor_release = (staging_summary.get("base") or {}).get("donor_release")
    refresh_recipe = {
        "note": (
            "When the next certified national release publishes, refresh this "
            "artifact with its H5, manifest and SNAP report (keep the matching "
            "build_record.json beside the report). Replace the placeholders "
            "and review the new donor build ID before calibrate."
        ),
        "staging": staging_refresh_recipe(staging_summary),
        "release": release_refresh_recipe(
            soi_mode,
            (identity.get("cd_holdout") or {}).get("fraction"),
            penalty={key: diagnostics.get(key) for key in HISTORICAL_PENALTY},
            target_family_loss_multipliers=(diagnostics.get("target_loss") or {}).get(
                "family_multipliers"
            ),
            families=materialize_rss.get("families"),
        ),
        # The release recipe's --out is <run>/release, the artifact root.
        "publish": publication_commands(
            "<run>/release/" + "/".join(RELEASE_DIR_PARTS),
            repo_id=HF_REPO_ID,
            artifact_root="<run>/release",
        ),
    }
    refresh_recipe["release"] = county_surface.refresh_recipe(
        refresh_recipe["release"], materialize_rss
    )
    levels = materialize_rss.get("geographies")
    if levels and "--geographies" not in refresh_recipe["release"]:
        refresh_recipe["release"] += f" --geographies {shlex.quote(levels)}"
    recorded_settings = diagnostics.get("solver_settings") or {}
    for key in ("epochs", "epoch_batch", "max_weight_ratio", "target_loss_cap", "seed"):
        value = recorded_settings.get(key, diagnostics.get(key))
        if value is not None:
            flag = key.replace("_", "-")
            refresh_recipe["release"] += f" --{flag} {shlex.quote(str(value))}"
    if materialize_rss.get("hh_chunk") is not None:
        refresh_recipe["release"] += f" --hh-chunk {int(materialize_rss['hh_chunk'])}"
    county_profile = (diagnostics.get("solver_settings") or {}).get(
        "county_solver_profile"
    )
    if county_profile is not None:
        refresh_recipe["release"] += (
            f" --county-target-loss-cap {float(county_profile['target_loss_cap'])!r}"
            f" --county-max-weight-ratio {float(county_profile['max_weight_ratio'])!r}"
        )
        if county_profile.get("scope", COUNTY_CAP_SCOPE_RUN) != COUNTY_CAP_SCOPE_RUN:
            refresh_recipe["release"] += (
                f" --county-target-loss-cap-scope {county_profile['scope']}"
            )
    # Options a build asked for by name are named in the recipe; a default
    # build records none of them and its recipe is unchanged.
    if identity.get("own_investment"):
        refresh_recipe["staging"] += " --own-investment"
        refresh_recipe["release"] += " --own-investment"
    if "bounded_rent" in identity:
        refresh_recipe["release"] += " --bounded-rent"
        if " --target-loss-cap " not in refresh_recipe["release"]:
            cap = identity["bounded_rent"]["target_loss_cap"]
            refresh_recipe["release"] += f" --target-loss-cap {cap!r}"
    income = (recorded_settings.get("target_loss") or {}).get("net_income_scale")
    if income is not None:
        refresh_recipe["release"] += f" --net-income-scale-rows {income['rows']}"
        if income["cap"] is not None:
            refresh_recipe["release"] += f" --net-income-scale-cap {income['cap']!r}"
    if (recorded_settings.get("target_loss") or {}).get("rule") is not None:
        refresh_recipe["release"] += (
            f" --target-weight-rule {recorded_settings['target_loss']['weighting']}"
        )
    if recorded_settings.get("weight_bound_reference") is not None:
        refresh_recipe["release"] += (
            f" --weight-bound-reference {recorded_settings['weight_bound_reference']}"
        )
    if recorded_settings.get("l2_anchor") is not None:
        refresh_recipe["release"] += f" --l2-anchor {recorded_settings['l2_anchor']}"
        if recorded_settings.get("l2_anchor_weights_sha256") is not None:
            refresh_recipe["release"] += (
                " --l2-anchor-weights <anchor weights with sha256 "
                f"{recorded_settings['l2_anchor_weights_sha256']}>"
            )
    refresh_recipe["release"] += district_ess_refresh_flags(
        (gate_report.get("gates") or {}).get(DISTRICT_ESS_GATE)
    )

    # Both manifests are written in the tagged shape and rewritten into the
    # build-folder layout below, by rewrite_release_dir.
    resource_plans = invocation_plans(
        read_invocation_plans(args.checkpoint_dir / RESOURCE_PLANS_FILENAME)
        if resource_plans is None
        else resource_plans
    )
    stage_resource_use = stage_resource_use_block(
        _stage_resource_file(args.checkpoint_dir).entries()
    )
    stage_engines = {
        "staging": staging_summary["engine_versions"],
        "materialize": identity["engine_versions"],
        "calibrate": diagnostics["engine_versions"],
        "qa": spine_qa["engine_versions"],
        "finalize": final_summary["engine_versions"],
        "package": _stage_versions("package"),
    }
    build_manifest = {
        "stage_engine_versions": stage_engines,
        "build_id": build_id,
        "build_sha": code["sha"],
        # Dirty if either the packaging tree or the tree that wrote the
        # artifact was.
        "build_dirty": bool(code["dirty"]) or writer_dirty,
        "created_at": datetime.now(UTC).isoformat(),
        "code": {"branch": code["branch"], "repo": "microcosm"},
        "runtime": {
            "policyengine_core": stage_engines["package"]["policyengine_core"],
            "policyengine_us": _version("policyengine-us"),
            "python": sys.version.split()[0],
        },
        # Each invocation's resource plan, with the stages it finished: run
        # metadata (tracker task 1.8 · 4).
        "resource_plan": resource_plans,
        # Each stage's memory footprint and CPU time, run metadata: the
        # stages that ended before this one (microcosm.build.stage_resource_use).
        "stage_resource_use": stage_resource_use,
        "dataset": {
            "kind": "acs_local_area_multispine",
            "staging_h5_sha256": (staging_summary.get("output", {}) or {}).get(
                "sha256"
            ),
            "households": diagnostics.get("households"),
            "period": PERIOD,
            "spines": sorted((staging_summary.get("spine_totals", {}) or {}).keys())
            or ["acs_2024_1yr", "asec_puf"],
            "donor_release": donor_release,
        },
        # A summary from before the penalty settings were recorded was solved
        # with the historical ones, the only solve that existed then.
        "calibration": {
            key: diagnostics.get(key, HISTORICAL_PENALTY.get(key))
            for key in (
                "families",
                "geographies",
                "n_targets",
                "epochs",
                "max_weight_ratio",
                "l2_lambda",
                "l2_basis",
                "mass_parametrization",
                "seed",
                "target_loss",
                "final_loss",
                "fraction_within_10pct",
                "effective_sample_size",
                "ess_fraction",
                "chi_square_distance",
                "softmax_in_loop_max_cap_ratio",
                "realized_max_weight_ratio",
                "mass_conserved_ratio",
            )
        },
        "materialize": {
            "soi_mode": soi_mode,
            "soi_surface_counts": (materialize_rss.get("soi_surface") or {}).get(
                "counts"
            ),
            "target_matrix": identity.get("target_matrix"),
            "cd_holdout": identity.get("cd_holdout"),
            "cd_scored_only": identity.get("cd_scored_only"),
            "sampling": identity.get("sampling"),
            "peak_rss_gb": materialize_rss.get("materialize_peak_rss_gb"),
            "hh_chunk": materialize_rss.get("hh_chunk"),
            "engine_pass": (
                "input-schema projection (fed==input) + reviewed-null fill"
            ),
            "held_back_formula_owned": held_back.get("total"),
            "reviewed_null_columns_filled": null_fills.get("columns_filled"),
        },
        "gates": gate_report.get("gates", {}),
        "run_identity": identity,
        "staging_orchestration": staging_orchestration,
        "ssi_take_up_release_block": ssi_take_up_block,
        "reviewed_fill_consumer_register": reviewed_fill_register_summary(
            fill_register
        ),
        "refresh_recipe": refresh_recipe,
    }

    if county_profile is not None:
        build_manifest["calibration"].update(
            target_loss_cap=diagnostics["target_loss_cap"],
            county_solver_profile=county_profile,
        )

    staging_withheld = (
        staging_summary.get("withheld_native_inputs")
        or (staging_summary.get("orchestration") or {}).get("withheld_native_inputs")
        or ((staging_summary.get("orchestration") or {}).get("provenance") or {}).get(
            "withheld_native_inputs"
        )
        or {}
    )
    source_coverage = {
        "schema_version": 1,
        "note": "ACS local-area artifact coverage summary.",
        "acs_sources": staging_summary.get("acs_sources"),
        "geography_ladder": staging_summary.get("geography_ladder"),
        "transfer_coverage": staging_summary.get("transfer_coverage"),
        "donor_release": donor_release,
        "withheld_native_inputs": dict(staging_withheld)
        if isinstance(staging_withheld, dict)
        else {},
        "input_coverage_gate": gate_report.get("gates", {}).get("input_coverage"),
    }

    contract_files = {
        "build_manifest.json": build_manifest,
        "us_source_coverage.json": source_coverage,
        "gate_summary.json": gate_report,
        "held_back_columns.json": held_back,
        "reviewed_null_fills.json": null_fills,
        "run_identity.json": identity,
    }
    contract_files["spine_qa.json"] = spine_qa
    contract_files.update(qa_snap_reports)
    # The county reliability CSV ships beside its JSON (microcosm#922).
    county_files = county_surface.package_reports(
        contract_files, args.checkpoint_dir, identity
    )
    contract_files["consumer_export.json"] = consumer_export
    contract_files["consumer_reviewed_null_fills.json"] = consumer_fills
    # microcosm#1022: the notes the fills were graded against ship beside them.
    contract_files["reviewed_fill_consumer_register.json"] = fill_register
    # The check run decides its last stages and writes its results, beside
    # the checkpoint, before the release is written: a release it stops
    # leaves no directory behind.
    _finish_check_run()
    # Created only after every gate above has passed, so a refused artifact
    # leaves no release directory behind.
    release_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in contract_files.items():
        (release_dir / name).write_text(json.dumps(payload, indent=1))
    for name, text in county_files.items():
        (release_dir / name).write_text(text)
    if diagnostics_status["status"] == "available":
        source_diagnostics = args.checkpoint_dir / "calibration_diagnostics.json"
        if not source_diagnostics.is_file():
            raise SystemExit(
                "calibration_summary.json declares available diagnostics but "
                "calibration_diagnostics.json is missing."
            )
        if _sha256(source_diagnostics) != diagnostics_status.get("sha256"):
            raise SystemExit(
                "calibration_diagnostics.json no longer matches the validated "
                "digest recorded by the calibration stage."
            )
        shutil.copy2(source_diagnostics, release_dir / "calibration_diagnostics.json")

    def _artifact(path_name: str, kind: str, local: Path) -> dict:
        return {
            "kind": kind,
            "path": path_name,
            "repo_id": HF_REPO_ID,
            "revision": build_id,
            "sha256": _sha256(local),
        }

    artifacts = {
        ARTIFACT_NAME: {
            "kind": "microdata",
            "path": ARTIFACT_FILENAME,
            "repo_id": HF_REPO_ID,
            "revision": build_id,
            "sha256": h5_sha,
        },
        "gate_summary": _artifact(
            "gate_summary.json",
            "diagnostics",
            release_dir / "gate_summary.json",
        ),
        "us_source_coverage": _artifact(
            "us_source_coverage.json",
            "diagnostics",
            release_dir / "us_source_coverage.json",
        ),
    }
    if diagnostics_status["status"] == "available":
        artifacts["calibration_diagnostics"] = _artifact(
            "calibration_diagnostics.json",
            "diagnostics",
            release_dir / "calibration_diagnostics.json",
        )
    # The emitter publishes a build folder's manifests, checksum ledger and
    # declared artifacts only (microcosm#1570), so every other file written
    # above, the evidence JSON included, is declared, as the UK dense
    # assembler declares its evidence.
    for name in [*contract_files, *county_files]:
        key = Path(name).stem
        if name in county_files:
            key = Path(name).name.replace(".", "_")
        if name != "build_manifest.json" and key not in artifacts:
            artifacts[key] = _artifact(name, "diagnostics", release_dir / name)

    release_manifest = {
        "schema_version": 1,
        "data_package": {"name": "microcosm-data", "version": "0.1.0"},
        # NON-DEFAULT: this artifact claims NO default dataset slot. Its
        # release is a local-area release in releases.json, never the
        # repository's default; the build is found there by its ID.
        "default_datasets": {},
        "dataset_role": "non_default_local_area",
        "is_default": False,
        "namespace": RELEASE_NAMESPACE,
        "build": {
            "build_id": build_id,
            "stage_engine_versions": stage_engines,
            "built_at": datetime.now(UTC).isoformat(),
            "built_with_core_package": {
                "name": "policyengine-core",
                "version": stage_engines["package"]["policyengine_core"],
            },
            "built_with_model_package": {
                "name": "policyengine-us",
                "version": _version("policyengine-us"),
            },
            "resource_plan": resource_plans,
            "stage_resource_use": stage_resource_use,
        },
        "calibration_diagnostics": diagnostics_status,
        "artifacts": artifacts,
        "reviewed_limitations": gate_report.get("reviewed_limitations", []),
        "donor_release": donor_release,
        "refresh_recipe": refresh_recipe,
    }
    (release_dir / "release_manifest.json").write_text(
        json.dumps(release_manifest, indent=1)
    )

    sums = {path.name: _sha256(path) for path in sorted(release_dir.glob("*.json"))}
    sums.update({name: _sha256(release_dir / name) for name in county_files})
    sums[ARTIFACT_FILENAME] = h5_sha
    (release_dir / "sha256sums.txt").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items()))
    )
    # microcosm#1570: both manifests name the release and the build, the build's
    # details move to the release manifest's top level, each artifact gets its
    # role and loses its revision, and the ledger's lines for the two
    # manifests get their new digests.
    rewrite_release_dir(release_dir, build=build_id)

    artifact_root = args.out
    root_copy = artifact_root / ARTIFACT_FILENAME
    if root_copy.resolve() != calibrated_h5.resolve():
        if not root_copy.exists() or _sha256(root_copy) != h5_sha:
            log(f"copying calibrated H5 to artifact root {root_copy} …")
            shutil.copy2(calibrated_h5, root_copy)
    # Check the actual final artifact, including a reused copy or the no-copy
    # path. A changed source/copy must not inherit the earlier hours verdict.
    if _sha256(root_copy) != h5_sha:
        if root_copy.resolve() != calibrated_h5.resolve():
            # A refused copy must not sit where a good package puts its artifact.
            root_copy.unlink(missing_ok=True)
        raise SystemExit(
            "The packaged H5 no longer matches the hours_worked_signal artifact "
            "binding. Re-run --stage qa and --stage finalize against stable bytes."
        )
    # The release contract runs here, its data checks included (the check
    # results in gate_summary.json, the stored inputs and the SPM measurement),
    # and the build manifest records that it did, so upload runs the upload
    # checks only. A refusal leaves no package result and no publish commands;
    # the release directory stays, without the record, so upload refuses it
    # too, and it must be removed before the stage runs again into this --out.
    for contract_warning in build_checks.complete_build_checks(
        release_dir,
        command="tools/build_us_acs_local_release.py",
        artifact_root=artifact_root,
    ):
        log(f"warning: release contract: {contract_warning}")

    result = {
        "release_id": US_LOCAL_RELEASE_ID,
        "release": US_LOCAL_RELEASE_ID,
        "build": build_id,
        "release_dir": str(release_dir),
        "artifact_root": str(artifact_root),
        "root_artifact": {
            "name": ARTIFACT_FILENAME,
            "local_path": str(root_copy),
            "sha256": h5_sha,
        },
        "is_default": False,
        "files": sorted(path.name for path in release_dir.iterdir()),
        # Publishing lists the build without making it current; promoting,
        # after review, makes it the release's current build.
        **publication_commands(
            release_dir, repo_id=HF_REPO_ID, artifact_root=artifact_root
        ),
    }
    (args.out / "package_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["materialize", "calibrate", "qa", "finalize", "package", "all"],
        default="all",
    )
    parser.add_argument("--staging-h5", type=Path, required=True)
    parser.add_argument("--own-investment", action="store_true")
    parser.add_argument("--bounded-rent", action="store_true")
    parser.add_argument(
        "--staging-summary",
        type=Path,
        default=None,
        help="Staging summary JSON (default: <staging-h5>.summary.json).",
    )
    parser.add_argument("--feed", type=Path)
    parser.add_argument(
        "--feed-sha256",
        help="Required for materialize: facts_sha256 from us/chronicle_feed.json.",
    )
    parser.add_argument(
        "--donor-snap-take-up",
        type=Path,
        help=(
            "The donor release's us_snap_state_take_up.json, required by "
            "materialize: the ACS rows' SNAP take-up divides its draws by the "
            "fill factors of its fill_propensity record, and the "
            "receipt records the file's sha256 (microcosm#1712 part B)."
        ),
    )
    parser.add_argument(
        "--ladder",
        type=Path,
        default=_REPO_ROOT / "build" / "us" / "us_puma_ladder_2020.npz",
    )
    parser.add_argument(
        "--families",
        default=DEFAULT_FAMILIES,
        help=(
            "Comma-separated admin target families: snap, medicaid, soi, "
            f"{AGE_FAMILY} (Census Vintage 2025 state age groups, and in full "
            "and state_cd the ACS district age bands; microcosm#1528, "
            "microcosm#1731) "
            f"and {ACA_FAMILY} (the CMS 2024 Marketplace APTC recipients of "
            "each state, the counts the ACA take-up stage aims at; "
            "microcosm#1994) by default, and "
            f"{SSA_FAMILY} (SSA's state SSI rows; microcosm#1973) when asked for. "
            "The state population targets are the Vintage 2025 age groups' "
            "totals whatever the families (microcosm#1760)."
        ),
    )
    parser.add_argument("--geographies", default="state,cd", help="state, cd, county")
    county_surface.add_arguments(parser)
    parser.add_argument(
        "--soi-mode",
        choices=SOI_MODES,
        default=DEFAULT_SOI_MODE,
        help=(
            "SOI target surface for --stage materialize. 'state' (default) "
            "is Build O's contract: every state-geography SOI spec outside "
            "the congressional-district file. 'full' keeps every "
            "state-bearing spec, with the district file's district rows "
            "nested in the Historic Table 2 state row as in 'state_cd'. "
            "'state_cd' adds the district "
            "file's district rows to 'state' with one vintage per state "
            "concept, and holds a hash-assigned block of them out. "
            "'state_county' adds county shares of the state SOI targets "
            "(docs/us-acs-local-soi-target-surface.md). Later stages use the "
            "mode the checkpoint recorded."
        ),
    )
    parser.add_argument(
        "--cd-holdout-fraction",
        type=float,
        default=None,
        help=(
            "Share of (state x SOI concept family) district-target units held "
            "out of calibration and scored against a pro-rata baseline "
            f"(state_cd only; default {cd_surface.DEFAULT_STATE_CD_HOLDOUT_FRACTION}"
            f" there, max {cd_surface.MAX_CD_HOLDOUT_FRACTION}; 0 disables)."
        ),
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help=(
            "Development rung: sample whole staging households at this "
            f"fraction ({sorted(cd_surface.SAMPLE_RUNG_TOKENS)}), stratified "
            "by spine x district and normalized to each spine's full mass. "
            "Recorded in the run identity; package refuses anything below 1."
        ),
    )
    parser.add_argument(
        "--sample-seed", type=int, default=cd_surface.DEFAULT_SAMPLE_SEED
    )
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--epoch-batch", type=int, default=400)
    parser.add_argument("--max-weight-ratio", type=float, default=5.0)
    parser.add_argument(
        "--weight-bound-reference",
        choices=sorted(WEIGHT_BOUND_REFERENCES),
        default=WEIGHT_BOUND_OWN,
        help=(
            "What --max-weight-ratio multiplies for each household. 'own' "
            "(default) is its own starting weight, as every solve has used. "
            "'mean', 'state_mean' and 'district_mean' are one shared weight: "
            "the mean starting weight overall, or of the household's state or "
            "district, so a row that starts heavier gets no larger a bound. A "
            "row that starts above the bound is pulled down to it before the "
            "solve, which moves starting mass off the heavy rows; it changes "
            "the weights (microcosm.calibrate.weight_bound)."
        ),
    )
    parser.add_argument("--target-loss-cap", type=float, default=1.0)
    parser.add_argument(
        "--net-income-scale-rows",
        choices=("none", "rental", "net_income"),
        default="none",
        help="Use estimated gains plus losses for rental or all three state nets.",
    )
    parser.add_argument(
        "--net-income-scale-cap",
        type=float,
        help="Override the loss cap on the selected state totals only.",
    )
    parser.add_argument(
        "--county-target-loss-cap",
        type=float,
        default=COUNTY_TARGET_LOSS_CAP,
        help=(
            "Run-level loss cap when county rows are requested (default 10); "
            "overrides --target-loss-cap only for county builds."
        ),
    )
    parser.add_argument(
        "--county-target-loss-cap-scope",
        choices=COUNTY_CAP_SCOPES,
        default=COUNTY_CAP_SCOPE_RUN,
        help=(
            "Which rows --county-target-loss-cap applies to in a county build. "
            "'run' (default) is every row, as every county build has solved. "
            "'county_rows' is the county rows only: state and district rows "
            "keep --target-loss-cap. It changes the weights of a county build."
        ),
    )
    parser.add_argument(
        "--county-max-weight-ratio",
        type=float,
        default=COUNTY_MAX_WEIGHT_RATIO,
        help=(
            "Per-record weight cap for a county solve (default 5; pilot also "
            "tested 20); overrides --max-weight-ratio only for county builds."
        ),
    )
    parser.add_argument(
        "--target-family-loss-multiplier",
        action="append",
        default=[],
        metavar="FAMILY=MULTIPLIER",
        help=(
            "Multiply the loss weight of every training target in FAMILY "
            "(e.g. usda_snap=2) on top of the national release's weighting, "
            "then renormalize to mean 1 (repeatable). Calibrate fails if FAMILY "
            "matches no training target. Recorded in the solver settings, the "
            "calibration summary and the diagnostics."
        ),
    )
    parser.add_argument(
        "--target-weight-rule",
        choices=sorted(loss_weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULES),
        default=loss_weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE,
        help=(
            "The declared target loss-weight rule (microcosm.calibrate."
            "target_loss_rules). 'concept_budget' (default) is the national "
            "release's formula, which every build has used. "
            "'level_family_equal_sqrt_count' gives each geography level one "
            "equal share of the loss and each family one equal share of its "
            "level; it changes the weights. Recorded in the solver settings "
            "when it is not the default."
        ),
    )
    parser.add_argument("--l2-lambda", type=float, default=0.0)
    parser.add_argument(
        "--l2-basis",
        choices=L2_BASIS_CHOICES,
        default=HISTORICAL_PENALTY["l2_basis"],
        help=(
            "Form of the --l2-lambda penalty (microcosm.calibrate l2_basis). "
            "'record' (default) is the historical mean((w / d) ** 2); "
            "'chi_square' is GREG's design-weighted chi-square distance "
            "sum(d * (w / d - 1) ** 2) / sum(d), which pulls toward the "
            "design weights d themselves."
        ),
    )
    parser.add_argument(
        "--l2-anchor",
        default=L2_ANCHOR_INITIAL,
        help=(
            "What the --l2-lambda penalty pulls toward (microcosm.calibrate "
            "l2_anchor). 'initial' (default) is each record's own starting "
            "weight; 'uniform' is the mean starting weight. With "
            "--l2-anchor-weights it is the name of that vector, for the "
            "record (for example 'household_proportional'). It has no effect "
            "at --l2-lambda 0."
        ),
    )
    parser.add_argument(
        "--l2-anchor-weights",
        type=Path,
        default=None,
        help=(
            "A declared anchor for the --l2-lambda penalty: a .npy vector, or "
            "a .npz with 'weights' (and optionally 'household_id'), one "
            "positive weight per checkpoint household in checkpoint order. "
            "The penalty then pulls toward this design; the starting weights "
            "and the weight bound do not change. Needs a name in --l2-anchor."
        ),
    )
    parser.add_argument(
        "--mass-parametrization",
        choices=MASS_PARAMETRIZATION_CHOICES,
        default=HISTORICAL_PENALTY["mass_parametrization"],
        help=(
            "How the mass-conserving Adam solve holds the total "
            "(microcosm.calibrate mass_parametrization). 'projection' "
            "(default) is the historical per-step uniform shift; 'softmax' "
            "optimizes total * softmax(log_w), projecting exactly onto the "
            "capped simplex after every step; the summary records the largest "
            "in-loop weight over its cap (docs/calibration-l2-basis.md)."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--batch", type=int, default=county_surface.DEFAULT_MATERIALIZE_BATCH
    )
    parser.add_argument(
        "--hh-chunk",
        type=int,
        default=county_surface.DEFAULT_MATERIALIZE_HH_CHUNK,
        help=(
            "Households per engine chunk; bounds the pe-core calc-cache "
            "closure (the 1.6M single-shot jetsam class)."
        ),
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument(
        "--out-h5",
        type=Path,
        help="Calibrated artifact H5 (staging copy + calibrated weights).",
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=None,
        help="Finalized summary path (default: <out-h5>.summary.json).",
    )
    parser.add_argument(
        "--gate-report",
        type=Path,
        default=None,
        help="Gate report path (default: <checkpoint-dir>/gate_summary.json).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help=(
            "Release root for --stage package (releases/microcosm-us-2024-local/ "
            "and the dataset land here)."
        ),
    )
    parser.add_argument(
        "--block-ladder",
        type=Path,
        default=None,
        help=(
            "Relocated copy of the block ladder a --location-rule block_v1 "
            "staging run recorded (default: the path in its summary). Its "
            "sha256 must equal the recorded one; refused for a legacy run."
        ),
    )
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument(
        "--allow-esi-premium-gaps",
        action="store_true",
        help=(
            "Diagnostic escape hatch (microcosm#454): record the ESI premium "
            "gates on the calibrated artifact -- "
            "employer_sponsored_insurance_premiums absent, zero-mass, missing "
            "on the ACS spine, missing its raw ASEC coverage columns, or off "
            "the stage's national anchor -- without failing finalize or "
            "package (for example on a staging H5 built from a donor that "
            "predates the meps_esi_premiums stage). The failures are still "
            "written to the gate report. Package takes a red gate only as the "
            "waiver finalize recorded, so finalize needs the flag too. Release "
            "builds must leave this unset."
        ),
    )
    parser.add_argument(
        "--allow-partial-geography",
        action="store_true",
        help=(
            "Permit ladder population cells with no supporting household "
            "(a capped smoke shrinks the surface). Never for a release "
            "build: materialize hard-fails on dropped cells without this."
        ),
    )
    parser.add_argument(
        "--district-ess-relative-floor",
        type=float,
        default=DISTRICT_ESS_RELATIVE_FLOOR,
        help=(
            "Finalize's district ESS gate: a congressional district collapses "
            "when its calibrated Kish ESS is below this share of its "
            "design-weight Kish ESS (0 to 1; 0 turns the check off)."
        ),
    )
    parser.add_argument(
        "--district-ess-floor",
        type=float,
        default=DISTRICT_ESS_FLOOR,
        help=(
            "Finalize's district ESS gate: the floor on every congressional "
            "district's calibrated Kish ESS (0 turns the check off)."
        ),
    )
    parser.add_argument(
        "--district-ess-gate-blocking",
        action="store_true",
        help=(
            "Make the district ESS gate a hard failure at finalize, and make "
            "package refuse a gate report finalize did not block on. Off by "
            "default: the gate is recorded in gate_summary.json, the build "
            "manifest and the reviewed limitations, and passes."
        ),
    )
    host_resources.add_resource_arguments(parser)
    args = parser.parse_args(argv)
    try:
        args.target_family_loss_multipliers = (
            loss_weighting.parse_target_family_loss_multipliers(
                args.target_family_loss_multiplier
            )
        )
    except ValueError as error:
        parser.error(str(error))

    stages = (
        ["materialize", "calibrate", "qa", "finalize", "package"]
        if args.stage == "all"
        else [args.stage]
    )
    if "materialize" in stages and args.feed is None:
        parser.error("--feed is required for the materialize stage.")
    if {"calibrate", "qa", "finalize", "package"} & set(stages) and (
        args.out_h5 is None
    ):
        parser.error("--out-h5 is required for calibrate/qa/finalize/package.")
    if "package" in stages and args.out is None:
        parser.error("--out is required for the package stage.")
    if "package" in stages:
        # Refused here as well as when the package stage starts, so a run of
        # every stage stops before hours of the others.
        earlier = args.out.joinpath(*RELEASE_DIR_PARTS)
        if earlier.exists() or earlier.is_symlink():
            parser.error(
                f"{earlier} already exists from an earlier package; remove it, "
                "or package into another --out."
            )
    if args.out_h5 is not None and args.out_summary is None:
        args.out_summary = args.out_h5.with_suffix(".summary.json")
    if args.gate_report is None:
        args.gate_report = args.checkpoint_dir / "gate_summary.json"
    try:
        cd_surface.rung_token(args.sample_fraction)
    except ValueError as error:
        parser.error(str(error))
    if args.cd_holdout_fraction is not None and not (
        0.0 <= args.cd_holdout_fraction <= cd_surface.MAX_CD_HOLDOUT_FRACTION
    ):
        parser.error(
            "--cd-holdout-fraction must be in "
            f"[0, {cd_surface.MAX_CD_HOLDOUT_FRACTION}]."
        )
    if args.l2_anchor_weights is None and args.l2_anchor not in L2_ANCHOR_PRESETS:
        parser.error(
            f"--l2-anchor must be one of {L2_ANCHOR_PRESETS} unless "
            "--l2-anchor-weights gives the vector it names."
        )
    if args.l2_anchor_weights is not None and (
        args.l2_anchor in L2_ANCHOR_PRESETS or not args.l2_anchor.strip()
    ):
        parser.error(
            "--l2-anchor-weights needs a name for the vector in --l2-anchor "
            f"(not one of {L2_ANCHOR_PRESETS})."
        )
    if not 0.0 <= args.district_ess_relative_floor <= 1.0:
        parser.error("--district-ess-relative-floor must be in [0, 1].")
    if not (np.isfinite(args.district_ess_floor) and args.district_ess_floor >= 0.0):
        parser.error("--district-ess-floor must be finite and >= 0.")
    args.stages = stages
    county_surface.validate_arguments(args, parser)
    cap = args.net_income_scale_cap
    if cap is not None:
        if args.net_income_scale_rows == "none":
            parser.error("--net-income-scale-cap requires --net-income-scale-rows.")
        if not math.isfinite(cap) or cap <= 0:
            parser.error("--net-income-scale-cap must be positive and finite.")
    if args.bounded_rent and args.net_income_scale_rows != "none":
        # The rental step finds each state's reach on the default loss scale.
        parser.error("--bounded-rent needs --net-income-scale-rows none.")
    for flag in ("county_target_loss_cap", "county_max_weight_ratio"):
        value = getattr(args, flag)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{flag.replace('_', '-')} must be positive and finite.")
    _apply_county_solver_profile(args)

    return args


#: The telemetry pipeline this tool reports under.
TELEMETRY_PIPELINE = "us_acs_local_release"
#: Each invocation's resource plan, with the stages it finished, in the checkpoint
#: directory: stages can run in separate invocations on machines of their
#: own, and the package stage writes every plan into the manifests (tracker
#: task 1.8 · 4).
RESOURCE_PLANS_FILENAME = "resource_plans.json"
#: The checkpoint file that keeps each ended stage's memory footprint and CPU
#: time (microcosm.build.stage_resource_use) until ``package`` writes them to
#: the manifests: the stages may run in separate invocations.
STAGE_RESOURCE_USE_FILENAME = "stage_resource_use.json"
#: The stages in the order they run.
_STAGES_IN_ORDER = ("materialize", "calibrate", "qa", "finalize", "package")


def _stage_resource_file(checkpoint_dir: Path) -> StageResourceFile:
    """The checkpoint's figures file. A file that can't be read, or holds
    anything but a list of entries, warns and counts as none, and no stage
    stops for it: the entries are run metadata."""
    return StageResourceFile(checkpoint_dir / STAGE_RESOURCE_USE_FILENAME)


def _report_local_pool(telemetry, stage_name: str, record: dict[str, object]) -> None:
    """Send one of materialize's pools' record to telemetry, as progress of
    the ``materialize`` stage, under ``pool_records`` by the pool's stage
    name, the detail every US pool planned when it starts reports under
    (``stage_cost_readings.POOL_RECORDS_DETAIL``): its plan before its work
    starts, and its plan and the pool's report once it has closed. The
    per-stage cost model's reader takes each pool's reading from them
    (tracker task 3.1 · 2). The record is run metadata: when telemetry
    cannot take it, the stage goes on with a warning."""
    message = (
        f"Planned where the {stage_name} pool's work runs."
        if record.get("pool") is None
        else f"The {stage_name} pool finished."
    )
    try:
        telemetry.transition_stage(
            "materialize",
            status="progress",
            message=message,
            pool_records={stage_name: record},
        )
    except Exception as error:
        print(
            f"warning: the {stage_name} pool's record did not reach telemetry "
            f"({type(error).__name__}: {error}); the stage runs.",
            file=sys.stderr,
            flush=True,
        )


def _start_local_stage(telemetry, args, stage: str) -> None:
    """Start ``stage`` in the telemetry run.

    The checkpoint describes the stages that made its current files, so the
    entries of ``stage`` and of every stage after it, which this run replaces,
    are dropped first.
    """
    replaced = _STAGES_IN_ORDER[_STAGES_IN_ORDER.index(stage) :]
    try:
        _stage_resource_file(args.checkpoint_dir).drop_stages(replaced)
    except OSError as error:
        print(
            f"warning: {STAGE_RESOURCE_USE_FILENAME} could not be rewritten "
            f"({type(error).__name__}: {error}); the stage runs.",
            file=sys.stderr,
        )
    telemetry.transition_stage(stage)


def _checkpoint_sample(checkpoint_dir: Path) -> tuple[bool, SampleSize | None]:
    """Whether the checkpoint's run identity says what materialize drew, and
    the sample it drew (``None`` for the whole staging frame). A checkpoint
    from before development rungs records no sampling and is full-size. An
    identity that cannot be read says nothing: the stage refuses it later."""
    try:
        identity = _load_json(checkpoint_dir / "run_identity.json")
    except (OSError, ValueError):
        return False, None
    if not isinstance(identity, dict) or not identity:
        return False, None
    sampling = identity.get("sampling")
    if not isinstance(sampling, dict) or not sampling.get("sampled"):
        return True, None
    try:
        households = sampling.get("households")
        return True, SampleSize(
            fraction=float(sampling["sample_fraction"]),
            households=households if isinstance(households, int) else None,
        )
    except (KeyError, TypeError, ValueError):
        return False, None


def _staging_household_cap(args: argparse.Namespace) -> int | None:
    """The household cap the staging file was built with
    (``tools/build_us_acs_multispine_base.py --max-households``), as its
    summary's ``orchestration.max_households`` records it.

    ``None`` for an uncapped staging file, and for a summary that is missing,
    unreadable or records no cap: package refuses those
    (:func:`_require_uncapped_staging`), but materialize, calibrate, qa and
    finalize run on them, and what they read is not known here.
    """
    try:
        summary = _load_json(_staging_summary_path(args))
    except (OSError, ValueError):
        return None
    orchestration = summary.get("orchestration") if isinstance(summary, dict) else None
    cap = (
        orchestration.get("max_households") if isinstance(orchestration, dict) else None
    )
    if isinstance(cap, bool) or not isinstance(cap, int):
        return None
    return cap


def _local_resource_plan(
    args: argparse.Namespace, budget: host_resources.ResourceBudget
) -> dict[str, object]:
    """This invocation's resource plan (tracker task 1.8 · 4). A run at a
    reduced size records it, so the per-stage cost model keeps its figures
    apart from full-size runs' (tracker task 2.6 · 1):

    - a run that materializes draws at its own ``--sample-fraction``, and how
      many households that is is not known until materialize draws them;
    - a run of later stages only (calibrate, qa, finalize, package) works on
      the households an earlier materialize drew, so it records the fraction
      and households its checkpoint's run identity records, whatever its own
      ``--sample-fraction`` says;
    - a run on a staging file built with ``--max-households`` records that
      cap, which its staging summary holds, whatever its stages: every stage
      works on households drawn from that file.
    """
    sample: SampleSize | None
    known = False
    if "materialize" not in args.stages:
        known, sample = _checkpoint_sample(args.checkpoint_dir)
    if not known:
        fraction = args.sample_fraction
        sample = (
            None if fraction is None or fraction >= 1 else SampleSize(fraction=fraction)
        )
    cap = _staging_household_cap(args)
    return resource_plan(
        budget,
        options=args,
        batch_size=BatchSize("--hh-chunk", args.hh_chunk),
        sample=sample,
        household_limit=(
            None if cap is None else HouseholdLimit("staging --max-households", cap)
        ),
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if getattr(args, "bounded_rent", False) and "materialize" not in args.stages:
        _use_rental_stage(args)
    # This invocation's resource plan (tracker task 1.8 · 4): its telemetry
    # run's first event carries it, and the checkpoint directory keeps it,
    # with the stages this invocation finished, beside the other invocations'
    # for the package stage's manifests.
    plan = _local_resource_plan(args, host_resources.report_resource_budget(args))
    with program_telemetry(
        pipeline=TELEMETRY_PIPELINE,
        resource_plan=plan,
        record_stage_resources=True,
    ) as telemetry:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if telemetry.stage_resources is not None:
            # No reading listener: the manifests hold ended stages only.
            telemetry.stage_resources.add_stage_end_listener(
                _stage_resource_file(args.checkpoint_dir).add
            )
        invocation = InvocationPlans(
            args.checkpoint_dir / RESOURCE_PLANS_FILENAME,
            plan,
            telemetry_run_id=telemetry.run.run_id,
        )
        sampler = RssSampler()
        sampler.start()
        started = time.time()
        try:
            if "materialize" in args.stages:
                _start_local_stage(telemetry, args, "materialize")
                _with_rental_baseline(do_materialize)(
                    args,
                    report_pool=functools.partial(_report_local_pool, telemetry),
                )
                invocation.add(["materialize"])
            if "calibrate" in args.stages:
                _start_local_stage(telemetry, args, "calibrate")
                do_calibrate(args)
                invocation.add(["calibrate"])
            if "qa" in args.stages:
                _start_local_stage(telemetry, args, "qa")
                do_qa(args)
                invocation.add(["qa"])
            if "finalize" in args.stages:
                _start_local_stage(telemetry, args, "finalize")
                do_finalize(args)
                invocation.add(["finalize"])
            if "package" in args.stages:
                _start_local_stage(telemetry, args, "package")
                # The manifests it writes hold its own plan with the others';
                # the plans file takes the stage once it returns, so a package
                # run refused before writing anything takes nothing.
                do_package(args, resource_plans=invocation.entries_after(["package"]))
                invocation.add(["package"])
        finally:
            sampler.stop()
            sampler.join(timeout=5)
            (args.checkpoint_dir / "rss_samples.json").write_text(
                json.dumps(sampler.samples[-2000:])
            )
        log(f"DONE stages={args.stages} ({time.time() - started:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
