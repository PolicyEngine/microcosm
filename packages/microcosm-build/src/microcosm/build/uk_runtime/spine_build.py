"""Build the raw UK FRS spine Frame from pinned local tabs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import uuid
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from microcosm.build.artifact_files import file_artifact
from microcosm.build.country_spec import (
    GatesManifest,
    load_country_spec,
)
from microcosm.build.gate_battery import (
    BlockingMode,
    EvidenceContext,
    GateBatteryBlockedError,
    GateBatteryRun,
)
from microcosm.build.logbook import canonical_json_bytes
from microcosm.build.logbook_adoption import (
    AttemptState,
    append_phase,
    apply_error_verdict,
    atomic_write_json,
    error_receipt_path,
    git_code_pin,
    local_artifact_reference,
    preflight_digest,
    record_terminal_attempt,
    resolve_predecessor,
    role_pins_digest,
    sha256_argument,
    write_error_receipt,
)
from microcosm.build.observation import (
    ObservedTransform,
    StageObservation,
    StageObserver,
)
from microcosm.build.plan import StageRecord
from microcosm.build.run_outcome import classify_failure
from microcosm.build.stage_profile import (
    STAGE_PROFILE_FILENAME,
    STAGE_PROFILE_SCHEMA_VERSION,
    _load_profile_payload,
    profile_stage,
)
from microcosm.build.staging_cli import (
    add_staging_arguments,
    validate_staging_arguments,
)
from microcosm.build.staging_v2 import (
    StagingRunBundleWriterV2,
    disabled_staging_delivery,
)
from microcosm.build.telemetry_emitter import (
    LocalTelemetryEmitter,
    start_local_telemetry_emitter_service,
)
from microcosm.build.termination import BuildTerminatedError, raise_on_sigterm
from microcosm.build.uk_runtime.age_tail import UKAgeTailStageTransform
from microcosm.build.uk_runtime.aps_occupation import UKAPSOccupationStageTransform
from microcosm.build.uk_runtime.atomic_area_support import CONDITIONED_SOURCES, SYSTEMS
from microcosm.build.uk_runtime.battery_bindings import UK_GATE_REGISTRY
from microcosm.build.uk_runtime.calibration_run import (
    UK_SPINE_GATE_SCOPE,
    uk_scoped_gate_manifest,
)
from microcosm.build.uk_runtime.carers_allowance_take_up import (
    UKCarersAllowanceTakeUpStageTransform,
)
from microcosm.build.uk_runtime.cgt_asset_type import (
    uk_cgt_asset_type_stage_transform,
)
from microcosm.build.uk_runtime.cgt_imputation import uk_cgt_spine_stage_transform
from microcosm.build.uk_runtime.cgt_residential_split import (
    UKCGTResidentialSplitStageTransform,
)
from microcosm.build.uk_runtime.cgt_structure import (
    UKCGTIncidenceAnchorStageTransform,
    UKCGTIncidenceCloneStageTransform,
)
from microcosm.build.uk_runtime.cgt_support import UKCGTSupportSplitStageTransform
from microcosm.build.uk_runtime.child_benefit_take_up import (
    UKChildBenefitTakeUpStageTransform,
)
from microcosm.build.uk_runtime.childcare_copy_take_up import (
    UKChildcareCopyTakeUpStageTransform,
)
from microcosm.build.uk_runtime.company_cars import (
    UKCompanyCarsStageTransform,
)
from microcosm.build.uk_runtime.content_identity import uk_frame_content_identity
from microcosm.build.uk_runtime.country_adapter import (
    UK_SPINE_SUPPORT_REGISTER,
    UK_SYNTHETIC_SUPPORT_REGISTER,
    uk_atomic_support_register,
    uk_spine_geography_binding,
)
from microcosm.build.uk_runtime.etb_services import UKETBServicesStageTransform
from microcosm.build.uk_runtime.etb_vat import UKETBVATStageTransform
from microcosm.build.uk_runtime.frs_aging import (
    UKFRSYearAgingStageTransform,
    check_uk_frs_aging,
)
from microcosm.build.uk_runtime.frs_annual_income import (
    UKFRSAnnualIncomeStageTransform,
    load_earnings_growth,
)
from microcosm.build.uk_runtime.frs_council_tax import (
    FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN,
    SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME,
    UKFRSCouncilTaxStageTransform,
    UKScottishCouncilTaxLevelStageTransform,
    load_scottish_council_tax_level,
)
from microcosm.build.uk_runtime.frs_disability import UKFRSDisabilityStageTransform
from microcosm.build.uk_runtime.frs_education import UKFRSEducationStageTransform
from microcosm.build.uk_runtime.frs_education_grants import (
    UKFRSEducationGrantSplitStageTransform,
)
from microcosm.build.uk_runtime.frs_employment import UKFRSEmploymentStageTransform
from microcosm.build.uk_runtime.frs_household_draws import (
    UKFRSHouseholdDrawsStageTransform,
)
from microcosm.build.uk_runtime.frs_legacy_proxies import (
    UKFRSLegacyProxiesStageTransform,
)
from microcosm.build.uk_runtime.frs_person_draws import UKFRSPersonDrawsStageTransform
from microcosm.build.uk_runtime.frs_pool import (
    UKFRSPool,
    UKFRSPooledSpineTransform,
    UKFRSPooledStageTransform,
    UKFRSPooledYearRuleTransform,
    parse_frs_years,
    raw_dirs_by_vintage,
    uk_frs_pool,
)
from microcosm.build.uk_runtime.frs_relationships import (
    UKFRSRelationshipsStageTransform,
)
from microcosm.build.uk_runtime.frs_release import (
    load_uk_frs_release,
    uk_frs_anchor_vintage,
)
from microcosm.build.uk_runtime.frs_spine import (
    FRS_AREA_CONDITIONING_COLUMNS,
    FRS_TABLE_ROLE,
    UKFRSSpineStageTransform,
    uk_frs_spine_seed_frame,
)
from microcosm.build.uk_runtime.frs_take_up import UKFRSTakeUpStageTransform
from microcosm.build.uk_runtime.geographic_clones import geographic_clone_count
from microcosm.build.uk_runtime.geographic_expand import (
    GEOGRAPHIC_CLONE_LIMIT,
    UKGeographicExpandStageTransform,
)
from microcosm.build.uk_runtime.geographic_identity import (
    UKGeographicIdentityStageTransform,
)
from microcosm.build.uk_runtime.graph import (
    UK_SPINE_ASSEMBLED_FINAL_STAGE,
    uk_frs_year_source,
    uk_registry,
    uk_spine_graph,
    uk_spine_operation_inventory,
)
from microcosm.build.uk_runtime.graph_evidence import (
    add_uk_spine_gate_nodes,
    load_spine_stage_artifacts,
    materialize_blocked_spine_gate_report,
    materialize_spine_gate_reports,
    register_spine_gate_kernel,
    spine_sidecar_evidence,
)
from microcosm.build.uk_runtime.high_value_home_support import (
    UKHighValueHomeSupportStageTransform,
)
from microcosm.build.uk_runtime.isa_subscriptions import (
    UKISASubscriptionsStageTransform,
)
from microcosm.build.uk_runtime.lcfs_consumption import (
    UKLCFSConsumptionStageTransform,
)
from microcosm.build.uk_runtime.legacy_closure_take_up import (
    UKLegacyClosureTakeUpStageTransform,
)
from microcosm.build.uk_runtime.local_doctrine import (
    UK_LOCAL_CLONE_COUNT,
    UK_LOCAL_FRS_YEARS,
    UK_NATIONAL_FRS_YEARS,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    write_uk_national_frame,
)
from microcosm.build.uk_runtime.national_sampling import (
    UK_SAMPLE_RUNG_TOKENS,
    UK_SAMPLE_SEED_DEFAULT,
    UKSampledSpineRootTransform,
    sample_uk_spine_root,
)
from microcosm.build.uk_runtime.nts_bus_travel import UKNTSBusTravelStageTransform
from microcosm.build.uk_runtime.orrery_contract import (
    UK_SUMMARY_PROVIDERS,
    save_uk_graph_schema,
)
from microcosm.build.uk_runtime.pension_credit_take_up import (
    UKPensionCreditTakeUpStageTransform,
)
from microcosm.build.uk_runtime.pip_points import UKPIPPointsStageTransform
from microcosm.build.uk_runtime.private_school_attendance import (
    UKPrivateSchoolAttendanceStageTransform,
)
from microcosm.build.uk_runtime.property_components import (
    UKPropertyComponentsStageTransform,
)
from microcosm.build.uk_runtime.property_purchases import (
    UKPropertyPurchasesStageTransform,
)
from microcosm.build.uk_runtime.receipt_counts import outside_work_trees
from microcosm.build.uk_runtime.regional_uprating import (
    UKRegionalPropertyUpratingStageTransform,
)
from microcosm.build.uk_runtime.rowwise_staging import (
    close_run_blocked,
    confirm_final_commit,
)
from microcosm.build.uk_runtime.salary_sacrifice import UKSalarySacrificeStageTransform
from microcosm.build.uk_runtime.spi_band_donors import (
    UKSPIIncomeBandDonorStageTransform,
)
from microcosm.build.uk_runtime.spi_benefit_coherence import (
    UKSPIBenefitCoherenceStageTransform,
)
from microcosm.build.uk_runtime.spi_dependency import (
    UK_SPI_PUBLIC_USE_TAPE_KEY,
    uk_spi_public_use_tape_marker,
)
from microcosm.build.uk_runtime.spi_employment_shell import (
    UKSPIEmploymentShellStageTransform,
)
from microcosm.build.uk_runtime.spi_housing_shell import (
    UKSPIHousingShellStageTransform,
)
from microcosm.build.uk_runtime.spi_income import SPI_DONOR_FILENAME
from microcosm.build.uk_runtime.spi_spine import (
    UKFRSHMRCSpineLeavesStageTransform,
    UKSPIIncomeSpineStageTransform,
    UKSPISupportChannelStageTransform,
)
from microcosm.build.uk_runtime.spine_council_tax import (
    COUNCIL_TAX_FRS_BILL_COLUMN,
    UKCouncilTaxLocaliseStageTransform,
)
from microcosm.build.uk_runtime.spine_geography import (
    ATOMIC_AREA_ASSIGN_STAGE_NAME,
    UKAreaBRMAStageTransform,
    UKAtomicAreaAssignStageTransform,
    UKLocalAuthorityStageTransform,
    UKRFDRStageTransform,
    UKSPICopyAreasStageTransform,
)
from microcosm.build.uk_runtime.spine_memory_floor import (
    UK_MULTI_CLONE_SPINE_MEMORY_OPTION,
    UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB,
    uk_spine_memory_floor_applies,
    uk_spine_memory_floor_check,
)
from microcosm.build.uk_runtime.spine_posture import roster_failures, spec_roster
from microcosm.build.uk_runtime.spine_private_rent import UKPrivateRentStageTransform
from microcosm.build.uk_runtime.staging import UK_STAGING_REPOSITORY
from microcosm.build.uk_runtime.state_pension_split_stage import (
    UKStatePensionSplitStageTransform,
)
from microcosm.build.uk_runtime.student_loans import UKStudentLoansStageTransform
from microcosm.build.uk_runtime.take_up_contract import load_uk_take_up_contract
from microcosm.build.uk_runtime.trading_allowance_receipts import (
    UKTradingAllowanceReceiptsStageTransform,
)
from microcosm.build.uk_runtime.tv_licence_holding import (
    UKTVLicenceHoldingStageTransform,
)
from microcosm.build.uk_runtime.uc_capital_coherence import (
    UKUCCapitalCoherenceStageTransform,
)
from microcosm.build.uk_runtime.uc_deduction_attributes import (
    UKUCDeductionAttributesStageTransform,
)
from microcosm.build.uk_runtime.uc_housing_costs_claim import (
    UKUCHousingCostsClaimStageTransform,
)
from microcosm.build.uk_runtime.uc_limited_capability import (
    UKUCLimitedCapabilityStageTransform,
)
from microcosm.build.uk_runtime.uc_new_claimant_draw import (
    UKUCNewClaimantDrawStageTransform,
)
from microcosm.build.uk_runtime.uc_reporter_redraw import (
    UKUCReporterRedrawStageTransform,
)
from microcosm.build.uk_runtime.uc_take_up import UKUCTakeUpStageTransform
from microcosm.build.uk_runtime.was_lisa import UKWASLISAStageTransform
from microcosm.build.uk_runtime.was_wealth import UKWASWealthStageTransform
from microcosm.frame.adapters.policyengine_uk import PolicyEngineUKEngine
from microcosm.graph import (
    ContentStore,
    Kernel,
    KernelContext,
    KernelRegistry,
    KernelResult,
    compile_graph,
    run_graph,
    save_run_evidence,
)

_PIPELINE = "uk-frs-spine"
_ACTIVE_EMITTER: LocalTelemetryEmitter | None = None
_REPOSITORY = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "pyproject.toml").is_file() and (parent / "packages").is_dir()
    ),
    Path.cwd(),
)
_RUNG_NAMED_EDGE_SIGNATURE = "The least populated classes in y have only 1 member"
_RUNG_ABORT_EXIT_CODE = 3
#: The spine's geographic clone count K by default (microcosm#931): one, unless
#: ``--n-clones`` asks for another, from 1 to GEOGRAPHIC_CLONE_LIMIT. The
#: graph's geographic_expand node, the transform it runs and the engine all
#: take the count, and the node refuses a transform that makes another number
#: of clones.
_GEOGRAPHIC_CLONES = 1
#: Why a release candidate takes one clone or, on a geography-first roster,
#: the dense release's K (microcosm#931): the national line builds at one,
#: and a dense release at the local doctrine's K
#: (local_doctrine.UK_LOCAL_CLONE_COUNT).
_RELEASE_CANDIDATE_CLONES_REFUSAL = (
    "--release-candidate builds the spine at one geographic clone "
    "(--n-clones 1) or, on a geography-first roster, at the dense release's "
    f"{UK_LOCAL_CLONE_COUNT} (--n-clones {UK_LOCAL_CLONE_COUNT}; microcosm#931)."
)


def _release_candidate_recipe_refusal(
    vintages: Sequence[str], clones: int
) -> str | None:
    """Why a release-candidate spine cannot pool ``vintages`` at ``clones``
    geographic clones, or ``None`` where it can (microcosm#1765).

    A release candidate is one release line's recipe: the national line's
    FRS years at one clone, or the local line's years at the dense release's
    K on a geography-first roster (:func:`_release_candidate_clones_refusal`).
    While both lines read the same years, K alone tells them apart, as before
    pooling. Any other pair is refused before a stage runs; the refusal names
    years and clone counts only.
    """
    years = tuple(vintages)
    if years == UK_NATIONAL_FRS_YEARS == UK_LOCAL_FRS_YEARS:
        return _release_candidate_clones_refusal(clones)
    if years == UK_NATIONAL_FRS_YEARS and clones == 1:
        return None
    if years == UK_LOCAL_FRS_YEARS and clones == UK_LOCAL_CLONE_COUNT:
        return _release_candidate_clones_refusal(clones)
    return (
        "--release-candidate builds a release line's recipe: the national FRS "
        f"years {list(UK_NATIONAL_FRS_YEARS)} at --n-clones 1, or the local FRS "
        f"years {list(UK_LOCAL_FRS_YEARS)} at --n-clones {UK_LOCAL_CLONE_COUNT} "
        f"on a geography-first roster; this spine asks for {list(years)} at "
        f"{clones} (microcosm#1765)."
    )


def _check_static_stage_inputs(pool: UKFRSPool, stage_names: Sequence[str]) -> None:
    """Load the committed inputs later stages read, before any stage runs
    (microcosm#1765): for a pool, the ager's declaration and pins
    (:func:`~microcosm.build.uk_runtime.frs_aging.check_uk_frs_aging`) and
    each pooled year's earnings window; for any build that levels Scotland's
    council tax, the level's facts. Each is the stage's own refusal, raised
    here instead of after the stages before it."""

    if "frs_year_aging" in stage_names:
        check_uk_frs_aging(pool)
    if "frs_annual_income_spells" in stage_names:
        for vintage in pool.vintages:
            load_earnings_growth(pool.survey_year(vintage))
    if SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME in stage_names:
        load_scottish_council_tax_level()


def _frs_pool(args: argparse.Namespace) -> UKFRSPool:
    """The FRS years a spine request pools: ``--frs-years``, the anchor
    alone by default (microcosm#1765)."""

    pool = getattr(args, "frs_pool", None)
    if pool is None:
        years = getattr(args, "frs_years", None)
        pool = uk_frs_pool(parse_frs_years(years) if years else None)
    return pool


class _FRSRawDirAction(argparse.Action):
    """``--frs-raw-dir PATH`` is the anchor year's tab directory, as before
    pooling; ``--frs-raw-dir VINTAGE=PATH``, once per year, another pooled
    year's (microcosm#1765)."""

    def __call__(self, parser, namespace, values, option_string=None):
        text = str(values)
        name, separator, path = text.partition("=")
        if separator and _FRS_YEAR_NAME.fullmatch(name):
            pairs = list(getattr(namespace, "frs_raw_dirs", None) or [])
            pairs.append((name, Path(path)))
            namespace.frs_raw_dirs = pairs
        else:
            namespace.frs_raw_dir = Path(text)


#: A pooled FRS year as ``--frs-raw-dir`` names it: a vintage or survey year.
_FRS_YEAR_NAME = re.compile(r"\d{4}(?:_\d{2})?")


def _release_candidate_clones_refusal(clones: int) -> str | None:
    """Why a release-candidate spine cannot take ``clones`` geographic
    clones, or ``None`` where it can (microcosm#931).

    One clone always can. The dense release's K can only where the packaged
    UK spec's roster is geography-first
    (:func:`~microcosm.build.uk_runtime.spine_posture.roster_failures`, read
    off the spec, with no sidecar block): a dense release's clones carry its
    areas, and a spine whose stages assign none gives them no area to carry.
    So it switches on by itself once the spec declares its area stages. Every
    other count is refused. The refusal names the clone counts and what the
    roster lacks, never a row count or a value.
    """
    if clones == 1:
        return None
    if clones != UK_LOCAL_CLONE_COUNT:
        return _RELEASE_CANDIDATE_CLONES_REFUSAL
    failures = roster_failures(
        *spec_roster(load_country_spec("uk")), from_sidecar=False
    )
    if failures:
        return (
            "--release-candidate builds the spine at the dense release's "
            f"{UK_LOCAL_CLONE_COUNT} geographic clones only on a geography-first "
            "roster, one that assigns every geographic clone its area "
            "(microcosm#931); the packaged UK spec's roster lacks: "
            + "; ".join(failures)
            + "."
        )
    return None


#: The three conditioned atomic-area supports' flags, by system, in the
#: systems' order (microcosm#931): the area stages read each one's bytes as
#: the graph source sources.yaml declares the system's conditioned support
#: by (atomic_area_support.CONDITIONED_SOURCES), held to the register.
_ATOMIC_SUPPORT_FLAGS: Mapping[str, str] = {
    "uk_ew_output_area_2021": "--atomic-support-ew",
    "uk_scotland_output_area_2022": "--atomic-support-scotland",
    "uk_ni_data_zone_2021": "--atomic-support-ni",
}
if tuple(_ATOMIC_SUPPORT_FLAGS) != SYSTEMS:
    raise RuntimeError(
        "the atomic-area support flags must name every system, in order."
    )
#: The flags a release check takes a bound spine's three conditioned supports
#: under, by system, in the systems' order (microcosm#931): a dense release
#: candidate on a bound spine and the national certifier recompute the spine's
#: area definition from them. They bind nothing, so they are not the spine's
#: own ``--atomic-support-*``, which bind its area stages' supports and which
#: the dense line retired, since it takes its areas from the spine.
SPINE_SUPPORT_FLAGS: Mapping[str, str] = {
    system: flag.replace("--atomic-support-", "--spine-support-", 1)
    for system, flag in _ATOMIC_SUPPORT_FLAGS.items()
}


def _atomic_support_argument(flag: str) -> str:
    """The parsed argument's attribute for a support flag."""

    return flag.removeprefix("--").replace("-", "_")


#: Declared outputs whose nonzero share no stage record reports: the root's
#: area-conditioning carriers (frs_spine.FRS_AREA_CONDITIONING_COLUMNS), and
#: the council-tax localisation's two carriers, each bill's provenance from
#: frs_council_tax and the paid bill council_tax_localise keeps, which the
#: release boundary drops with the root's (microcosm#931). They stay out of
#: every receipt and of the sidecar's shares, whichever route built the
#: records.
_UNREPORTED_SHARE_COLUMNS = frozenset(
    (
        *FRS_AREA_CONDITIONING_COLUMNS,
        FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN,
        COUNCIL_TAX_FRS_BILL_COLUMN,
    )
)
#: The library whose version the sidecar records beside ``engine_batches``:
#: where the engine computes the frame clone by clone, private-school
#: attendance stores its own restatement of the engine's percentile rank, by
#: microdf's weighted percentile rank (microcosm#931).
_BATCHED_RESTATEMENT_DEPENDENCY = "microdf-python"


def _uk_spine_stage_names(spec) -> tuple[str, ...]:
    """Derive the runnable manifest stages from graph ownership edges."""

    if spec.sources is None:
        raise ValueError("UK country spec has no source stages.")
    declared = {stage.stage for stage in spec.sources.stages}
    compiled = compile_graph(uk_spine_graph(spec))
    ordered = tuple(node_id for node_id in compiled.order if node_id in declared)
    if set(ordered) != declared:
        raise ValueError(
            "UK spine graph and manifest stage roster disagree: "
            f"graph={list(ordered)!r}, manifest={sorted(declared)!r}."
        )
    return ordered


def _rung_sample_fraction(value: str) -> float:
    """CLI rung policy (#624) over the permissive library validator."""

    try:
        fraction = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"sample fraction must be a number; got {value!r}."
        ) from error
    if fraction not in UK_SAMPLE_RUNG_TOKENS:
        raise argparse.ArgumentTypeError(
            "sample fraction must be one of 0.01, 0.10, or 1.0 (the #624 rungs)."
        )
    return fraction


def _clone_count_argument(value: str) -> int:
    """``--n-clones``: a whole number from 1 to the copy-id field's bound."""

    refusal = (
        "--n-clones must be a whole number from 1 to "
        f"{GEOGRAPHIC_CLONE_LIMIT}, the geographic_support copy-id field's bound."
    )
    try:
        clones = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(refusal) from error
    if not 1 <= clones <= GEOGRAPHIC_CLONE_LIMIT:
        raise argparse.ArgumentTypeError(refusal)
    return clones


def _memory_floor_argument(value: str) -> float:
    """``--min-memory-gib``: a finite number of GiB, zero or less for none."""

    try:
        floor = float(value)
    except ValueError:
        floor = math.nan
    if not math.isfinite(floor):
        raise argparse.ArgumentTypeError(
            f"{UK_MULTI_CLONE_SPINE_MEMORY_OPTION} must be a finite number of GiB "
            "(0 for none)"
        )
    return floor


def _require_memory_floor(args: argparse.Namespace) -> None:
    """Refuse a full-sample spine of several clones on too little memory.

    Held before any input is read, on the spine build's own command and on a
    dense build's spine request (microcosm#1815). The refusal names the
    figure, its source and the floor; it reads no data.
    """

    if not uk_spine_memory_floor_applies(
        clones=args.n_clones,
        sample_fraction=args.sample_fraction,
        synthetic=args.synthetic_fixture_dir is not None,
    ):
        return
    floor = getattr(args, "min_memory_gib", UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB)
    verdict = uk_spine_memory_floor_check(floor)
    if not verdict.passed:
        raise ValueError(
            f"A full-sample spine of {args.n_clones} geographic clones is held to "
            f"a memory floor: {verdict.detail}."
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the deterministic UK FRS spine from pinned raw tabs. Every "
            "stochastic stage draws identity-keyed from seeds declared in the "
            "manifest, so two runs from the same inputs are payload-identical."
        )
    )
    parser.add_argument(
        "--frs-raw-dir",
        action=_FRSRawDirAction,
        help=(
            "Directory containing the licensed FRS tab files of the anchor year "
            "(2024-25). A pooled build names each other year's directory as "
            "VINTAGE=PATH, once per year (microcosm#1765)."
        ),
    )
    parser.add_argument(
        "--frs-years",
        nargs="+",
        default=None,
        help=(
            "The pinned FRS vintages (2022_23) or survey years (2022) the "
            "spine pools, the anchor among them (default: the anchor alone; "
            "microcosm#1765). Each year is read with its own rules and holds "
            "an equal share of the anchor year's weighted persons."
        ),
    )
    parser.add_argument(
        "--spine-h5",
        type=Path,
        required=True,
        help="Output H5 path for the raw FRS spine Frame.",
    )
    parser.add_argument(
        "--spi-tab",
        type=Path,
        help=f"Pinned local SPI Public Use Tape ({SPI_DONOR_FILENAME}) path.",
    )
    parser.add_argument(
        "--hmrc-ods",
        type=Path,
        help="Pinned local HMRC collated ODS path.",
    )
    parser.add_argument(
        "--synthetic-fixture-dir",
        type=Path,
        help=(
            "Data-only UK spine fixture source for non-release integration testing. "
            "Requires --smoke and cannot be combined with licensed input options."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Optional directory for a copy of the completed spine checkpoint.",
    )
    parser.add_argument(
        "--sample-fraction",
        type=_rung_sample_fraction,
        default=1.0,
        help=(
            "Scale-ladder rung (#624): 0.01 smoke, 0.10 dev, or 1.0 full. "
            "Below 1.0 the raw FRS spine is sampled immediately after ingest, "
            "renormalized to full household mass, and treated as a receipt."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Mark the output as non-release and stop after spine and telemetry "
            "verification. Combine with --sample-fraction 0.01 for a small "
            "licensed-data run, or use the complete synthetic fixture in tests."
        ),
    )
    parser.add_argument(
        "--release-candidate",
        action="store_true",
        help=(
            "Evaluate the spine battery at release-candidate strictness: "
            "evidence_absent gaps block instead of being tolerated. Explicit "
            "by design - a full-scale developer build is not a release "
            "candidate unless the caller says so."
        ),
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=UK_SAMPLE_SEED_DEFAULT,
        help=f"Raw FRS spine sampling seed (default: {UK_SAMPLE_SEED_DEFAULT}).",
    )
    parser.add_argument(
        "--n-clones",
        type=_clone_count_argument,
        default=_GEOGRAPHIC_CLONES,
        help=(
            "Geographic clones of every FRS household, from 1 to "
            f"{GEOGRAPHIC_CLONE_LIMIT} (default: {_GEOGRAPHIC_CLONES}; "
            "microcosm#931). The geographic_expand stage makes them after the "
            "stages that read the raw FRS tables, each at an equal share of its "
            "household's weight, and every later engine call runs clone by "
            "clone. A release candidate takes one, or the dense release's "
            f"{UK_LOCAL_CLONE_COUNT} on a geography-first roster."
        ),
    )
    parser.add_argument(
        UK_MULTI_CLONE_SPINE_MEMORY_OPTION,
        type=_memory_floor_argument,
        default=UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB,
        help=(
            "The memory floor in GiB of a full-sample spine of more than one "
            f"geographic clone (default {UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB:g}, "
            "above the 15-clone spine's measured peak; 0 for none). The build "
            "refuses, before it reads any input, a host or container that may "
            "use less (microcosm#1815). A one-clone spine, a sampled rung and "
            "the synthetic fixture are not held to it."
        ),
    )
    parser.add_argument(
        "--stage-profile-dir",
        type=Path,
        help=(
            f"Optional directory for {STAGE_PROFILE_FILENAME}: each graph "
            "node's entry, peak and exit RSS and its wall time, the spine's "
            "memory guard (microcosm#931). A node's record keeps the message of "
            "a failure it raised, so keep the directory private, outside every "
            "staged output; the build refuses one inside any git work tree."
        ),
    )
    parser.add_argument(
        "--was-tab",
        type=Path,
        help="Caller-supplied private WAS round-8 household tab for was_wealth.",
    )
    parser.add_argument(
        "--was-person-tab",
        type=Path,
        help=(
            "Caller-supplied private WAS round-8 person tab for was_lisa, "
            "isa_subscriptions and company_cars (with --was-tab)."
        ),
    )
    parser.add_argument(
        "--nts-household-tab",
        type=Path,
        help="Caller-supplied private NTS household tab for nts_bus_travel.",
    )
    parser.add_argument(
        "--nts-individual-tab",
        type=Path,
        help="Caller-supplied private NTS individual tab for nts_bus_travel.",
    )
    parser.add_argument(
        "--nts-trip-tab",
        type=Path,
        help="Caller-supplied private NTS trip tab for nts_bus_travel.",
    )
    parser.add_argument(
        "--nts-stage-tab",
        type=Path,
        help="Caller-supplied private NTS stage tab for nts_bus_travel.",
    )
    parser.add_argument(
        "--nts-ticket-tab",
        type=Path,
        help="Caller-supplied private NTS ticket tab for nts_bus_travel.",
    )
    parser.add_argument(
        "--nts-vehicle-tab",
        type=Path,
        help=(
            "Caller-supplied private NTS vehicle tab for lcfs_consumption's "
            "zero-emission share by income fifth and household-paid road-fuel mix."
        ),
    )
    parser.add_argument(
        "--lcfs-hh-tab",
        type=Path,
        help="Caller-supplied private LCFS 2024-25 household tab for lcfs_consumption.",
    )
    parser.add_argument(
        "--lcfs-person-tab",
        type=Path,
        help="Caller-supplied private LCFS 2024-25 person tab for lcfs_consumption.",
    )
    parser.add_argument(
        "--etb-tab",
        type=Path,
        help="Caller-supplied private ETB 1977-2024 household tab for ETB stages.",
    )
    parser.add_argument(
        "--aps-tab",
        type=Path,
        help=(
            "Caller-supplied private APS April 2024-March 2025 person tab for "
            "aps_occupation."
        ),
    )
    for system, flag in _ATOMIC_SUPPORT_FLAGS.items():
        parser.add_argument(
            flag,
            type=Path,
            help=(
                f"Local {system} conditioned atomic-area support "
                f"({CONDITIONED_SOURCES[system]} in sources.yaml) for "
                "atomic_area_assign, rfdr, spi_copy_areas, spi_housing_shell "
                "and council_tax_localise, required when "
                "atomic_area_assign is scheduled: its SHA-256 and size must be "
                "the ones sources.yaml registers (microcosm#931)."
            ),
        )
    parser.add_argument(
        "--emit-nonzero-shares",
        type=Path,
        help="Optional JSON path for unweighted per-produced-column nonzero shares.",
    )
    parser.add_argument(
        "--logbook-prev-row-digest",
        type=sha256_argument,
        help="Optional current Logbook chain head.",
    )
    add_staging_arguments(parser, repository=UK_STAGING_REPOSITORY)
    args = parser.parse_args(argv)
    if args.sample_seed < 0:
        parser.error("sample seed must be a non-negative integer.")
    if args.smoke and args.release_candidate:
        parser.error("non-release smoke builds refuse --release-candidate.")
    args.frs_raw_dirs = list(getattr(args, "frs_raw_dirs", None) or [])
    try:
        args.frs_pool = _frs_pool(args)
    except ValueError as error:
        parser.error(str(error))
    if args.release_candidate:
        refusal = _release_candidate_recipe_refusal(
            args.frs_pool.vintages, args.n_clones
        )
        if refusal is not None:
            parser.error(refusal)
    if _is_sampled(args) and args.checkpoint_dir is not None:
        parser.error(
            "sampled spine builds refuse --checkpoint-dir; sampled artifacts "
            "cannot be reused as full-scale checkpoints."
        )
    production_inputs = {
        "--frs-raw-dir": args.frs_raw_dir,
        "--spi-tab": args.spi_tab,
        "--hmrc-ods": args.hmrc_ods,
    }
    if args.synthetic_fixture_dir is None:
        missing = [flag for flag, value in production_inputs.items() if value is None]
        if missing:
            parser.error(f"production builds require {', '.join(missing)}.")
    else:
        supplied = [
            flag for flag, value in production_inputs.items() if value is not None
        ]
        supplied.extend(
            flag
            for flag, value in (
                ("--was-tab", args.was_tab),
                ("--was-person-tab", args.was_person_tab),
                ("--nts-household-tab", args.nts_household_tab),
                ("--nts-individual-tab", args.nts_individual_tab),
                ("--nts-trip-tab", args.nts_trip_tab),
                ("--nts-stage-tab", args.nts_stage_tab),
                ("--nts-ticket-tab", args.nts_ticket_tab),
                ("--nts-vehicle-tab", args.nts_vehicle_tab),
                ("--lcfs-hh-tab", args.lcfs_hh_tab),
                ("--lcfs-person-tab", args.lcfs_person_tab),
                ("--etb-tab", args.etb_tab),
                ("--aps-tab", args.aps_tab),
            )
            if value is not None
        )
        if supplied:
            parser.error(
                "--synthetic-fixture-dir cannot be combined with licensed input "
                f"options: {', '.join(supplied)}."
            )
        supports = [
            flag
            for flag in _ATOMIC_SUPPORT_FLAGS.values()
            if getattr(args, _atomic_support_argument(flag)) is not None
        ]
        if supports:
            parser.error(
                "--synthetic-fixture-dir cannot be combined with "
                f"{', '.join(supports)}: the fixture carries its own toy "
                "conditioned supports (microcosm#931)."
            )
        if not args.smoke:
            parser.error("--synthetic-fixture-dir requires --smoke.")
    validate_staging_arguments(parser, args)
    return args


def _is_sampled(args: argparse.Namespace) -> bool:
    return args.sample_fraction != 1.0


def _sample_token(args: argparse.Namespace) -> str:
    return UK_SAMPLE_RUNG_TOKENS[args.sample_fraction]


def _validate_args(args: argparse.Namespace) -> None:
    # The parser refuses the pair too; the full build sets release_candidate
    # on a spine request it has already parsed, so the refusal holds here.
    pool = _frs_pool(args)
    if args.release_candidate:
        refusal = _release_candidate_recipe_refusal(pool.vintages, args.n_clones)
        if refusal is not None:
            raise ValueError(refusal)
    if args.synthetic_fixture_dir is not None and not pool.is_single_year:
        raise ValueError(
            "--synthetic-fixture-dir holds one FRS year; it refuses --frs-years "
            f"{list(pool.vintages)} (microcosm#1765)."
        )
    # Each pooled household's survey year is the time period less its vintage
    # ordinal (geographic_expand), which holds only while the time period is
    # the anchor's survey year: refused here, before any stage runs.
    time_period = load_uk_frs_release().time_period
    if not pool.is_single_year and time_period != str(pool.anchor_year):
        raise ValueError(
            f"A pooled spine needs the build's time period, {time_period}, to "
            f"be the anchor FRS year's survey year, {pool.anchor_year}: each "
            "pooled household's survey year is read off it (microcosm#1765)."
        )
    if args.synthetic_fixture_dir is not None:
        if not args.synthetic_fixture_dir.is_dir():
            raise ValueError(
                "--synthetic-fixture-dir must be an existing directory: "
                f"{args.synthetic_fixture_dir}"
            )
        if not (args.synthetic_fixture_dir / "fixture.json").is_file():
            raise ValueError(
                "--synthetic-fixture-dir must contain fixture.json: "
                f"{args.synthetic_fixture_dir}"
            )
    elif args.frs_raw_dir is None or not args.frs_raw_dir.is_dir():
        raise ValueError(
            f"--frs-raw-dir must be an existing directory: {args.frs_raw_dir}"
        )
    else:
        raw_dirs = raw_dirs_by_vintage(
            args.frs_raw_dir, getattr(args, "frs_raw_dirs", None) or [], pool
        )
        for vintage, path in raw_dirs.items():
            if not path.is_dir():
                raise ValueError(
                    f"--frs-raw-dir {vintage}= must be an existing directory: {path}"
                )
    if args.spine_h5.suffix != ".h5":
        raise ValueError("--spine-h5 must end with '.h5'.")
    _require_memory_floor(args)
    if args.synthetic_fixture_dir is None:
        if args.spi_tab is None or not args.spi_tab.is_file():
            raise ValueError(f"--spi-tab must be an existing file: {args.spi_tab}")
        if args.spi_tab.name != SPI_DONOR_FILENAME:
            raise ValueError(f"--spi-tab must name {SPI_DONOR_FILENAME}.")
        if args.hmrc_ods is None or not args.hmrc_ods.is_file():
            raise ValueError(f"--hmrc-ods must be an existing file: {args.hmrc_ods}")
        if args.hmrc_ods.suffix.lower() != ".ods":
            raise ValueError("--hmrc-ods must end with '.ods'.")
    paths = {
        "spine_h5": args.spine_h5,
        "build_sidecar": args.spine_h5.with_suffix(".build.json"),
        "hmrc_replay_sidecar": args.spine_h5.with_suffix(".hmrc_replay.json"),
    }
    if args.emit_nonzero_shares is not None:
        paths["emit_nonzero_shares"] = args.emit_nonzero_shares
    if args.stage_profile_dir is not None:
        _validate_stage_profile_dir(args.stage_profile_dir)
        paths["stage_profile"] = args.stage_profile_dir / STAGE_PROFILE_FILENAME
    resolved: dict[Path, str] = {}
    for label, path in paths.items():
        target = Path(path).expanduser().resolve()
        other = resolved.get(target)
        if other is not None:
            raise ValueError(f"{label} path collides with {other}: {target}.")
        resolved[target] = label


def _logbook_run_config(
    args: argparse.Namespace,
    *,
    stage_names: Sequence[str],
    artifact_pins_digest: str,
    synthetic_fixture: Mapping[str, object] | None,
) -> dict[str, object]:
    """What the Logbook's identity digest is hashed from.

    A spine of more than one geographic clone is another build, so its clone
    count joins it (microcosm#931); a one-clone build's digest stays as it
    was.
    """

    run_config: dict[str, object] = {
        "pipeline": _PIPELINE,
        "stages": list(stage_names),
        "artifact_pins_digest": artifact_pins_digest,
        "spine_h5": str(args.spine_h5),
        "synthetic_fixture": synthetic_fixture,
    }
    if args.n_clones != 1:
        run_config["geographic_clones"] = args.n_clones
    # So are pooled FRS years (microcosm#1765); one year's digest is as before.
    pool = _frs_pool(args)
    if not pool.is_single_year:
        run_config["frs_years"] = list(pool.vintages)
    return run_config


def _validate_stage_profile_dir(directory: Path) -> None:
    """Refuse a ``--stage-profile-dir`` before any node runs (microcosm#931).

    The profiler merges a node's record into ``stage_profile.json`` only once
    the node has run, so a path that is not a directory, or a profile there
    of another schema, would fail the build after its first node and lose
    that node's result. A record keeps the message of a failure its node
    raised, so the directory must also lie outside every git work tree, as
    ``receipt_counts.outside_work_trees`` holds the tools' licensed outputs:
    this checkout, another one, or this one spelled in another case on a
    case-insensitive volume. Each refusal is a fixed sentence.
    """

    target = Path(directory).expanduser().resolve()
    if target.exists() and not target.is_dir():
        raise ValueError("--stage-profile-dir must name a directory.")
    try:
        outside_work_trees(target, what="a stage profile")
    except SystemExit:
        # The wider check names the paths; this refusal stays a fixed sentence.
        raise ValueError(
            "--stage-profile-dir must lie outside every git work tree: a stage "
            "profile keeps the message of a failure its node raised, and no "
            "checkout may commit it."
        ) from None
    existing = target / STAGE_PROFILE_FILENAME
    if existing.exists():
        try:
            _load_profile_payload(existing)
        except (OSError, ValueError):
            raise ValueError(
                f"--stage-profile-dir holds a {STAGE_PROFILE_FILENAME} that is "
                "not a stage profile of schema version "
                f"{STAGE_PROFILE_SCHEMA_VERSION}, so no node's record could be "
                "added to it."
            ) from None


def _synthetic_fixture_evidence(source: Path | None) -> dict[str, object] | None:
    """Bind a non-release integration run to every file in its fixture."""

    if source is None:
        return None
    root = source.resolve()
    files = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.resolve().relative_to(root).as_posix()
        files.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            }
        )
    descriptor = json.loads((root / "fixture.json").read_text(encoding="utf-8"))
    return {
        "schema_version": descriptor.get("schema_version"),
        "file_count": len(files),
        "digest": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
    }


def _synthetic_graph_sources(source: Path) -> dict[str, Path]:
    """Resolve every split graph source to one reviewed fixture input."""

    root = source.resolve()
    descriptor = json.loads((root / "fixture.json").read_text(encoding="utf-8"))
    inputs = descriptor.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Synthetic fixture inputs must be an object.")
    names = {
        "was": "was",
        "was_person": "was_person",
        "nts_household": "nts_household",
        "nts_individual": "nts_individual",
        "nts_trip": "nts_trip",
        "nts_stage": "nts_stage",
        "nts_ticket": "nts_ticket",
        "nts_vehicle": "nts_vehicle",
        "lcfs_household": "lcfs_household",
        "lcfs_person": "lcfs_person",
        "etb": "etb",
        "aps": "aps",
        "spi": "spi_donor",
        "hmrc_income": "hmrc_income_targets",
    }
    # The toy conditioned supports, each the graph source of the id
    # sources.yaml declares its system's support under (microcosm#931).
    from microcosm.build.uk_runtime.graph_kernels import FIXTURE_SUPPORT_INPUTS

    names.update(
        {
            CONDITIONED_SOURCES[system]: name
            for system, name in FIXTURE_SUPPORT_INPUTS.items()
        }
    )
    resolved = {"frs": root}
    for role, name in names.items():
        relative = inputs.get(name)
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"Synthetic fixture inputs.{name} must be a path.")
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Synthetic fixture inputs.{name} escapes the fixture directory."
            ) from exc
        if not path.exists():
            raise ValueError(f"Synthetic fixture input {name!r} does not exist.")
        resolved[role] = path
    return resolved


def _synthetic_fixture_input(source: Path, name: str) -> Path:
    """Resolve one named fixture input without allowing path traversal."""

    root = source.resolve()
    descriptor = json.loads((root / "fixture.json").read_text(encoding="utf-8"))
    inputs = descriptor.get("inputs")
    relative = inputs.get(name) if isinstance(inputs, dict) else None
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"Synthetic fixture inputs.{name} must be a path.")
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Synthetic fixture inputs.{name} escapes the fixture directory."
        ) from exc
    if not path.exists():
        raise ValueError(f"Synthetic fixture input {name!r} does not exist.")
    return path


def _artifacts_read(
    stage, frs_vintages: Collection[str] | None = None
) -> list[Mapping[str, Any]]:
    """The stage's artifacts a build reads (microcosm#1765).

    A stage declares its raw FRS tabs once per pinned vintage; a build reads
    those of its own vintages, the anchor's by default. A stage that declares
    a single vintage (a fixture's synthetic tabs) is read whole.
    """

    frs = [a for a in stage.artifacts if a.get("role") == FRS_TABLE_ROLE]
    if len({str(a.get("vintage")) for a in frs}) <= 1:
        return list(stage.artifacts)
    vintages = {uk_frs_anchor_vintage()} if frs_vintages is None else set(frs_vintages)
    return [
        artifact
        for artifact in stage.artifacts
        if artifact.get("role") != FRS_TABLE_ROLE
        or str(artifact.get("vintage")) in vintages
    ]


def _artifact_key(artifact: Mapping[str, Any], *, by_vintage: bool) -> str | None:
    """A pinned artifact's name in the build's records: its table or file,
    an FRS tab's under its vintage when the build reads several vintages."""

    key = artifact.get("table", artifact.get("filename"))
    if key is None:
        return None
    if by_vintage and artifact.get("role") == FRS_TABLE_ROLE:
        return f"{artifact['vintage']}/{key}"
    return str(key)


def _reads_several_vintages(artifacts: Iterable[Mapping[str, Any]]) -> bool:
    return (
        len(
            {
                str(artifact.get("vintage"))
                for artifact in artifacts
                if artifact.get("role") == FRS_TABLE_ROLE
            }
        )
        > 1
    )


def _artifact_pins(
    stages, frs_vintages: Collection[str] | None = None
) -> dict[str, dict[str, object]]:
    read = {stage.stage: _artifacts_read(stage, frs_vintages) for stage in stages}
    by_vintage = _reads_several_vintages(
        artifact for artifacts in read.values() for artifact in artifacts
    )
    pins = {}
    for stage in stages:
        for artifact in read[stage.stage]:
            key = _artifact_key(artifact, by_vintage=by_vintage)
            if key is None:
                continue
            pin = {
                "locator": str(artifact["locator"]),
                "sha256": str(artifact["sha256"]),
                "size_bytes": int(artifact["size_bytes"]),
            }
            if key in pins and pins[key] != pin:
                raise ValueError(
                    f"UK source artifact {key!r} has inconsistent pins across stages."
                )
            pins[key] = pin
    return dict(sorted(pins.items()))


def _stage_artifact_pins(
    stage, frs_vintages: Collection[str] | None = None
) -> dict[str, dict[str, object]]:
    read = _artifacts_read(stage, frs_vintages)
    by_vintage = _reads_several_vintages(read)
    return {
        str(_artifact_key(artifact, by_vintage=by_vintage)): {
            "locator": str(artifact["locator"]),
            "sha256": str(artifact["sha256"]),
            "size_bytes": int(artifact["size_bytes"]),
        }
        for artifact in read
        if "table" in artifact or "filename" in artifact
    }


def _resource_pins(stages, spec) -> dict[str, str]:
    """Country-package resources the selected stages declare as inputs.

    Non-tab artifacts reference committed resources by filename; their bytes
    are hashed by load_country_spec, so the pin is the spec's recorded sha.
    """

    pins: dict[str, str] = {}
    for stage in stages:
        for artifact in stage.artifacts:
            if "resource" not in artifact:
                continue
            resource = str(artifact["resource"])
            sha256 = spec.resource_hashes.get(resource)
            if sha256 is None:
                raise ValueError(
                    f"stage {stage.stage!r} declares resource artifact "
                    f"{resource!r} which is not a declared country-package "
                    "resource."
                )
            pins[resource] = str(sha256)
    return dict(sorted(pins.items()))


def uk_spine_package_pins(
    stage_names: Sequence[str],
    *,
    spec=None,
    frs_vintages: Sequence[str] | None = None,
) -> dict[str, dict[str, object]]:
    """The pins a spine that ran ``stage_names`` records of the current
    package (microcosm#931): ``resource_pins``, each committed resource those
    stages declare by its SHA-256 as ``load_country_spec`` hashes the file,
    and ``stage_artifact_pins``, each stage's declared tables and files by
    their locator, SHA-256 and size. They are what the build sidecar's writer
    (:func:`_build_sidecar`) records, through the same helpers, so a spine
    built from this package records exactly these. ``spec`` is the packaged
    UK spec by default; a name it does not declare raises ``KeyError``.
    ``frs_vintages`` are the FRS years the spine pooled, the anchor alone by
    default (microcosm#1765).
    """

    spec = load_country_spec("uk") if spec is None else spec
    declared = spec.sources.stage_map()
    stages = [declared[str(name)] for name in stage_names]
    return {
        "resource_pins": _resource_pins(stages, spec),
        "stage_artifact_pins": {
            stage.stage: _stage_artifact_pins(stage, frs_vintages) for stage in stages
        },
    }


def _same_pin(recorded: object, expected: object) -> bool:
    """Whether a recorded pin is the expected one, value and JSON type alike
    (a size recorded as ``1.0`` is not the integer ``1``)."""

    return json.dumps(recorded, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _pin_set_failures(
    field: str, recorded: Mapping[str, object], expected: Mapping[str, object]
) -> list[str]:
    """Each entry of ``recorded`` that is not ``expected``'s, each entry
    ``expected`` has and ``recorded`` lacks, and each extra one, by name."""

    failures: list[str] = []
    for name in sorted({*recorded, *expected}):
        if name not in recorded:
            failures.append(
                f"{field}.{name} is missing, though the package declares it for "
                "the stages it ran"
            )
        elif name not in expected:
            failures.append(
                f"{field}.{name} is not one the package declares for the stages it ran"
            )
        elif not _same_pin(recorded[name], expected[name]):
            failures.append(f"{field}.{name} is not the package's pin")
    return failures


def uk_spine_package_pin_failures(
    sidecar: Mapping[str, object], *, spec=None
) -> tuple[str, ...]:
    """What a bound spine's recorded pins fail of the current package's.

    A release builds only on a spine whose declared inputs are the package's
    (microcosm#931): the spine's stages read the committed resources
    (the knots, the band mixes, the BRMA and RFDR layers, the rent
    resources, the Band D tables among them) and the declared tables and
    files, so a spine built at another commit whose resources have changed
    since carries values drawn from the old files. The sidecar's
    ``resource_pins`` and ``stage_artifact_pins`` must be, entry for entry,
    :func:`uk_spine_package_pins` of the stages it records (``stages``), so
    each of them must also be a stage the package declares. Each failure
    names the field, the stage, the resource or the artifact, and what it
    must be, never a digest, a size or a locator. The pins hold only what the
    stages declare: not the stage code or the stage declarations, not a
    resource a stage reads without declaring it, and not an artifact with
    neither a table nor a filename.
    """

    spec = load_country_spec("uk") if spec is None else spec
    stages = sidecar.get("stages") if isinstance(sidecar, Mapping) else None
    if not (isinstance(stages, list) and all(isinstance(name, str) for name in stages)):
        return ("stages is not a list of stage names",)
    declared = spec.sources.stage_map()
    failures = [
        f"stages names {name}, which the package does not declare"
        for name in stages
        if name not in declared
    ]
    # A pooled spine records its FRS years (microcosm#1765); one without the
    # record pooled the anchor alone.
    vintages = sidecar.get("frs_vintages") if isinstance(sidecar, Mapping) else None
    expected = uk_spine_package_pins(
        [name for name in stages if name in declared],
        spec=spec,
        frs_vintages=[str(v) for v in vintages] if isinstance(vintages, list) else None,
    )
    resources = sidecar.get("resource_pins")
    if isinstance(resources, Mapping):
        failures.extend(
            _pin_set_failures("resource_pins", resources, expected["resource_pins"])
        )
    else:
        failures.append("resource_pins is not a record of the resources it read")
    artifacts = sidecar.get("stage_artifact_pins")
    if not isinstance(artifacts, Mapping):
        failures.append(
            "stage_artifact_pins is not a record of its stages' declared artifacts"
        )
        return tuple(failures)
    for stage in sorted({*artifacts, *expected["stage_artifact_pins"]}):
        recorded = artifacts.get(stage)
        wanted = expected["stage_artifact_pins"].get(stage)
        if wanted is None:
            # A stage it ran that the package does not declare is named above.
            if stage not in stages:
                failures.append(f"stage_artifact_pins.{stage} is not a stage it ran")
        elif not isinstance(recorded, Mapping):
            failures.append(f"stage_artifact_pins.{stage} is missing")
        else:
            failures.extend(
                _pin_set_failures(f"stage_artifact_pins.{stage}", recorded, wanted)
            )
    return tuple(failures)


def _input_artifact_pins(stages) -> dict[str, dict[str, object]]:
    """Caller-supplied private input artifacts, pinned by role.

    Non-table, non-resource artifacts (the SPI donor tab and the HMRC ODS)
    carry their own sha256/size pins in the manifest. Binding them here puts
    the pins in the build sidecar and the Logbook input-pins digest, so two
    runs with different high-impact source inputs can never share build-side
    provenance (adversarial-review finding on #717).
    """

    pins: dict[str, dict[str, object]] = {}
    for stage in stages:
        for artifact in stage.artifacts:
            if "table" in artifact or "resource" in artifact:
                continue
            if "sha256" not in artifact:
                continue
            role = str(artifact.get("role") or artifact.get("filename") or "")
            if not role:
                raise ValueError(
                    f"stage {stage.stage!r} declares a pinned input artifact "
                    "without a role or filename."
                )
            pin = {
                "filename": str(
                    artifact.get("filename") or artifact.get("locator") or ""
                ),
                "kind": str(artifact.get("kind", "")),
                "sha256": str(artifact["sha256"]),
                "size_bytes": int(artifact["size_bytes"]),
            }
            if role in pins and pins[role] != pin:
                raise ValueError(
                    f"input artifact role {role!r} has inconsistent pins across stages."
                )
            pins[role] = pin
    return dict(sorted(pins.items()))


def _role_pins(pins: dict[str, dict[str, object]]) -> dict[str, dict[str, object]]:
    return {
        table: {
            "sha256": str(pin["sha256"]),
            "size_bytes": int(pin["size_bytes"]),
        }
        for table, pin in pins.items()
    }


def _entity_row_counts(frame) -> dict[str, int]:
    return {entity: int(len(frame.table(entity))) for entity in frame.entities}


def _rules_engine(*, clones: int | None = None) -> PolicyEngineUKEngine:
    """The pinned engine; ``clones``, the spine's clone count where the caller
    knows it, makes the engine refuse a frame carrying another clone count,
    and ``None`` refuses none (microcosm#931)."""

    try:
        import policyengine_uk  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "build_uk_frs_spine requires the microcosm-build 'uk' extra "
            "(policyengine-uk). Run: uv sync --all-packages --extra uk"
        ) from exc
    from microcosm.build.uk_runtime.hmrc_uprating import (
        assert_installed_engine_is_pinned,
    )

    assert_installed_engine_is_pinned()
    # Whether a stage's call runs clone by clone is decided from its frame,
    # never set here, and the clone count only refuses (microcosm#931), so
    # nothing about batching enters the engine identity hashed from
    # _rules_engine_provenance.
    return PolicyEngineUKEngine(clones=clones)


def _rules_engine_record(engine: object, frame) -> dict[str, object]:
    """The sidecar's ``rules_engine``: the engine's provenance and, only when
    the spine's final frame carries more than one clone, how the adapter
    runs a call over it clone by clone (``engine_batches``, its
    :meth:`batch_record`) and, beside it, the version of microdf-python
    (``microdf_python``), whose weighted percentile rank private-school
    attendance then stores in place of the engine's ("not-installed" when
    absent, as the graph binds it; microcosm#931). Read from the final frame,
    never from the calls this process ran: a resumed spine's stages that hit
    their checkpoints run no call, and it records what a fresh run does. The
    engine identity is hashed from the provenance alone, so it does not move
    with batching."""

    record = _rules_engine_provenance()
    batch_record = getattr(engine, "batch_record", None)
    batches = batch_record(frame) if callable(batch_record) else None
    if batches is not None:
        record["engine_batches"] = dict(batches)
        try:
            microdf = metadata.version(_BATCHED_RESTATEMENT_DEPENDENCY)
        except metadata.PackageNotFoundError:
            microdf = "not-installed"
        record["microdf_python"] = microdf
    return record


def _rules_engine_provenance() -> dict[str, object]:
    try:
        version = metadata.version("policyengine-uk")
    except metadata.PackageNotFoundError:
        return {"package": "policyengine-uk", "version": "unavailable"}
    provenance: dict[str, object] = {"package": "policyengine-uk", "version": version}
    direct_install = _direct_install("policyengine-uk")
    if direct_install is not None:
        # A release installed from an index writes no direct_url.json
        # (PEP 610), so its provenance, and the engine identity hashed from
        # it, stay as they were.
        provenance["direct_install"] = direct_install
    return provenance


def _direct_install(package: str) -> dict[str, object] | None:
    """What PEP 610's ``direct_url.json`` records of a URL install, or None.

    A git install of an engine pull request carries a release's version
    string, so only this tells the two apart: it names the commit. An archive
    is named by every hash its record holds, whatever the algorithm, and one
    that records no hash is refused, since nothing would tell it from another
    archive. URLs are left out, so no local path reaches a build or release
    record.
    """
    try:
        text = metadata.distribution(package).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not text:
        return None
    record = json.loads(text)
    vcs = record.get("vcs_info")
    if isinstance(vcs, Mapping):
        return {
            "kind": "vcs",
            "vcs": str(vcs.get("vcs", "")),
            "commit_id": str(vcs.get("commit_id", "")),
        }
    archive = record.get("archive_info")
    if isinstance(archive, Mapping):
        listed = archive.get("hashes")
        hashes = (
            {str(name): str(value) for name, value in listed.items()}
            if isinstance(listed, Mapping)
            else {}
        )
        legacy = archive.get("hash")
        if isinstance(legacy, str) and "=" in legacy:
            name, value = legacy.split("=", 1)
            hashes.setdefault(name, value)
        if not hashes:
            raise ValueError(
                f"{package} was installed from an archive whose direct_url.json "
                "records no hash, so no engine identity can tell it from another "
                "archive: install a release, or an archive with a recorded hash."
            )
        return {"kind": "archive", "hashes": dict(sorted(hashes.items()))}
    directory = record.get("dir_info")
    if isinstance(directory, Mapping):
        return {"kind": "dir", "editable": bool(directory.get("editable", False))}
    return {"kind": "unrecognised"}


def _declared_seeds(stages) -> dict[str, dict[str, int]]:
    declared: dict[str, dict[str, int]] = {}
    for stage in stages:
        stage_seeds: dict[str, int] = {}
        for operation in stage.operations:
            if operation.kind == "allocate_property_rental_income":
                # The receipts walk keys its tie-break on person ids under its
                # walk seed and the tie salt (microcosm#931).
                walk_seed = operation.parameters.get("walk_seed")
                if isinstance(walk_seed, int):
                    stage_seeds[str(operation.parameters["tie_salt"])] = walk_seed
                continue
            if operation.kind in (
                "assign_spi_copy_areas",
                "assign_high_value_copy_areas",
            ):
                # The SPI copies' and the high-value support copies' areas are
                # drawn with the area draw's seed on its stream, and Northern
                # Ireland's copies' BRMAs with the BRMA's seed under its
                # benefit-unit salt (microcosm#931).
                draw = operation.parameters.get("area_draw") or {}
                if isinstance(draw.get("seed"), int):
                    stage_seeds[str(draw["stream"])] = draw["seed"]
                brma = operation.parameters.get("brma") or {}
                if isinstance(brma.get("seed"), int):
                    stage_seeds[str(brma["salts"]["benunit"])] = brma["seed"]
                continue
            output = operation.parameters.get("output")
            seed = operation.parameters.get("seed")
            if seed is None:
                seed = operation.parameters.get("seed_base")
            if isinstance(output, str) and isinstance(seed, int):
                stage_seeds[output] = seed
            elif isinstance(seed, int):
                if operation.kind == "stack_zero_weight_donors":
                    stage_seeds["stack_zero_weight_donors"] = seed
                elif operation.kind == "strict_read_private_table":
                    stage_seeds["donor_bootstrap"] = seed
                elif operation.kind == "fit_weighted_qrf_stage1":
                    stage_seeds["stage1"] = seed
                elif operation.kind == "fit_weighted_qrf_stage2":
                    stage_seeds["stage2"] = seed
                elif operation.kind == "bridge_donor_column_via_qrf":
                    stage_seeds["bridge_donor_column_via_qrf"] = seed
                elif operation.kind == "assign_binary_from_rate":
                    target = operation.parameters.get("target")
                    if isinstance(target, str):
                        stage_seeds[target] = seed
                    else:
                        stage_seeds["assign_binary_from_rate"] = seed
                elif operation.kind in (
                    "fit_weighted_qrf_chain",
                    "draw_budget_and_mix",
                ):
                    stage_seeds[stage.stage] = seed
                elif operation.kind == "fit_weighted_qrf":
                    stage_seeds[stage.stage] = seed
                elif operation.kind == "draw_capital_gains_prior_from_banded_quantiles":
                    stage_seeds[str(operation.parameters["salt"])] = seed
                elif operation.kind in (
                    "split_reported_state_pension",
                    "stack_income_band_donor_households",
                    "resample_band_donor_leaves",
                    "level_tv_licence_holding",
                ):
                    # Identity-keyed draws: the seed is declared under the
                    # salt it is hashed with (microcosm#1063, and the TV
                    # licence draw, microcosm#2040).
                    stage_seeds[str(operation.parameters["salt"])] = seed
                elif operation.kind in (
                    "impute_spi_employment_shell",
                    "impute_spi_housing_shell",
                ):
                    stage_seeds[stage.stage] = seed
                elif operation.kind == "price_domestic_energy":
                    stage_seeds["gas_disconnection"] = seed
                elif operation.kind == "within_band_draws":
                    stage_seeds["within_band_draws"] = seed
                elif operation.kind == "assign_badr_qualifying_gains":
                    stage_seeds[operation.kind] = seed
                elif operation.kind in (
                    "assign_atomic_area",
                    "localise_private_rents",
                ):
                    # The area draw and the private rents' tie-breaks are keyed
                    # on each household's geography key on the stage's own
                    # stream, whose seed is the stage's (microcosm#931).
                    stage_seeds[str(operation.parameters["stream"])] = seed
                elif operation.kind in (
                    "convert_donors_to_target_stock",
                    "convert_bonuses_to_bonus_sacrifice",
                ):
                    stage_seeds[str(operation.parameters["salt"])] = seed
                elif operation.kind == "top_up_to_stock":
                    stage_seeds[str(operation.parameters["salt"])] = seed
                elif operation.kind in (
                    "split_top_wealth_support_households",
                    "split_top_value_owner_households",
                ):
                    # The support splits' tie-breaks are keyed on household
                    # ids under their salts (microcosm#931).
                    stage_seeds[str(operation.parameters["salt"])] = seed
                elif operation.kind in (
                    "split_household_isa_balances",
                    "allocate_isa_subscribers",
                    "draw_isa_subscription_amounts",
                    "draw_lifetime_isa_payments",
                    "assign_company_car_fuel_types",
                    "draw_company_car_list_prices",
                    "draw_company_car_co2_emissions",
                ):
                    # Identity-keyed draws: the seed is declared under the salt
                    # it is hashed with (microcosm#1415).
                    stage_seeds[str(operation.parameters["salt"])] = seed
        if stage_seeds:
            declared[stage.stage] = stage_seeds
    return declared


def _build_sidecar(
    *,
    frame,
    stages,
    records,
    artifact_pins,
    resource_pins: dict[str, str],
    input_artifact_pins: dict[str, dict[str, object]],
    hmrc_replay: dict[str, object],
    stochastic_contract_sha256: str,
    frs_vintage: str,
    sampling: dict[str, object] | None,
    frs_vintages: Sequence[str] = (),
    non_release: bool = False,
    release_posture: str = "development",
    synthetic_fixture: Mapping[str, object] | None = None,
    staging_delivery: Mapping[str, object] | None = None,
    spine_gate_report: dict[str, object] | None = None,
    engine: object | None = None,
    geography: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """The spine's build sidecar.

    ``geography`` is the spine's ``geography`` block where its area stages
    ran (``country_adapter.uk_spine_geography_binding``, composed before any
    stage runs from the supports they read, microcosm#931); a spine without
    them records none.
    """
    household_weight = frame.weights_for("household")
    sidecar: dict[str, object] = {
        "schema_version": 2,
        "pipeline": _PIPELINE,
        "uk_frame_content_identity": uk_frame_content_identity(frame),
        "stages": [stage.stage for stage in stages],
        "time_period": str(frame.metadata["time_period"]),
        "household_weight_kind": uk_household_weight_kind(frame).value,
        "household_weight_total": float(household_weight.values.sum()),
        # The spine's geographic clone count K, read from the frame it
        # describes: the --n-clones the build ran at, since the
        # geographic_expand node refuses a transform that makes another
        # count, and one where the frame carries no clone index
        # (microcosm#931).
        "geographic_clone_count": geographic_clone_count(
            frame.table("household"), stage="The spine sidecar"
        ),
        "entity_row_counts": _entity_row_counts(frame),
        "artifact_pins": artifact_pins,
        "resource_pins": resource_pins,
        "input_artifact_pins": input_artifact_pins,
        "hmrc_replay": hmrc_replay,
        "stage_artifact_pins": {
            stage.stage: _stage_artifact_pins(stage, frs_vintages or None)
            for stage in stages
        },
        "stage_records": [
            {
                "stage": record.stage,
                "produced": list(record.produced),
                "rewrote": list(record.rewrote),
                "nonzero_share": _reported_shares(record.nonzero_share),
                "seconds": record.seconds,
            }
            for record in records
        ],
        "operations": {
            stage.stage: [operation.kind for operation in stage.operations]
            for stage in stages
        },
        "declared_seeds": _declared_seeds(stages),
        "source_vintages": {"frs": frs_vintage},
        # The pooled FRS years, when the spine pooled more than its anchor
        # (microcosm#1765); one year's sidecar is as before.
        **({"frs_vintages": list(frs_vintages)} if len(frs_vintages) > 1 else {}),
        "sampling": sampling,
        "non_release": non_release,
        "release_posture": release_posture,
        "synthetic_fixture": (
            None if synthetic_fixture is None else dict(synthetic_fixture)
        ),
        "staging_delivery": dict(staging_delivery or {}),
        "spine_gate_report": spine_gate_report,
        "stochastic_contract_sha256": stochastic_contract_sha256,
        "rules_engine": _rules_engine_record(engine, frame),
        # Which stages read the SPI Public Use Tape, whose Special Conditions
        # reach every output built on them (microcosm#1095).
        UK_SPI_PUBLIC_USE_TAPE_KEY: uk_spi_public_use_tape_marker(stages),
    }
    if geography is not None:
        sidecar["geography"] = json.loads(json.dumps(dict(geography)))
    return sidecar


def _mark_non_release_h5(path: Path, *, build_id: str) -> None:
    """Persist machine-readable refusal evidence on a bounded smoke H5."""

    import h5py

    with h5py.File(path, mode="r+") as file:
        file.attrs["populace_non_release"] = True
        file.attrs["populace_release_posture"] = "smoke"
        file.attrs["populace_smoke_build_id"] = build_id


def _copy_spine_checkpoint(output: Path, checkpoint: Path) -> None:
    """Atomically copy the finished spine H5 into the checkpoint directory.

    A byte copy, made after any smoke marking, so the checkpoint has the digest
    the sidecar records as ``output.sha256`` and keeps the non-release marking.
    Serializing the frame again takes as long as the first write and, on a
    smoke build, gave an unmarked file with a different digest.
    """

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint.with_name(
        f".{checkpoint.name}.{uuid.uuid4().hex}.tmp.h5"
    )
    try:
        shutil.copyfile(output, temporary_path)
        temporary_path.replace(checkpoint)
    finally:
        temporary_path.unlink(missing_ok=True)


def _reported_shares(shares: Mapping[str, float]) -> dict[str, float]:
    """A stage record's nonzero shares without the unreported columns."""

    return {
        column: share
        for column, share in shares.items()
        if column not in _UNREPORTED_SHARE_COLUMNS
    }


def _nonzero_shares(frame, columns: list[str]) -> dict[str, float]:
    shares: dict[str, float] = {}
    for column in columns:
        for entity in frame.entities:
            table = frame.table(entity)
            if column not in table.columns:
                continue
            values = table[column]
            if values.dtype == object:
                shares[column] = float(values.astype(str).ne("").mean())
            else:
                shares[column] = float((values != 0).mean())
            break
    return shares


def _series_nonzero_share(values) -> float:
    if values.dtype == object or str(values.dtype).startswith("string"):
        return float(values.fillna("").astype(str).ne("").mean())
    return float((values != 0).mean())


def _graph_stage_records(
    *,
    manifest,
    store: ContentStore,
    stages,
    frame,
) -> tuple[StageRecord, ...]:
    """Project immediate node artifacts onto the legacy record schema.

    Entity ids and memberships are executor-carried context, not owned cells,
    so the root node exposes no artifact for them although ``frs_spine``
    declares them as outputs.  Their share is read from the final population
    instead, which is what the legacy plan recorded (identity columns are
    never zero, so the value is 1.0 on every vintage). The root's
    area-conditioning carriers and the council-tax localisation's two
    carriers get no share (``_UNREPORTED_SHARE_COLUMNS``).
    """

    structural = _structural_columns(frame)
    records: list[StageRecord] = []
    for stage in stages:
        output_node = (
            f"{stage.stage}.owned"
            if f"{stage.stage}.owned" in manifest.nodes
            else stage.stage
        )
        output_receipt = manifest.nodes[output_node]
        shares: dict[str, float] = {}
        # A declared rewrite is an owned cell of its node, as an output is, so
        # its share reads the node's artifact too (microcosm#721).
        for column in (*stage.outputs, *stage.rewrites):
            if column in _UNREPORTED_SHARE_COLUMNS:
                continue
            matches = [
                (coordinate, key)
                for coordinate, key in output_receipt.artifacts.items()
                if coordinate[1] == column
            ]
            if not matches and column in structural:
                shares[column] = _nonzero_shares(frame, [column])[column]
                continue
            if len(matches) != 1:
                raise RuntimeError(
                    f"graph stage {stage.stage!r} exposes {len(matches)} artifacts "
                    f"for declared {'rewrite' if column in stage.rewrites else 'output'} "
                    f"{column!r}."
                )
            shares[column] = _series_nonzero_share(store.load_column(matches[0][1]))
        execution_node = "create_uk_frs" if stage.stage == "frs_spine" else stage.stage
        records.append(
            StageRecord(
                stage=stage.stage,
                produced=stage.outputs,
                rewrote=stage.rewrites,
                donor_survey=stage.survey,
                nonzero_share=shares,
                seconds=manifest.nodes[execution_node].wall_time,
            )
        )
    return tuple(records)


def _structural_columns(frame) -> frozenset[str]:
    """Entity id and membership columns the executor carries outside owned cells."""

    schema = frame.schema
    columns = {schema.entity_id_column(entity) for entity in frame.entities}
    columns.update(schema.membership_column(group) for group in schema.group_entities)
    return frozenset(columns)


def _write_sha256_file(path: Path, sha256: str) -> Path:
    """Write ``<path>.sha256`` in the ``sha256sum`` format, atomically."""
    target = path.with_name(path.name + ".sha256")
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(f"{sha256}  {path.name}\n", encoding="utf-8")
    temporary.replace(target)
    return target


def _new_build_id(timestamp: datetime) -> str:
    return f"uk-frs-spine-{timestamp.strftime('%Y%m%dT%H%M%SZ')}"


def _close_failed_telemetry(
    staging_bundle: StagingRunBundleWriterV2 | None,
    emitter: LocalTelemetryEmitter | None,
    error: BaseException,
    *,
    rung_abort: bool = False,
) -> None:
    """Close both telemetry destinations for a spine build that raised.

    A spine gate refusal closes the run as ``blocked`` at its gate phase; a rung
    abort and every other error close it ``failed`` with a classified code.
    """
    classified = classify_failure(error)
    if classified.block is not None and not rung_abort:
        close_run_blocked(staging_bundle, emitter, classified.block, error=error)
        return
    error_code, failure_class = (
        ("RUNG_ABORTED", "aborted")
        if rung_abort
        else (
            classified.error_code or "BUILD_FAILED",
            classified.failure_class or "error",
        )
    )
    try:
        if staging_bundle is not None and staging_bundle.status == "running":
            try:
                staging_bundle.fail(
                    error, error_code=error_code, failure_class=failure_class
                )
                staging_bundle.validate_local_bundle()
            except Exception:
                pass
            # Before the emitter records the outcome, which ends the run's
            # telemetry.
            if staging_bundle.status != "running":
                confirm_final_commit(staging_bundle, emitter, error=error)
    finally:
        if emitter is not None and emitter.available:
            emitter.fail(error, failure_class=failure_class, error_code=error_code)


def _record_attempt(
    *,
    state: AttemptState,
    started_at: float,
    started_ts: datetime,
    code_pin: str,
    disposition: str,
    predecessor: str | None,
    rung: str,
    spool_dir: Path,
) -> Path:
    return record_terminal_attempt(
        state=state,
        started_at=started_at,
        started_ts=started_ts,
        pipeline=_PIPELINE,
        rung=rung,
        seed=None,
        code_pin=code_pin,
        disposition=disposition,
        predecessor=predecessor,
        spool_dir=spool_dir,
    )


def _stage_observer(
    staging_bundle: StagingRunBundleWriterV2 | None,
    emitter: LocalTelemetryEmitter | None,
) -> StageObserver:
    """Report a stage independently to the emitter and staging bundle."""

    def observe(observation: StageObservation) -> None:
        _record_stage(
            staging_bundle,
            emitter,
            observation.stage_id,
            observation.status,
            elapsed_seconds=observation.elapsed_seconds,
            entity_row_counts=dict(observation.entity_row_counts),
            produced_column_count=observation.produced_column_count,
        )

    return observe


def _record_stage(
    staging_bundle: StagingRunBundleWriterV2 | None,
    emitter: LocalTelemetryEmitter | None,
    stage_id: str,
    status: str,
    **details: object,
) -> None:
    """Send one stage update to two independent destinations."""

    if emitter is not None:
        emitter.transition_stage(stage_id, status=status, **details)
    if staging_bundle is not None:
        staging_bundle.stage(stage_id, event_status=status, **details)


def _graph_progress_observer(emitter: LocalTelemetryEmitter | None, *, total: int):
    """Report graph-node completion without copying the observed population."""

    completed = 0
    previous = time.monotonic()

    def observe(node_id, _population) -> None:
        nonlocal completed, previous
        if emitter is None:
            return
        now = time.monotonic()
        completed += 1
        emitter.emit(
            event_type="progress",
            stage_id=node_id,
            status="completed",
            details={
                "done": completed,
                "total": total,
                "unit": "graph_nodes",
                "elapsed_seconds": now - previous,
            },
        )
        previous = now

    return observe


class _GraphSourceTransform:
    """Build a file-reading stage from only the node's declared source paths."""

    def __init__(self, factory) -> None:
        self.factory = factory
        self.transform = None

    def run_with_sources(self, frame, sources):
        self.transform = self.factory(sources)
        result = self.transform(frame)
        if hasattr(self.transform, "fit_weight_records"):
            self.fit_weight_records = self.transform.fit_weight_records
        return result

    def __getattr__(self, name: str):
        transform = self.__dict__.get("transform")
        if transform is None:
            raise AttributeError(name)
        return getattr(transform, name)


def _frs_survey_year(vintage: str) -> int:
    """A pinned FRS vintage's survey year, whose rules its stages read
    (microcosm#1765)."""

    return load_uk_frs_release(vintage).survey_year


def _frs_year_rules(make, *, stage: str, pool: UKFRSPool):
    """A stage with year rules (microcosm#1765): for one FRS year, the
    stage's own transform at its year rule, as before pooling
    (``make(None)``); for a pool, one transform per year at its survey year
    (:class:`~microcosm.build.uk_runtime.frs_pool.UKFRSPooledYearRuleTransform`),
    whose module the stage's node binds."""

    if pool.is_single_year:
        return make(None)
    return UKFRSPooledYearRuleTransform(stage, make, pool=pool)


class _FRSYearsTransform(_GraphSourceTransform):
    """Build a stage that reads raw FRS tabs from the node's declared sources.

    For one FRS year it is the stage's own transform over the anchor's tabs,
    as before pooling: ``make(raw_dir, vintage, 0)``, or ``make(raw_dir,
    vintage)`` for the ``root``. For a pool it is
    :class:`~microcosm.build.uk_runtime.frs_pool.UKFRSPooledStageTransform`
    (the root's :class:`~microcosm.build.uk_runtime.frs_pool.UKFRSPooledSpineTransform`),
    which builds the stage's own transform once per year, from each year's
    source (microcosm#1765). The stage's node binds frs_pool, so the pooling
    code is hashed with the stage.
    """

    def __init__(
        self, make, *, stage: str, pool: UKFRSPool, root: bool = False
    ) -> None:
        def factory(sources):
            if pool.is_single_year:
                if root:
                    return make(sources["frs"], pool.anchor)
                return make(sources["frs"], pool.anchor, 0)
            raw_dirs = {
                vintage: Path(sources[uk_frs_year_source(vintage, anchor=pool.anchor)])
                for vintage in pool.vintages
            }
            if root:
                return UKFRSPooledSpineTransform(
                    make, pool=pool, raw_dirs=raw_dirs, stage=stage
                )
            return UKFRSPooledStageTransform(stage, make, pool=pool, raw_dirs=raw_dirs)

        super().__init__(factory)


class _ProfiledKernel(Kernel):
    """A spine kernel that computes each node inside
    :func:`~microcosm.build.stage_profile.profile_stage`, under the node's id,
    in ``--stage-profile-dir`` (the memory guard ruled on 6 Nov, microcosm#931).

    It is the kernel it wraps to everything but ``run``: ``__getattr__``
    forwards every other attribute, the kernel's reference and capabilities
    among them, and ``implementation_hash`` is the wrapped kernel's own bound
    method, so each node keys, hits and stores as it does unprofiled. It
    declares the graph's kernel protocol for the registry's check but no
    reference of its own, so it is no kernel class of the UK runtime and the
    binding rule holds the kernel it wraps. A record keeps the message of a
    failure the node raised, so the directory is private.
    """

    def __init__(self, kernel: Kernel, directory: Path) -> None:
        self._kernel = kernel
        self._directory = directory
        self.implementation_hash = kernel.implementation_hash

    def run(self, context: KernelContext) -> KernelResult:
        with profile_stage(context.node.id, self._directory):
            return self._kernel.run(context)

    def __getattr__(self, name: str):
        kernel = self.__dict__.get("_kernel")
        if kernel is None:
            raise AttributeError(name)
        return getattr(kernel, name)


def _profiled_kernels(kernels: KernelRegistry, directory: Path) -> KernelRegistry:
    """``kernels``, each wrapped in :class:`_ProfiledKernel` under its ref."""

    profiled = KernelRegistry()
    for ref in kernels.refs():
        profiled.register(_ProfiledKernel(kernels.get(ref), directory))
    return profiled


def _run_plan_with_spine_sampling(
    plan,
    *,
    sample_fraction: float,
    sample_seed: int,
    spine_battery: GateBatteryRun | None = None,
    stage_evidence_provider=None,
    gate_artifacts: Mapping[str, object] | None = None,
) -> tuple[object, tuple[object, ...], dict[str, object] | None]:
    if not plan.stages or plan.stages[0].name != "frs_spine":
        frame, records = plan.run(uk_frs_spine_seed_frame())
        return frame, records, None

    from microcosm.build.plan import StagePlan

    spine_frame, spine_records = StagePlan(plan.stages[:1]).run(
        uk_frs_spine_seed_frame()
    )
    spine_frame, sampling = sample_uk_spine_root(
        spine_frame,
        fraction=sample_fraction,
        seed=sample_seed,
    )
    if len(plan.stages) == 1:
        return spine_frame, spine_records, sampling
    names = tuple(stage.name for stage in plan.stages)
    if UK_SPINE_ASSEMBLED_FINAL_STAGE in names:
        assembled_end = names.index(UK_SPINE_ASSEMBLED_FINAL_STAGE) + 1
    elif spine_battery is not None:
        raise RuntimeError(
            "spine battery is armed but the declared assembled-boundary stage "
            f"{UK_SPINE_ASSEMBLED_FINAL_STAGE!r} is not in the plan; a stage "
            "plan change must move the boundary declaration with it."
        )
    else:
        assembled_end = len(plan.stages)
    frame, assembled_records = StagePlan(plan.stages[1:assembled_end]).run(spine_frame)
    # Each boundary offers only the stages that have actually run: asking a
    # later stage for checkpoint evidence would (correctly) raise, and the
    # first licensed battery run did exactly that at the assembled boundary.
    executed = tuple(stage.name for stage in plan.stages[:assembled_end])
    if spine_battery is not None:
        _run_spine_gate_phase(
            spine_battery,
            "assembled",
            frame=frame,
            stage_evidence=(
                stage_evidence_provider(executed)
                if stage_evidence_provider is not None
                else {}
            ),
            gate_artifacts=gate_artifacts,
        )
    if assembled_end == len(plan.stages):
        return frame, (*spine_records, *assembled_records), sampling
    frame, tail_records = StagePlan(plan.stages[assembled_end:]).run(frame)
    executed = tuple(stage.name for stage in plan.stages)
    if spine_battery is not None:
        _run_spine_gate_phase(
            spine_battery,
            "transferred",
            frame=frame,
            stage_evidence=(
                stage_evidence_provider(executed)
                if stage_evidence_provider is not None
                else {}
            ),
            gate_artifacts=gate_artifacts,
        )
    return frame, (*spine_records, *assembled_records, *tail_records), sampling


def _run_spine_gate_phase(
    battery: GateBatteryRun,
    phase: str,
    *,
    frame,
    stage_evidence: Mapping[str, object],
    gate_artifacts: Mapping[str, object] | None = None,
) -> None:
    artifacts: dict[str, object] = {"stage_evidence": dict(stage_evidence)}
    # The enum-domain gate resolves its domain from the live rules engine,
    # exactly as the national terminal battery supplied it.
    artifacts.update(dict(gate_artifacts or {}))
    battery.run_phase(
        phase,
        EvidenceContext(frame=frame, artifacts=artifacts),
    )
    battery.enforce(phase, mode=BlockingMode.BLOCKS_ARTIFACT)


def _spine_gate_report_path(spine_h5: Path) -> Path:
    return spine_h5.with_suffix(".spine_gates.json")


def _spine_gate_manifest_from_spec(spec) -> GatesManifest | None:
    """The spine build's scoped battery manifest, from the shared helper.

    A spec without a gates block leaves the battery unarmed (``None``),
    exactly as before; when armed, the filtering runs through the one
    scope-filtering implementation every scoped producer shares. The
    driver passes the spec it already loaded, which is also the hermetic
    tests' stub point. Digests are identical to the previous local copy
    because entries, phases, and the policy suffix are unchanged.
    """

    source = getattr(spec, "gates", None)
    if source is None:
        return None
    return uk_scoped_gate_manifest(
        UK_SPINE_GATE_SCOPE,
        phases=("assembled", "transferred"),
        policy_suffix="spine_build_scope",
        source=source,
    )


def _rung_abort_receipt(
    args: argparse.Namespace,
    *,
    error: BaseException,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "artifact_kind": "uk_frs_spine_rung_abort_receipt",
        "build_kind": "uk_frs_spine",
        "sampling": {
            "sample_fraction": float(args.sample_fraction),
            "sample_seed": int(args.sample_seed),
            "rung_token": _sample_token(args),
        },
        "named_edge": "spine_split_singleton_class",
        "stage": "frs_spine",
        "error": str(error),
        "disposition": "aborted_with_receipt",
        "remedy": (
            "Re-roll --sample-seed; accepted dev-scale statistical edge. "
            "The computation is never altered to avoid it."
        ),
    }


def _exception_chain_contains(error: BaseException, text: str) -> bool:
    """Match a named rung edge through graph execution wrappers."""

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if text in str(current):
            return True
        current = current.__cause__ or current.__context__
    return False


def _create_staging_run_bundle(
    args: argparse.Namespace,
    *,
    state: AttemptState,
) -> StagingRunBundleWriterV2 | None:
    run_id = args.staging_run_id or state.build_id
    if args.no_staging:
        return None
    local_dir = args.staging_dir or args.spine_h5.parent / "staging"
    local_only = args.staging_local_only
    return StagingRunBundleWriterV2(
        run_id=run_id,
        country_code="GB",
        operation_id="uk_frs_spine",
        pipeline_id=_PIPELINE,
        pipeline_version=metadata.version("microcosm-build"),
        candidate_id=args.staging_candidate_id or state.build_id,
        local_dir=local_dir,
        run_kind="smoke" if args.smoke else "spine",
        delivery_mode="local_only" if local_only else "local_and_remote",
        repo_id=None if local_only else args.staging_repo_id,
        # The build's emitter commits the run files with its own credential.
        emitter_client=(
            None if local_only or _ACTIVE_EMITTER is None else _ACTIVE_EMITTER.client
        ),
    )


def _start_telemetry_emitter(
    args: argparse.Namespace, *, state: AttemptState
) -> LocalTelemetryEmitter:
    global _ACTIVE_EMITTER
    run_id = args.staging_run_id or state.build_id
    if (
        _ACTIVE_EMITTER is not None
        and _ACTIVE_EMITTER.available
        and _ACTIVE_EMITTER.run.run_id == run_id
    ):
        return _ACTIVE_EMITTER
    if _ACTIVE_EMITTER is not None and _ACTIVE_EMITTER.available:
        _ACTIVE_EMITTER.close()
    _ACTIVE_EMITTER = start_local_telemetry_emitter_service(
        run_id=run_id,
        country_code="GB",
        pipeline=_PIPELINE,
        candidate_id=args.staging_candidate_id or state.build_id,
        run_kind="smoke" if args.smoke else "spine",
    )
    return _ACTIVE_EMITTER


def _telemetry_sample(
    args: argparse.Namespace, sampling: Mapping[str, object] | None
) -> dict[str, object] | None:
    if args.sample_fraction == 1.0:
        return {"mode": "full"}
    return None


def _staging_delivery(
    args: argparse.Namespace, staging_bundle: StagingRunBundleWriterV2 | None
) -> dict[str, object]:
    if staging_bundle is None:
        return disabled_staging_delivery("--no-staging")
    return staging_bundle.delivery_summary


@dataclass(frozen=True)
class PreparedUKSpineExecution:
    """Declared raw-source graph and bindings, prepared without numerical execution."""

    graph: object
    kernels: object
    sources: Mapping[str, Path]
    spec: object
    stage_names: tuple[str, ...]
    stages: tuple[object, ...]
    engine: object
    engine_identity: str
    stochastic_contract: object
    frs_release: object
    implementations: Mapping[str, object]
    synthetic_fixture: Mapping[str, object] | None
    #: The spine's ``geography`` block where its area stages are scheduled,
    #: composed from the supports they read (microcosm#931), else ``None``.
    geography: Mapping[str, object] | None = None


def _support_path(args: argparse.Namespace, system: str) -> Path | None:
    """The path a support flag names, or ``None`` where it is not given."""

    return getattr(args, _atomic_support_argument(_ATOMIC_SUPPORT_FLAGS[system]), None)


def _registered_atomic_supports(
    args: argparse.Namespace, stage_names: Sequence[str]
) -> dict[str, bytes] | None:
    """The conditioned supports' bytes, by system, held to the register.

    ``None`` where atomic_area_assign is not scheduled, or with
    ``--synthetic-fixture-dir``, whose fixture carries its own toy supports.
    Otherwise every ``--atomic-support-*`` flag is required, each must name a
    file, and each file's SHA-256 and size must be those sources.yaml
    registers for its system's conditioned support
    (``country_adapter.uk_atomic_support_register`` with ``conditioned=True``,
    C-22, microcosm#931), before any stage runs. A refusal names the flags and
    what they must be, never a digest, a size or a path.
    """

    if (
        args.synthetic_fixture_dir is not None
        or ATOMIC_AREA_ASSIGN_STAGE_NAME not in stage_names
    ):
        return None
    missing = [
        flag
        for system, flag in _ATOMIC_SUPPORT_FLAGS.items()
        if _support_path(args, system) is None
    ]
    if missing:
        raise ValueError(
            f"{ATOMIC_AREA_ASSIGN_STAGE_NAME} draws every geographic clone's area "
            "on the conditioned atomic-area supports, so it requires "
            f"{', '.join(missing)} (microcosm#931)."
        )
    return registered_atomic_support_payloads(
        {system: _support_path(args, system) for system in _ATOMIC_SUPPORT_FLAGS}
    )


def registered_atomic_support_payloads(
    paths: Mapping[str, Path],
    *,
    flags: Mapping[str, str] = _ATOMIC_SUPPORT_FLAGS,
) -> dict[str, bytes]:
    """The conditioned supports' bytes at ``paths``, by system, each held to
    sources.yaml's conditioned register (microcosm#931).

    ``paths`` names every system's file, as its flag in ``flags`` does: the
    spine's own ``--atomic-support-*`` (``_ATOMIC_SUPPORT_FLAGS``) by default,
    or a release check's ``--spine-support-*`` (:data:`SPINE_SUPPORT_FLAGS`).
    Each must be a file whose SHA-256 and size are those the register
    (``country_adapter.uk_atomic_support_register`` with ``conditioned=True``)
    holds for its system. The spine build reads its supports through it, and
    so do the release checks that recompute a bound spine's area definition
    from them. A refusal names the flag and what it must be, never a digest,
    a size or a path.
    """

    register = uk_atomic_support_register(conditioned=True)
    supports: dict[str, bytes] = {}
    for system, flag in flags.items():
        path = Path(paths[system])
        if not path.is_file():
            raise ValueError(f"{flag} must name an existing file.")
        payload = path.read_bytes()
        pin = register[system]
        if (
            hashlib.sha256(payload).hexdigest() != pin["sha256"]
            or len(payload) != pin["size_bytes"]
        ):
            raise ValueError(
                f"{flag} is not the conditioned support sources.yaml registers for "
                f"{system}: its SHA-256 or size is not the register's "
                "(microcosm#931)."
            )
        supports[system] = payload
    return supports


def _fixture_atomic_supports(source: Path) -> dict[str, bytes]:
    """A synthetic fixture's toy conditioned supports' bytes, by system: its
    inputs named by the ids sources.yaml declares the supports under
    (``graph_kernels.FIXTURE_SUPPORT_INPUTS``, microcosm#931)."""

    from microcosm.build.uk_runtime.graph_kernels import FIXTURE_SUPPORT_INPUTS

    return {
        system: _synthetic_fixture_input(source, name).read_bytes()
        for system, name in FIXTURE_SUPPORT_INPUTS.items()
    }


def _spine_geography(
    args: argparse.Namespace,
    stage_names: Sequence[str],
    atomic_supports: Mapping[str, bytes] | None,
) -> dict[str, object] | None:
    """The spine's ``geography`` block: how its areas are drawn, on the
    supports its area stages read, held to sources.yaml's register, or a
    synthetic fixture's toys (``country_adapter.uk_spine_geography_binding``,
    microcosm#931); ``None`` where atomic_area_assign is not scheduled."""

    if atomic_supports is not None:
        return uk_spine_geography_binding(
            atomic_supports, register=UK_SPINE_SUPPORT_REGISTER
        )
    if (
        args.synthetic_fixture_dir is not None
        and ATOMIC_AREA_ASSIGN_STAGE_NAME in stage_names
    ):
        return uk_spine_geography_binding(
            _fixture_atomic_supports(args.synthetic_fixture_dir),
            register=UK_SYNTHETIC_SUPPORT_REGISTER,
        )
    return None


def _source_supports(
    sources: Mapping[str, Path],
    pins: Mapping[str, Mapping[str, object]] | None,
) -> dict[str, bytes]:
    """The conditioned supports' bytes, by system, from a node's declared
    graph sources (microcosm#931).

    The executor refuses a source that changes while the graph runs; with
    ``pins``, the spine's ``geography`` block's ``support_pins``, each file
    must also still be the support the block records, so a file replaced
    after the spine was prepared is refused, naming its system and graph
    source only, never a digest, a size or a path.
    """

    supports: dict[str, bytes] = {}
    for system in SYSTEMS:
        payload = Path(sources[CONDITIONED_SOURCES[system]]).read_bytes()
        pin = None if pins is None else pins[system]
        if pin is not None and (
            hashlib.sha256(payload).hexdigest() != pin["sha256"]
            or len(payload) != pin["size_bytes"]
        ):
            raise ValueError(
                f"The {system} conditioned support the area stages read (graph "
                f"source {CONDITIONED_SOURCES[system]}) is not the one the "
                "spine's geography block pins: it changed after the spine was "
                "prepared (microcosm#931)."
            )
        supports[system] = payload
    return supports


def parse_uk_spine_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the maintained raw-source request independently of execution."""

    return _parse_args(argv)


def prepare_uk_spine_execution(
    args: argparse.Namespace,
    *,
    observer: StageObserver | None = None,
) -> PreparedUKSpineExecution:
    """Bind source paths and lazy transforms without fitting models or writing files.

    Everything ``main`` decides before the graph runs lives here: the stage
    roster, the private-input checks, the conditioned atomic-area supports
    held to their register, the geographic clone count, the stage
    implementations (licensed or synthetic fixture), the sampling root, the
    optional observation wrap, the declared graph sources, the spine's
    ``geography`` block (microcosm#931), the gate nodes bound to the rules
    engine and, with ``--stage-profile-dir``, the profiled kernels.
    ``observer`` is the staging run bundle's stage observer when that bundle
    is enabled; ``main`` supplies it, and a caller without telemetry passes
    none.
    """

    _validate_args(args)

    spec = load_country_spec("uk")
    if spec.sources is None:
        raise ValueError("UK country spec has no source stages.")
    stages_by_name = spec.sources.stage_map()
    # The clone count K enters the graph on the geographic_expand node, the
    # transform that makes the clones and the engine, which refuses a frame
    # carrying another count; never the engine's identity (microcosm#931).
    clones = args.n_clones
    graph = uk_spine_graph(
        spec,
        source_mode="split",
        sample_fraction=args.sample_fraction,
        sample_seed=args.sample_seed,
        geographic_clones=clones,
        frs_years=_frs_pool(args).vintages,
    )
    stage_names = _uk_spine_stage_names(spec)
    if (
        args.synthetic_fixture_dir is None
        and "was_wealth" in stage_names
        and args.was_tab is None
    ):
        raise ValueError(
            "--was-tab is required when the was_wealth stage is scheduled."
        )
    for was_person_stage in ("was_lisa", "isa_subscriptions", "company_cars"):
        if (
            args.synthetic_fixture_dir is not None
            or was_person_stage not in stage_names
        ):
            continue
        missing_was = [
            flag
            for flag, value in (
                ("--was-tab", args.was_tab),
                ("--was-person-tab", args.was_person_tab),
            )
            if value is None
        ]
        if missing_was:
            raise ValueError(
                f"{was_person_stage} requires caller-supplied private inputs: "
                f"{', '.join(missing_was)}."
            )
    if args.synthetic_fixture_dir is None and "nts_bus_travel" in stage_names:
        missing_nts = [
            flag
            for flag, value in (
                ("--nts-household-tab", args.nts_household_tab),
                ("--nts-individual-tab", args.nts_individual_tab),
                ("--nts-trip-tab", args.nts_trip_tab),
                ("--nts-stage-tab", args.nts_stage_tab),
                ("--nts-ticket-tab", args.nts_ticket_tab),
            )
            if value is None
        ]
        if missing_nts:
            raise ValueError(
                "nts_bus_travel requires caller-supplied private inputs: "
                f"{', '.join(missing_nts)}."
            )
    if args.synthetic_fixture_dir is None and "lcfs_consumption" in stage_names:
        missing_lcfs = [
            flag
            for flag, value in (
                ("--lcfs-hh-tab", args.lcfs_hh_tab),
                ("--lcfs-person-tab", args.lcfs_person_tab),
                ("--nts-household-tab", args.nts_household_tab),
                ("--nts-vehicle-tab", args.nts_vehicle_tab),
            )
            if value is None
        ]
        if missing_lcfs:
            raise ValueError(
                "lcfs_consumption requires caller-supplied private inputs: "
                f"{', '.join(missing_lcfs)}."
            )
    if (
        args.synthetic_fixture_dir is None
        and ("etb_vat" in stage_names or "etb_services" in stage_names)
        and args.etb_tab is None
    ):
        raise ValueError(
            "--etb-tab is required when etb_vat or etb_services is scheduled."
        )
    if (
        args.synthetic_fixture_dir is None
        and "aps_occupation" in stage_names
        and args.aps_tab is None
    ):
        raise ValueError("--aps-tab is required when aps_occupation is scheduled.")
    # The area stages' supports, held to the register before any stage runs
    # (C-22, microcosm#931), and the spine's geography block, whose pins the
    # stages hold the files they read to.
    _check_static_stage_inputs(_frs_pool(args), stage_names)
    atomic_supports = _registered_atomic_supports(args, stage_names)
    geography = _spine_geography(args, stage_names, atomic_supports)
    support_pins = None if geography is None else geography["support_pins"]
    stages = [stages_by_name[name] for name in stage_names]
    synthetic_fixture = _synthetic_fixture_evidence(args.synthetic_fixture_dir)
    engine = _rules_engine(clones=clones)
    stochastic_contract = load_uk_take_up_contract()
    frs_release = load_uk_frs_release()
    pool = _frs_pool(args)
    hmrc_spine_transform = _GraphSourceTransform(
        lambda sources: UKSPIIncomeSpineStageTransform(
            sources["spi"],
            sources["hmrc_income"],
            stage=stages_by_name["hmrc_spi_income_spine"],
            sampled_rung=_is_sampled(args),
        )
    )
    implementations = {
        "frs_spine": _FRSYearsTransform(
            lambda raw_dir, vintage: UKFRSSpineStageTransform(
                raw_dir,
                stage=stages_by_name["frs_spine"],
                vintage=vintage,
                survey_year=_frs_survey_year(vintage),
            ),
            stage="frs_spine",
            pool=pool,
            root=True,
        ),
        "frs_employment": _FRSYearsTransform(
            lambda raw_dir, vintage, ordinal: UKFRSEmploymentStageTransform(
                raw_dir,
                stage=stages_by_name["frs_employment"],
                vintage=vintage,
                vintage_ordinal=ordinal,
            ),
            stage="frs_employment",
            pool=pool,
        ),
        "frs_council_tax": _FRSYearsTransform(
            lambda raw_dir, vintage, ordinal: UKFRSCouncilTaxStageTransform(
                raw_dir,
                stage=stages_by_name["frs_council_tax"],
                vintage=vintage,
                vintage_ordinal=ordinal,
            ),
            stage="frs_council_tax",
            pool=pool,
        ),
        "frs_disability": _frs_year_rules(
            lambda survey_year: UKFRSDisabilityStageTransform(
                stage=stages_by_name["frs_disability"], survey_year=survey_year
            ),
            stage="frs_disability",
            pool=pool,
        ),
        "frs_relationships": _FRSYearsTransform(
            lambda raw_dir, vintage, ordinal: UKFRSRelationshipsStageTransform(
                raw_dir,
                stage=stages_by_name["frs_relationships"],
                vintage=vintage,
                vintage_ordinal=ordinal,
            ),
            stage="frs_relationships",
            pool=pool,
        ),
        "frs_education": _FRSYearsTransform(
            lambda raw_dir, vintage, ordinal: UKFRSEducationStageTransform(
                raw_dir,
                stage=stages_by_name["frs_education"],
                vintage=vintage,
                vintage_ordinal=ordinal,
            ),
            stage="frs_education",
            pool=pool,
        ),
        "frs_legacy_proxies": _FRSYearsTransform(
            lambda raw_dir, vintage, ordinal: UKFRSLegacyProxiesStageTransform(
                raw_dir,
                stage=stages_by_name["frs_legacy_proxies"],
                engine=engine,
                vintage=vintage,
                vintage_ordinal=ordinal,
                survey_year=_frs_survey_year(vintage),
            ),
            stage="frs_legacy_proxies",
            pool=pool,
        ),
        "frs_education_grant_split": _frs_year_rules(
            lambda survey_year: UKFRSEducationGrantSplitStageTransform(
                stage=stages_by_name["frs_education_grant_split"],
                engine=engine,
                survey_year=survey_year,
            ),
            stage="frs_education_grant_split",
            pool=pool,
        ),
        "frs_take_up": UKFRSTakeUpStageTransform(
            contract=stochastic_contract,
            stage=stages_by_name["frs_take_up"],
        ),
        "frs_person_draws": UKFRSPersonDrawsStageTransform(
            contract=stochastic_contract,
            stage=stages_by_name["frs_person_draws"],
        ),
        "frs_household_draws": UKFRSHouseholdDrawsStageTransform(
            contract=stochastic_contract,
            stage=stages_by_name["frs_household_draws"],
        ),
    }
    # The BRMA, in frs_brma's place, after the draws (microcosm#931).
    if "area_brma" in stage_names:
        implementations["area_brma"] = UKAreaBRMAStageTransform(
            stage=stages_by_name["area_brma"],
            engine=engine,
        )
    if "was_wealth" in stage_names:
        implementations["was_wealth"] = _GraphSourceTransform(
            lambda sources: UKWASWealthStageTransform(
                stage=stages_by_name["was_wealth"],
                engine=engine,
                was_tab_path=sources["was"],
            )
        )
    if "was_lisa" in stage_names:
        implementations["was_lisa"] = _GraphSourceTransform(
            lambda sources: UKWASLISAStageTransform(
                stage=stages_by_name["was_lisa"],
                engine=engine,
                was_tab_path=sources["was"],
                was_person_tab_path=sources["was_person"],
            )
        )
    if "isa_subscriptions" in stage_names:
        implementations["isa_subscriptions"] = _GraphSourceTransform(
            lambda sources: UKISASubscriptionsStageTransform(
                stage=stages_by_name["isa_subscriptions"],
                engine=engine,
                was_tab_path=sources["was"],
                was_person_tab_path=sources["was_person"],
            )
        )
    if "state_pension_split" in stage_names:
        implementations["state_pension_split"] = UKStatePensionSplitStageTransform(
            stage=stages_by_name["state_pension_split"], engine=engine
        )
    if "company_cars" in stage_names:
        implementations["company_cars"] = _GraphSourceTransform(
            lambda sources: UKCompanyCarsStageTransform(
                stage=stages_by_name["company_cars"],
                engine=engine,
                was_person_tab_path=sources["was_person"],
            )
        )
    if "nts_bus_travel" in stage_names:
        implementations["nts_bus_travel"] = _GraphSourceTransform(
            lambda sources: UKNTSBusTravelStageTransform(
                stage=stages_by_name["nts_bus_travel"],
                engine=engine,
                nts_household_tab_path=sources["nts_household"],
                nts_individual_tab_path=sources["nts_individual"],
                nts_trip_tab_path=sources["nts_trip"],
                nts_stage_tab_path=sources["nts_stage"],
                nts_ticket_tab_path=sources["nts_ticket"],
            )
        )
    if "regional_property_uprating" in stage_names:
        implementations["regional_property_uprating"] = (
            UKRegionalPropertyUpratingStageTransform(
                stage=stages_by_name["regional_property_uprating"],
            )
        )
    if "property_components" in stage_names:
        implementations["property_components"] = _GraphSourceTransform(
            lambda sources: UKPropertyComponentsStageTransform(
                stage=stages_by_name["property_components"],
                spi_tab_path=sources["spi"],
            )
        )
    if "property_purchases" in stage_names:
        implementations["property_purchases"] = UKPropertyPurchasesStageTransform(
            stage=stages_by_name["property_purchases"],
        )
    if "lcfs_consumption" in stage_names:
        implementations["lcfs_consumption"] = _GraphSourceTransform(
            lambda sources: UKLCFSConsumptionStageTransform(
                stage=stages_by_name["lcfs_consumption"],
                engine=engine,
                lcfs_hh_tab_path=sources["lcfs_household"],
                lcfs_person_tab_path=sources["lcfs_person"],
                nts_household_tab_path=sources["nts_household"],
                nts_vehicle_tab_path=sources["nts_vehicle"],
            )
        )
    if "etb_vat" in stage_names:
        implementations["etb_vat"] = _GraphSourceTransform(
            lambda sources: UKETBVATStageTransform(
                stage=stages_by_name["etb_vat"],
                engine=engine,
                etb_tab_path=sources["etb"],
            )
        )
    if "etb_services" in stage_names:
        implementations["etb_services"] = _GraphSourceTransform(
            lambda sources: UKETBServicesStageTransform(
                stage=stages_by_name["etb_services"],
                engine=engine,
                etb_tab_path=sources["etb"],
            )
        )
    implementations["frs_hmrc_spine_leaves"] = _FRSYearsTransform(
        lambda raw_dir, vintage, ordinal: UKFRSHMRCSpineLeavesStageTransform(
            raw_dir,
            stage=stages_by_name["frs_hmrc_spine_leaves"],
            sampled_rung=_is_sampled(args),
            vintage=vintage,
            vintage_ordinal=ordinal,
        ),
        stage="frs_hmrc_spine_leaves",
        pool=pool,
    )
    if "frs_annual_income_spells" in stage_names:
        implementations["frs_annual_income_spells"] = _FRSYearsTransform(
            lambda raw_dir, vintage, ordinal: UKFRSAnnualIncomeStageTransform(
                raw_dir,
                stage=stages_by_name["frs_annual_income_spells"],
                vintage=vintage,
                vintage_ordinal=ordinal,
                survey_year=_frs_survey_year(vintage),
            ),
            stage="frs_annual_income_spells",
            pool=pool,
        )
    # Each pooled FRS year's money, aged to the anchor year's on the pooled
    # frame before the clones; one FRS year is returned unchanged
    # (microcosm#1765).
    if "frs_year_aging" in stage_names:
        implementations["frs_year_aging"] = UKFRSYearAgingStageTransform(
            stage=stages_by_name["frs_year_aging"], pool=pool
        )
    # Scotland's bills, levelled once to the Scottish liability after the
    # years are aged (microcosm#1765).
    if "scottish_council_tax_level" in stage_names:
        implementations["scottish_council_tax_level"] = (
            UKScottishCouncilTaxLevelStageTransform(
                stage=stages_by_name["scottish_council_tax_level"]
            )
        )
    if "geographic_expand" in stage_names:
        implementations["geographic_expand"] = UKGeographicExpandStageTransform(
            stage=stages_by_name["geographic_expand"],
            clones=clones,
        )
    if "geographic_identity" in stage_names:
        implementations["geographic_identity"] = UKGeographicIdentityStageTransform(
            stage=stages_by_name["geographic_identity"]
        )
    # Each clone's area, local authority and fuel-relief flag, the area draw
    # and the flag's roster read from the supports' graph sources
    # (microcosm#931).
    if "atomic_area_assign" in stage_names:
        implementations["atomic_area_assign"] = _GraphSourceTransform(
            lambda sources: UKAtomicAreaAssignStageTransform(
                stage=stages_by_name["atomic_area_assign"],
                supports=_source_supports(sources, support_pins),
            )
        )
    if "local_authority" in stage_names:
        implementations["local_authority"] = UKLocalAuthorityStageTransform(
            stage=stages_by_name["local_authority"]
        )
    if "rfdr" in stage_names:
        implementations["rfdr"] = _GraphSourceTransform(
            lambda sources: UKRFDRStageTransform(
                stage=stages_by_name["rfdr"],
                supports=_source_supports(sources, support_pins),
            )
        )
    implementations["spi_support_channel"] = UKSPISupportChannelStageTransform(
        stage=stages_by_name["spi_support_channel"],
        sample_fraction=args.sample_fraction,
    )
    if "spi_income_band_donors" in stage_names:
        implementations["spi_income_band_donors"] = _GraphSourceTransform(
            lambda sources: UKSPIIncomeBandDonorStageTransform(
                sources["spi"],
                stage=stages_by_name["spi_income_band_donors"],
                sample_fraction=args.sample_fraction,
            )
        )
    # The SPI copies' own keys and areas (microcosm#931).
    if "spi_copy_areas" in stage_names:
        implementations["spi_copy_areas"] = _GraphSourceTransform(
            lambda sources: UKSPICopyAreasStageTransform(
                stage=stages_by_name["spi_copy_areas"],
                engine=engine,
                supports=_source_supports(sources, support_pins),
            )
        )
    implementations["hmrc_spi_income_spine"] = hmrc_spine_transform
    if "spi_employment_shell" in stage_names:
        implementations["spi_employment_shell"] = UKSPIEmploymentShellStageTransform(
            stage=stages_by_name["spi_employment_shell"]
        )
    if "aps_occupation" in stage_names:
        implementations["aps_occupation"] = _GraphSourceTransform(
            lambda sources: UKAPSOccupationStageTransform(
                stage=stages_by_name["aps_occupation"],
                aps_tab_path=sources["aps"],
            )
        )
    # The housing shell prices Great Britain copies' bills at their region's
    # expected Band D on the supports' graph sources, held to the geography
    # block's pins before the stage is built (microcosm#931).
    if "spi_housing_shell" in stage_names:
        implementations["spi_housing_shell"] = _GraphSourceTransform(
            lambda sources: UKSPIHousingShellStageTransform(
                stage=stages_by_name["spi_housing_shell"],
                supports=_source_supports(sources, support_pins),
            )
        )
    # Great Britain private renters' rents off their BRMA's list; a sampled
    # rung takes the thin-region rule (microcosm#931).
    if "private_rent" in stage_names:
        implementations["private_rent"] = UKPrivateRentStageTransform(
            stage=stages_by_name["private_rent"],
            sampled_rung=_is_sampled(args),
        )
    # Great Britain council tax at each household's drawn local authority,
    # just before the WAS chain, on the supports' graph sources; the supports
    # are held to the geography block's pins before the stage is built
    # (microcosm#931).
    if "council_tax_localise" in stage_names:
        implementations["council_tax_localise"] = _GraphSourceTransform(
            lambda sources: UKCouncilTaxLocaliseStageTransform(
                stage=stages_by_name["council_tax_localise"],
                supports=_source_supports(sources, support_pins),
            )
        )
    if "uc_reporter_redraw" in stage_names:
        implementations["uc_reporter_redraw"] = UKUCReporterRedrawStageTransform(
            stage=stages_by_name["uc_reporter_redraw"],
            engine=engine,
        )
    if "spi_benefit_coherence" in stage_names:
        implementations["spi_benefit_coherence"] = UKSPIBenefitCoherenceStageTransform(
            stage=stages_by_name["spi_benefit_coherence"]
        )
    if "uc_capital_coherence" in stage_names:
        implementations["uc_capital_coherence"] = UKUCCapitalCoherenceStageTransform(
            stage=stages_by_name["uc_capital_coherence"]
        )
    if "uc_limited_capability" in stage_names:
        implementations["uc_limited_capability"] = UKUCLimitedCapabilityStageTransform(
            stage=stages_by_name["uc_limited_capability"],
            engine=engine,
        )
    if "uc_housing_costs_claim" in stage_names:
        implementations["uc_housing_costs_claim"] = UKUCHousingCostsClaimStageTransform(
            stage=stages_by_name["uc_housing_costs_claim"],
            engine=engine,
        )
    if "uc_take_up" in stage_names:
        implementations["uc_take_up"] = UKUCTakeUpStageTransform(
            stage=stages_by_name["uc_take_up"],
            engine=engine,
        )
    if "uc_legacy_closure_take_up" in stage_names:
        implementations["uc_legacy_closure_take_up"] = (
            UKLegacyClosureTakeUpStageTransform(
                stage=stages_by_name["uc_legacy_closure_take_up"]
            )
        )
    if "pension_credit_take_up" in stage_names:
        implementations["pension_credit_take_up"] = UKPensionCreditTakeUpStageTransform(
            stage=stages_by_name["pension_credit_take_up"],
            engine=engine,
        )
    if "tv_licence_holding" in stage_names:
        implementations["tv_licence_holding"] = UKTVLicenceHoldingStageTransform(
            stage=stages_by_name["tv_licence_holding"],
            engine=engine,
            contract=stochastic_contract,
        )
    if "child_benefit_take_up" in stage_names:
        implementations["child_benefit_take_up"] = UKChildBenefitTakeUpStageTransform(
            stage=stages_by_name["child_benefit_take_up"],
            engine=engine,
        )
    if "carers_allowance_take_up" in stage_names:
        implementations["carers_allowance_take_up"] = (
            UKCarersAllowanceTakeUpStageTransform(
                stage=stages_by_name["carers_allowance_take_up"],
                engine=engine,
                contract=stochastic_contract,
            )
        )
    if "uc_deduction_attributes" in stage_names:
        implementations["uc_deduction_attributes"] = (
            UKUCDeductionAttributesStageTransform(
                stage=stages_by_name["uc_deduction_attributes"]
            )
        )
    # The high-value copies' own keys and areas on the supports' graph
    # sources, held to the geography block's pins before the stage is built,
    # and their council tax at the committed Band D (microcosm#931).
    if "high_value_home_support" in stage_names:
        implementations["high_value_home_support"] = _GraphSourceTransform(
            lambda sources: UKHighValueHomeSupportStageTransform(
                stage=stages_by_name["high_value_home_support"],
                engine=engine,
                supports=_source_supports(sources, support_pins),
            )
        )
    if "cgt_support_split" in stage_names:
        implementations["cgt_support_split"] = UKCGTSupportSplitStageTransform(
            stage=stages_by_name["cgt_support_split"]
        )
    if "cgt_incidence_clone" in stage_names:
        implementations["cgt_incidence_clone"] = UKCGTIncidenceCloneStageTransform(
            stage=stages_by_name["cgt_incidence_clone"]
        )
    if "hmrc_cgt_gains_spine" in stage_names:
        implementations["hmrc_cgt_gains_spine"] = uk_cgt_spine_stage_transform(
            stages_by_name["hmrc_cgt_gains_spine"]
        )
    if "hmrc_cgt_asset_type_spine" in stage_names:
        implementations["hmrc_cgt_asset_type_spine"] = (
            uk_cgt_asset_type_stage_transform(
                stages_by_name["hmrc_cgt_asset_type_spine"]
            )
        )
    if "cgt_residential_split" in stage_names:
        implementations["cgt_residential_split"] = UKCGTResidentialSplitStageTransform(
            stage=stages_by_name["cgt_residential_split"]
        )
    if "cgt_incidence_anchor" in stage_names:
        implementations["cgt_incidence_anchor"] = UKCGTIncidenceAnchorStageTransform(
            stage=stages_by_name["cgt_incidence_anchor"]
        )
    if "salary_sacrifice" in stage_names:
        implementations["salary_sacrifice"] = UKSalarySacrificeStageTransform(
            stage=stages_by_name["salary_sacrifice"]
        )
    if "student_loans" in stage_names:
        implementations["student_loans"] = UKStudentLoansStageTransform(
            stage=stages_by_name["student_loans"],
            calibration_year=frs_release.calibration_year,
        )
    if "private_school_attendance" in stage_names:
        implementations["private_school_attendance"] = (
            UKPrivateSchoolAttendanceStageTransform(
                stage=stages_by_name["private_school_attendance"],
                engine=engine,
                calibration_year=frs_release.calibration_year,
            )
        )
    if "childcare_copy_take_up" in stage_names:
        implementations["childcare_copy_take_up"] = UKChildcareCopyTakeUpStageTransform(
            contract=stochastic_contract,
            stage=stages_by_name["childcare_copy_take_up"],
        )
    if "pip_points" in stage_names:
        implementations["pip_points"] = UKPIPPointsStageTransform(
            stage=stages_by_name["pip_points"]
        )
    if "trading_allowance_receipts" in stage_names:
        implementations["trading_allowance_receipts"] = (
            UKTradingAllowanceReceiptsStageTransform(
                stage=stages_by_name["trading_allowance_receipts"]
            )
        )
    if "uc_new_claimant_draw" in stage_names:
        implementations["uc_new_claimant_draw"] = UKUCNewClaimantDrawStageTransform(
            stage=stages_by_name["uc_new_claimant_draw"],
            engine=engine,
        )
    if "age_tail" in stage_names:
        implementations["age_tail"] = UKAgeTailStageTransform(
            stage=stages_by_name["age_tail"]
        )
    if args.synthetic_fixture_dir is not None:
        from microcosm.build.uk_runtime.graph_kernels import (
            fixture_stage_plan_inputs,
        )

        fixture_stages, fixture_implementations = fixture_stage_plan_inputs(
            args.synthetic_fixture_dir
        )
        fixture_stage_names = tuple(stage.stage for stage in fixture_stages)
        if fixture_stage_names != tuple(stage_names):
            raise ValueError(
                "Synthetic fixture stage order differs from the current UK spine: "
                f"fixture={fixture_stage_names!r}, current={tuple(stage_names)!r}."
            )
        implementations = dict(fixture_implementations)
        # The fixture's transforms and engine clone at its own
        # config.geographic_clones (microcosm#931), so the request must ask for
        # that count; the geographic_expand node would refuse another, only
        # after the source stages had run.
        fixture_expand = implementations.get("geographic_expand")
        if fixture_expand is not None and fixture_expand.clones != clones:
            raise ValueError(
                "--n-clones differs from the synthetic fixture's "
                "config.geographic_clones, the count its transforms and engine "
                "clone at (microcosm#931)."
            )
        fixture_by_name = {stage.stage: stage for stage in fixture_stages}
        implementations["frs_hmrc_spine_leaves"] = UKFRSHMRCSpineLeavesStageTransform(
            _synthetic_fixture_input(args.synthetic_fixture_dir, "frs_raw"),
            stage=fixture_by_name["frs_hmrc_spine_leaves"],
            sampled_rung=True,
        )
    sampled_root = UKSampledSpineRootTransform(
        implementations["frs_spine"],
        fraction=args.sample_fraction,
        seed=args.sample_seed,
    )
    implementations["frs_spine"] = sampled_root
    if observer is not None:
        implementations = {
            stage_id: ObservedTransform(
                transform,
                stage_id=stage_id,
                produced_column_count=len(stages_by_name[stage_id].outputs),
                observer=observer,
            )
            for stage_id, transform in implementations.items()
        }

    if args.synthetic_fixture_dir is not None:
        graph_sources = _synthetic_graph_sources(args.synthetic_fixture_dir)
    else:
        graph_sources = {"frs": args.frs_raw_dir}
        # A pooled build reads each older FRS year from a source of its own
        # (microcosm#1765).
        for vintage, path in raw_dirs_by_vintage(
            args.frs_raw_dir, getattr(args, "frs_raw_dirs", None) or [], pool
        ).items():
            if vintage != pool.anchor:
                graph_sources[uk_frs_year_source(vintage, anchor=pool.anchor)] = path
        was_person_stages = {
            "was_lisa",
            "isa_subscriptions",
            "company_cars",
        } & set(stage_names)
        if "was_wealth" in stage_names or was_person_stages:
            graph_sources["was"] = args.was_tab
        if was_person_stages:
            graph_sources["was_person"] = args.was_person_tab
        if "nts_bus_travel" in stage_names:
            graph_sources["nts_household"] = args.nts_household_tab
            graph_sources["nts_individual"] = args.nts_individual_tab
            graph_sources["nts_trip"] = args.nts_trip_tab
            graph_sources["nts_stage"] = args.nts_stage_tab
            graph_sources["nts_ticket"] = args.nts_ticket_tab
        if "lcfs_consumption" in stage_names:
            graph_sources["lcfs_household"] = args.lcfs_hh_tab
            graph_sources["lcfs_person"] = args.lcfs_person_tab
            graph_sources["nts_household"] = args.nts_household_tab
            graph_sources["nts_vehicle"] = args.nts_vehicle_tab
        if "etb_vat" in stage_names or "etb_services" in stage_names:
            graph_sources["etb"] = args.etb_tab
        if "aps_occupation" in stage_names:
            graph_sources["aps"] = args.aps_tab
        if "spi_income_band_donors" in stage_names:
            graph_sources["spi"] = args.spi_tab
        if "property_components" in stage_names:
            graph_sources["spi"] = args.spi_tab
        if "hmrc_spi_income_spine" in stage_names:
            graph_sources["spi"] = args.spi_tab
            graph_sources["hmrc_income"] = args.hmrc_ods
        if atomic_supports is not None:
            for system in SYSTEMS:
                graph_sources[CONDITIONED_SOURCES[system]] = _support_path(args, system)
    engine_identity = hashlib.sha256(
        canonical_json_bytes(_rules_engine_provenance())
    ).hexdigest()
    # Each gate phase whose stages place areas holds the area stages' records
    # to the geography block and re-derives the areas on the supports it pins
    # (microcosm#931).
    graph = add_uk_spine_gate_nodes(
        graph,
        spec=spec,
        engine_identity=engine_identity,
        release_candidate=args.release_candidate,
        synthetic_smoke=args.synthetic_fixture_dir is not None,
        geography=geography,
    )
    # The spine and the full build read each stage's evidence from the store,
    # never from a live transform, so each stage frees its result once its
    # evidence is captured.
    kernels = uk_registry(implementations, graph=graph, release_stage_results=True)
    register_spine_gate_kernel(
        kernels, spec=spec, engine=engine, engine_identity=engine_identity
    )
    if args.stage_profile_dir is not None:
        # Each node's RSS and wall time, under its node id; the keys are the
        # unprofiled kernels' (microcosm#931).
        kernels = _profiled_kernels(kernels, args.stage_profile_dir.expanduser())
    return PreparedUKSpineExecution(
        graph=graph,
        kernels=kernels,
        sources=graph_sources,
        spec=spec,
        stage_names=tuple(stage_names),
        stages=tuple(stages),
        engine=engine,
        engine_identity=engine_identity,
        stochastic_contract=stochastic_contract,
        frs_release=frs_release,
        implementations=implementations,
        synthetic_fixture=synthetic_fixture,
        geography=geography,
    )


def main(argv: list[str] | None = None) -> int:
    """Build the spine; a SIGTERM is recorded like Ctrl-C, then exits 143."""
    with raise_on_sigterm():
        try:
            return _main(argv)
        except BuildTerminatedError as terminated:
            raise SystemExit(terminated.exit_code) from terminated


def _main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    rung = UK_SAMPLE_RUNG_TOKENS[args.sample_fraction]
    started_at = time.perf_counter()
    started_ts = datetime.now(UTC)
    predecessor = None
    state = AttemptState(
        build_id=_new_build_id(started_ts),
        identity_digest="unresolved-preflight-digest",
        input_pins_digest="unresolved-preflight-digest",
        phases_reached=["attempt_started"],
        gate_verdicts={
            "pipeline": {
                "verdict": "running",
                "receipt": "pending-build-scoped-spine-receipt",
            }
        },
    )
    code_pin = "unresolved-local-git-code-pin"
    spool_dir = args.spine_h5.parent / "logbook-spool"
    staging_bundle: StagingRunBundleWriterV2 | None = None
    spine_battery: GateBatteryRun | None = None
    emitter = _start_telemetry_emitter(args, state=state)
    try:
        predecessor = resolve_predecessor(args.logbook_prev_row_digest)
        digest = preflight_digest(_PIPELINE)
        state.identity_digest = digest
        state.input_pins_digest = digest
        _validate_args(args)
        # A crash between the H5 write and the sidecar writes must never
        # leave a stale sidecar beside a fresh H5 (adversarial-review
        # finding on #717): clear every output up front, and treat the
        # build sidecar - written last, binding the replay hash - as the
        # marker that the bundle is complete.
        stale_outputs = [
            args.spine_h5,
            args.spine_h5.with_suffix(".build.json"),
            args.spine_h5.with_suffix(".hmrc_replay.json"),
            _spine_gate_report_path(args.spine_h5),
            args.spine_h5.with_suffix(".rung_abort.json"),
        ]
        if args.emit_nonzero_shares is not None:
            stale_outputs.append(args.emit_nonzero_shares)
        for stale in stale_outputs:
            stale.unlink(missing_ok=True)
        staging_bundle = _create_staging_run_bundle(args, state=state)
        if staging_bundle is not None:
            initial_sample = _telemetry_sample(args, None)
            if initial_sample is not None:
                staging_bundle.set_sample(initial_sample)
        _record_stage(
            staging_bundle,
            emitter,
            "configuration",
            "completed",
            smoke=args.smoke,
            sample_mode=("fraction" if args.sample_fraction != 1.0 else "full"),
        )
        code_pin = git_code_pin(_REPOSITORY)
        append_phase(state, "configured")
        prepared = prepare_uk_spine_execution(
            args,
            observer=_stage_observer(staging_bundle, emitter),
        )
        spec = prepared.spec
        graph = prepared.graph
        stage_names = prepared.stage_names
        stages = list(prepared.stages)
        artifact_pins = _artifact_pins(stages, _frs_pool(args).vintages)
        resource_pins = _resource_pins(stages, spec)
        input_artifact_pins = _input_artifact_pins(stages)
        overlapping_pin_roles = set(artifact_pins) & set(input_artifact_pins)
        if overlapping_pin_roles:
            raise ValueError(
                "input artifact roles collide with FRS tab names: "
                f"{sorted(overlapping_pin_roles)}."
            )
        state.input_pins_digest = role_pins_digest(
            _role_pins({**artifact_pins, **input_artifact_pins})
        )
        synthetic_fixture = prepared.synthetic_fixture
        run_config = _logbook_run_config(
            args,
            stage_names=stage_names,
            artifact_pins_digest=state.input_pins_digest,
            synthetic_fixture=synthetic_fixture,
        )
        state.identity_digest = hashlib.sha256(
            canonical_json_bytes(run_config)
        ).hexdigest()
        append_phase(state, "inputs_pinned")
        _record_stage(
            staging_bundle,
            emitter,
            "input_verification",
            "completed",
            stage_count=len(stage_names),
            input_artifact_count=len(artifact_pins) + len(input_artifact_pins),
        )
        stochastic_contract = prepared.stochastic_contract
        frs_release = prepared.frs_release
        spine_gate_path = _spine_gate_report_path(args.spine_h5)
        spine_gate_manifest = _spine_gate_manifest_from_spec(spec)
        spine_battery = (
            GateBatteryRun(
                spine_gate_manifest,
                release_id=state.build_id,
                report_path=spine_gate_path,
                release_candidate=args.release_candidate,
                synthetic_smoke=args.synthetic_fixture_dir is not None,
                registry=UK_GATE_REGISTRY,
            )
            if spine_gate_manifest is not None
            else None
        )
        checkpoint_root = (
            args.checkpoint_dir
            if args.checkpoint_dir is not None
            else args.spine_h5.parent / f".{args.spine_h5.stem}.checkpoints"
        )
        compiled_graph = compile_graph(graph)
        # The spine reads only its final version from the manifest, so the run
        # frees every other version once nothing reads it.
        final_version = compiled_graph.versions[stage_names[-1]]
        graph_store = ContentStore(checkpoint_root / "node-graph")
        graph_manifest = run_graph(
            compiled_graph,
            sources=prepared.sources,
            store=graph_store,
            kernels=prepared.kernels,
            resume="auto",
            decisions=(),
            retain_populations=(final_version,),
            _population_observer=_graph_progress_observer(
                _ACTIVE_EMITTER, total=len(compiled_graph.order)
            ),
            _population_observer_detach=False,
        )
        # Saving the graph's manifest, schema and run evidence and reading the
        # stored stage artifacts back takes seconds on a full-scale spine, so
        # it is a stage of its own rather than time between two stages.
        _record_stage(staging_bundle, emitter, "graph_evidence_capture", "started")
        graph_manifest.save(checkpoint_root / "spine.graph.json")
        save_uk_graph_schema(graph, checkpoint_root, scope="raw_spine", spec=spec)
        import resource

        capture_started = time.perf_counter()
        capture_rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        graph_evidence_path = save_run_evidence(
            compiled_graph,
            graph_manifest,
            store=graph_store,
            directory=checkpoint_root
            / "graph-evidence"
            / (graph_attempt_id := uuid.uuid4().hex),
            attempt_id=graph_attempt_id,
            phase="spine",
            artifact_summaries=UK_SUMMARY_PROVIDERS,
        )
        capture_record = {
            "phase": "spine",
            "wall_s": round(time.perf_counter() - capture_started, 3),
            "maxrss_before_bytes": capture_rss_before,
            "maxrss_after_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        with (checkpoint_root / "evidence-capture-timing.jsonl").open(
            "a", encoding="utf-8"
        ) as sink:
            sink.write(json.dumps(capture_record, sort_keys=True) + "\n")
        print(
            f"evidence capture spine: {capture_record['wall_s']:.1f}s, peak RSS "
            f"{capture_record['maxrss_after_bytes'] / 2**30:.2f} GiB",
            file=sys.stderr,
            flush=True,
        )
        graph_run_reference = json.loads(graph_evidence_path.read_text())["runs"][-1]
        graph_declaration_path = (
            graph_evidence_path.parent / graph_run_reference["graph"]["path"]
        )
        graph_manifest_path = (
            graph_evidence_path.parent / graph_run_reference["manifest"]["path"]
        )
        graph_schema_path = save_uk_graph_schema(
            graph, graph_evidence_path.parent, scope="raw_spine", spec=spec
        )
        frame = graph_manifest.population(final_version)
        records = _graph_stage_records(
            manifest=graph_manifest,
            store=graph_store,
            stages=stages,
            frame=frame,
        )
        stored_stages = load_spine_stage_artifacts(
            graph_manifest, graph_store, stage_names=stage_names
        )
        stored_evidence = spine_sidecar_evidence(stored_stages)
        _record_stage(staging_bundle, emitter, "graph_evidence_capture", "completed")
        sampling = stored_evidence["sampling"]
        sample = _telemetry_sample(args, sampling)
        if staging_bundle is not None and sample is not None:
            staging_bundle.set_sample(sample)
        _record_stage(
            staging_bundle,
            emitter,
            "sampling",
            "completed",
            realized_household_rows=(
                len(frame.table("household"))
                if sampling is None
                else sampling.get(
                    "realized_household_rows",
                    sampling.get("post_household_count"),
                )
            ),
        )
        _record_stage(staging_bundle, emitter, "validation", "started")
        if spine_battery is not None:
            materialize_spine_gate_reports(
                graph_manifest,
                graph_store,
                battery=spine_battery,
                gates=spine_gate_manifest,
            )
        if spine_battery is not None:
            append_phase(state, "spine_gates_evaluated")
        _record_stage(
            staging_bundle,
            emitter,
            "validation",
            "completed",
            entity_row_counts=_entity_row_counts(frame),
        )
        append_phase(state, "spine_built")
        _record_stage(staging_bundle, emitter, "spine_h5_creation", "started")
        output = write_uk_national_frame(frame, args.spine_h5)
        if args.smoke:
            _mark_non_release_h5(output, build_id=state.build_id)
        # The output's file digest, measured once its last byte is written
        # (smoke marking included). The sidecar, the stage event, a
        # ``<h5>.sha256`` file and the Logbook pipeline verdict carry it, so a
        # downstream build pins exactly this file.
        output_file = file_artifact(output)
        _write_sha256_file(output, str(output_file["sha256"]))
        _record_stage(
            staging_bundle,
            emitter,
            "spine_h5_creation",
            "completed",
            size_bytes=int(output_file["size_bytes"]),
            sha256=output_file["sha256"],
        )
        append_phase(state, "spine_written")
        if args.checkpoint_dir is not None:
            _record_stage(staging_bundle, emitter, "checkpoint_h5_creation", "started")
            _copy_spine_checkpoint(output, args.checkpoint_dir / "frs_spine.h5")
            _record_stage(
                staging_bundle,
                emitter,
                "checkpoint_h5_creation",
                "completed",
                size_bytes=int(output_file["size_bytes"]),
                sha256=output_file["sha256"],
            )
            append_phase(state, "checkpoint_written")
        _record_stage(staging_bundle, emitter, "sidecar_creation", "started")
        sidecar_path = output.with_suffix(".build.json")
        replay_sidecar_path = output.with_suffix(".hmrc_replay.json")
        replay_metadata = stored_stages["hmrc_spi_income_spine"]["checkpoint_metadata"]
        if (
            not isinstance(replay_metadata, dict)
            or "replay_payload" not in replay_metadata
        ):
            raise RuntimeError("HMRC SPI spine stage did not record replay evidence.")
        atomic_write_json(replay_sidecar_path, replay_metadata["replay_payload"])
        append_phase(state, "hmrc_replay_sidecar_written")
        replay_bytes = replay_sidecar_path.read_bytes()
        replay_binding = {
            "filename": replay_sidecar_path.name,
            "report_kind": str(json.loads(replay_bytes).get("report_kind", "")),
            "sha256": hashlib.sha256(replay_bytes).hexdigest(),
        }
        sidecar = _build_sidecar(
            frame=frame,
            stages=stages,
            records=records,
            artifact_pins=artifact_pins,
            resource_pins=resource_pins,
            input_artifact_pins=input_artifact_pins,
            hmrc_replay=replay_binding,
            stochastic_contract_sha256=stochastic_contract.resource_sha256,
            frs_vintage=frs_release.vintage,
            sampling=sampling,
            frs_vintages=_frs_pool(args).vintages,
            non_release=args.smoke,
            release_posture=(
                "non_release_smoke"
                if args.smoke
                else "release_candidate"
                if args.release_candidate
                else "development"
            ),
            synthetic_fixture=synthetic_fixture,
            staging_delivery=_staging_delivery(args, staging_bundle),
            spine_gate_report=(
                {
                    "path": str(spine_gate_path),
                    "sha256": hashlib.sha256(spine_gate_path.read_bytes()).hexdigest(),
                }
                if spine_gate_path.is_file()
                else None
            ),
            engine=prepared.engine,
            geography=prepared.geography,
        )
        sidecar["operation_inventory"] = list(uk_spine_operation_inventory(graph, spec))

        # Relative to the sidecar, so a checkpoint moved with its evidence
        # directory keeps resolvable links and records no machine-local paths.
        def _checkpoint_link(path: Path) -> str:
            return Path(
                os.path.relpath(path.resolve(), sidecar_path.parent.resolve())
            ).as_posix()

        sidecar["graph_manifest"] = {
            "path": _checkpoint_link(graph_manifest_path),
            "key": graph_manifest.key,
            "sha256": hashlib.sha256(graph_manifest_path.read_bytes()).hexdigest(),
        }
        sidecar["graph_declaration"] = {
            "path": _checkpoint_link(graph_declaration_path),
            "sha256": hashlib.sha256(graph_declaration_path.read_bytes()).hexdigest(),
        }
        sidecar["graph_schema"] = {
            "path": _checkpoint_link(graph_schema_path),
            "sha256": hashlib.sha256(graph_schema_path.read_bytes()).hexdigest(),
        }
        sidecar["graph_execution_evidence"] = {
            "path": _checkpoint_link(graph_evidence_path),
            "sha256": hashlib.sha256(graph_evidence_path.read_bytes()).hexdigest(),
        }
        sidecar["output"] = dict(output_file)
        stage_evidence = stored_evidence["stage_evidence"]
        if stage_evidence:
            sidecar["stage_evidence"] = stage_evidence
        fit_weight_records = stored_evidence["fit_weight_records"]
        if fit_weight_records:
            sidecar["fit_weight_records"] = fit_weight_records
        atomic_write_json(sidecar_path, sidecar)
        _record_stage(
            staging_bundle,
            emitter,
            "sidecar_creation",
            "completed",
            size_bytes=sidecar_path.stat().st_size,
        )
        append_phase(state, "build_sidecar_written")
        if args.emit_nonzero_shares is not None:
            final_columns = list(
                dict.fromkeys(
                    column
                    for record in records
                    for column in (*record.produced, *record.rewrote)
                    if column not in _UNREPORTED_SHARE_COLUMNS
                )
            )
            atomic_write_json(
                args.emit_nonzero_shares,
                {
                    "stages": {
                        record.stage: _reported_shares(record.nonzero_share)
                        for record in records
                    },
                    "final": _nonzero_shares(frame, final_columns),
                },
            )
            append_phase(state, "nonzero_shares_written")
        if staging_bundle is not None:
            staging_bundle.complete(
                message=(
                    "Non-release smoke verification completed."
                    if args.smoke
                    else "UK spine staging run completed."
                )
            )
            # Before the emitter records the outcome; with --staging-read-back
            # a failed read-back fails the build.
            confirm_final_commit(
                staging_bundle, emitter, read_back=bool(args.staging_read_back)
            )
            staging_bundle.validate_local_bundle()
            sidecar["staging_delivery"] = staging_bundle.delivery_summary
            atomic_write_json(sidecar_path, sidecar)
        state.artifact_location = local_artifact_reference(
            output,
            repository_hint=_REPOSITORY,
        )
        state.gate_verdicts = {
            "pipeline": {
                "verdict": "passed",
                "receipt": local_artifact_reference(
                    sidecar_path, repository_hint=_REPOSITORY
                ),
                "artifact_sha256": output_file["sha256"],
            }
        }
        if spine_gate_path.is_file():
            gate_payload = json.loads(spine_gate_path.read_text(encoding="utf-8"))
            for gate_id, payload in gate_payload.get("gates", {}).items():
                state.gate_verdicts[str(gate_id)] = {
                    "verdict": str(payload.get("status")),
                    "receipt": (
                        f"{local_artifact_reference(spine_gate_path, repository_hint=_REPOSITORY)}"
                        f"#/gates/{gate_id}"
                    ),
                }
        spool_path = _record_attempt(
            state=state,
            started_at=started_at,
            started_ts=started_ts,
            code_pin=code_pin,
            disposition="iterating",
            predecessor=predecessor,
            rung=rung,
            spool_dir=spool_dir,
        )
        print(f"Wrote FRS spine H5: {output}", file=sys.stderr)
        print(f"Wrote Logbook row: {spool_path}", file=sys.stderr)
    except KeyboardInterrupt as interrupt:
        # An operator's Ctrl-C or a SIGTERM (BuildTerminatedError) discards the
        # attempt: the telemetry closes failed (INTERRUPTED or TERMINATED), the
        # row is recorded, and the interrupt propagates.
        _close_failed_telemetry(staging_bundle, emitter, interrupt)
        try:
            receipt_path = write_error_receipt(
                error_receipt_path(args.spine_h5.parent, build_id=state.build_id),
                state=state,
                pipeline=_PIPELINE,
                error=interrupt,
            )
            apply_error_verdict(
                state,
                local_artifact_reference(receipt_path, repository_hint=_REPOSITORY),
            )
            _record_attempt(
                state=state,
                started_at=started_at,
                started_ts=started_ts,
                code_pin=code_pin,
                disposition=classify_failure(interrupt).disposition,
                predecessor=predecessor,
                rung=rung,
                spool_dir=spool_dir,
            )
        except Exception:
            pass
        raise
    except Exception as error:
        if spine_battery is not None:
            # A run the assembled gate blocked never returned a manifest for
            # the success-path materialisation; the refusal carries the
            # stored report, and the battery writes ``spine_gates.json``
            # before the block error replaces the graph's own wrapper, so
            # the receipt and the operator message both name the report.
            try:
                materialize_blocked_spine_gate_report(error, battery=spine_battery)
            except GateBatteryBlockedError as blocked:
                error = blocked
        rung_abort = _is_sampled(args) and _exception_chain_contains(
            error, _RUNG_NAMED_EDGE_SIGNATURE
        )
        _close_failed_telemetry(staging_bundle, emitter, error, rung_abort=rung_abort)
        if rung_abort:
            rung_abort_path = args.spine_h5.with_suffix(".rung_abort.json")
            receipt = _rung_abort_receipt(args, error=error)
            atomic_write_json(rung_abort_path, receipt)
            state.gate_verdicts = {
                "uk_frs_spine_rung_abort": {
                    "verdict": "aborted",
                    "receipt": (
                        f"{local_artifact_reference(rung_abort_path, repository_hint=_REPOSITORY)}"
                        "#/named_edge"
                    ),
                }
            }
            append_phase(state, "rung_aborted")
            _record_attempt(
                state=state,
                started_at=started_at,
                started_ts=started_ts,
                code_pin=code_pin,
                disposition="discarded",
                predecessor=predecessor,
                rung=rung,
                spool_dir=spool_dir,
            )
            print(json.dumps(receipt, indent=2, sort_keys=True))
            return _RUNG_ABORT_EXIT_CODE
        try:
            receipt_path = write_error_receipt(
                error_receipt_path(args.spine_h5.parent, build_id=state.build_id),
                state=state,
                pipeline=_PIPELINE,
                error=error,
            )
            apply_error_verdict(
                state,
                local_artifact_reference(receipt_path, repository_hint=_REPOSITORY),
            )
            _record_attempt(
                state=state,
                started_at=started_at,
                started_ts=started_ts,
                code_pin=code_pin,
                disposition="failed",
                predecessor=predecessor,
                rung=rung,
                spool_dir=spool_dir,
            )
        except Exception:
            pass
        print(f"UK FRS spine build failed: {error}", file=sys.stderr)
        return 1
    except BaseException as error:
        # Preserve operator interrupts and system exits after recording failure.
        if emitter.available:
            emitter.fail(error)
        raise
    else:
        if emitter.available:
            emitter.complete()
        return 0
    finally:
        emitter.close()


if __name__ == "__main__":
    raise SystemExit(main())
