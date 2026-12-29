"""UK bindings for the country-agnostic gate battery (microcosm#611).

The UK's checks are declared in ``uk/checks.json``, each under a check name
that is unique across countries: every UK check name starts with ``uk_``,
and each stage receipt check is ``uk_stage_<check>``. This module supplies
the other half of the contract — :data:`UK_CHECK_BINDINGS`, the
:class:`~microcosm.build.gate_battery.GateBinding` implementations that know
where each check's evidence lives in an
:class:`~microcosm.build.gate_battery.EvidenceContext` and how declared
spec parameters become gate arguments. Callers look them up by name through
:func:`microcosm.build.check_registry.check_bindings` (``"uk"``), never here.
The gate *comparisons* stay in
:mod:`microcosm.build.uk_runtime.terminal_gates` and
:mod:`microcosm.build.uk_runtime.weighted_integrity`, unchanged: a
binding adapts evidence, it never re-implements a verdict, so the
migration onto the battery executor is behaviour-preserving by
construction (the differential test pins it).

Evaluators that mint another result name (such as ``release_input_coverage``
or ``aggregate_vs_admin``) have their verdicts re-minted under the declared
check name, because the battery executor fails a gate closed when the
returned name disagrees with the declared one. Each renamed binding accepts
its old declared name and its old minted name (``legacy_names``). Any
*other* unexpected name passes through untouched so that check keeps
biting.

The evidence surface handed to the legacy gate modules (the three entity
tables plus period, weight-kind, and mass-log metadata) lives in
:mod:`microcosm.build.uk_runtime.national_frame` as the single copy shared
with the legacy report evaluator; the Frame-typed input-mass parity gate
reads the frame directly and skips it.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime
from types import MappingProxyType, ModuleType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.build_commit_check import (
    BUILD_COMMIT_ON_MAIN,
    REFERENCE_IS_CURRENT_BUILD,
    build_commit_on_main,
    reference_is_current_build,
)
from microcosm.build.country_spec import country_resource, load_country_spec
from microcosm.build.current_build_comparison import (
    CURRENT_BUILD_COMPARISON,
    current_build_comparison,
)
from microcosm.build.gate_battery import (
    EvaluatorBinding,
    EvidenceContext,
    FunctionBinding,
    GateBinding,
)
from microcosm.build.gates import (
    GateResult,
    aggregate_admin_gate,
    area_support_below_floor,
    area_support_gate,
    column_implication_gate,
    enum_domain_gate,
    ledger_compile_parity_gate,
    nonnegative_columns_gate,
    per_family_fit_gate,
    support_gate,
    target_surface_gate,
    weights_audit_gate,
)
from microcosm.build.uk_runtime.cgt_projection import (
    UK_CGT_PROJECTION_ARTIFACT_KEY,
    UKCGTProjection,
)
from microcosm.build.uk_runtime.diagnostics import uk_support_family_weights
from microcosm.build.uk_runtime.donor_aging import (
    declared_plan_name,
    plan_column_factor_ranges,
    resolve_uk_donor_aging_plan,
)
from microcosm.build.uk_runtime.frs_take_up import uk_take_up_signal_gate
from microcosm.build.uk_runtime.geography_ladder import uk_geography_ladder_gate
from microcosm.build.uk_runtime.high_value_home_gates import (
    high_value_home_benchmarks_gate,
    high_value_home_support_gate,
)
from microcosm.build.uk_runtime.hmrc_capital_gains import (
    HMRC_CGT_CONDITIONING_RESOURCE,
    load_hmrc_cgt_conditioning_facts,
)
from microcosm.build.uk_runtime.household_base_checks import (
    HOUSEHOLD_BASE_CHECK_ARTIFACTS,
    evaluate_household_base_geography,
    evaluate_household_base_isa_income_contract,
    evaluate_household_base_national_shape,
    evaluate_household_base_package,
    evaluate_household_base_release_candidate,
    evaluate_household_base_roster,
    evaluate_household_base_spine_checks,
    evaluate_national_area_basis_exclusion_signed,
    evaluate_no_clone_index,
    evaluate_reform_validation_complete,
    evaluate_score_receipt,
)
from microcosm.build.uk_runtime.ledger_targets import (
    LOCAL_REGISTRY_PARITY_FIXTURE_RESOURCE,
    align_uk_local_registry_parity_fixture,
    align_uk_national_registry_parity_fixture,
)
from microcosm.build.uk_runtime.local_release_checks import (
    CANDIDATE_MANIFEST,
    EVALUATED_ON,
    local_census_uprating,
    local_doctrine,
    local_holdout_record,
    local_measure_exclusions_in_force,
    local_measure_resolution,
    local_size_doctrine,
)
from microcosm.build.uk_runtime.local_targets import (
    load_uk_local_geography_contract,
    metric_names,
)
from microcosm.build.uk_runtime.national_frame import (
    UK_RELEASE_LINES,
    _uk_gate_surface,
    uk_release_export_dropped_columns,
    uk_release_export_frame,
)
from microcosm.build.uk_runtime.release_input_coverage import (
    assert_uk_release_input_coverage_build_stages,
    assert_uk_release_input_coverage_manifest_current,
    uk_release_input_coverage_gate,
)
from microcosm.build.uk_runtime.source_runtime import UK_NONNEGATIVE_OUTPUTS_BY_STAGE
from microcosm.build.uk_runtime.stage_health import (
    ATOMIC_AREA_SUPPORTS_ARTIFACT,
    SPINE_GEOGRAPHY_ARTIFACT,
    frs_year_receipts,
    frs_years_gate_result,
    uk_stage_health_gate,
)
from microcosm.build.uk_runtime.terminal_gates import (
    UKZeroWeightStratumDeclaration,
    _household_weights,
    _missing_fit_weight_evidence_gate,
    uk_cgt_projection_entrants_gate,
    uk_default_degenerate_reviewed_exclusions,
    uk_default_local_target_fit_reviewed_exclusions,
    uk_default_target_fit_reviewed_exclusions,
    uk_degenerate_release_surface_gate,
    uk_export_surface_gate,
    uk_named_target_fit_gate,
    uk_target_fit_gate,
    uk_target_surface_gate,
    uk_weight_ess_gate,
    uk_weight_ratio_gate,
    uk_zero_weight_strata_gate,
)
from microcosm.build.uk_runtime.weighted_integrity import (
    UK_DEGENERATE_EXCLUSION_REGISTER_RESOURCE,
    UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
    UK_INPUT_MASS_REFERENCE_REGISTRY,
    UK_LOCAL_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE,
    UK_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE,
    UKInputMassParityPolicy,
    UKReviewedExclusion,
    _input_mass_reference_evidence_sha256,
    coerce_input_mass_reference_registry,
    coerce_reviewed_exclusions,
    load_uk_local_area_support_exclusion_register,
    uk_default_input_mass_reviewed_exclusions,
    uk_input_mass_carriers,
    uk_input_mass_parity_gate,
    uk_input_mass_totals,
)
from microcosm.calibrate.registry import TargetSpec
from microcosm.frame import Frame

__all__ = [
    "UK_CHECK_BINDINGS",
    "UK_CHRONICLE_FEED_PIN_MISMATCHES",
    "UK_GATE_REGISTRY_MODULES",
    "UK_STAGE_RECEIPT_CHECKS",
    "UKGateBinding",
    "UKStageReceiptBinding",
    "uk_gate_registry_modules",
]


#: The shared re-minting binding under the UK name its callers and tests use.
#: It moved unchanged to the battery module, where the US bindings can share
#: it (microcosm#1585 item 11).
UKGateBinding = EvaluatorBinding


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------


def _evaluate_release_input_coverage_manifest_current(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    """The preflight's check: the committed coverage manifest is current.

    It reads the engine and the manifest only, so it needs no frame. Its
    result keeps the name and details the preflight recorded when it was a
    mode of ``release_input_coverage``, re-minted under its own check name.
    """

    assert_uk_release_input_coverage_manifest_current(
        engine=context.artifacts["coverage_engine"],
        manifest=context.artifacts.get("coverage_manifest"),
    )
    return GateResult(
        name="release_input_coverage",
        passed=True,
        details={"check": "manifest_current"},
    )


def _evaluate_release_input_coverage(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    engine = context.artifacts["coverage_engine"]
    manifest = context.artifacts.get("coverage_manifest")
    # The release cut supplies the spine frame the stages produced, so the
    # family build-state half reads importance weights and stage receipts
    # where they live; the coverage halves read the frame the release writes.
    # On the full build the terminal gates hold the raw calibrated frame, so
    # the export drops leave first: a column the release drops (the
    # formula-owned property_wealth, microcosm#1106) is a reviewed exclusion,
    # and the raw frame would otherwise report it as a stale exclusion.
    # The spine frame itself (the certifier's ``--spine-h5``), or the spine
    # checkpoint's published build state (weight kind, period, mass log: all
    # the build-state half reads) when a graph build hands it over.
    spine_frame = context.artifacts.get("spine_frame")
    if spine_frame is None:
        # Never the calibrated frame: its weights are the solve's, so the
        # build-state half would judge the wrong frame (the first K=25 build
        # failed all 17 families on weight kind that way). The binding's
        # artifact selector marks the gate evidence_absent before this point;
        # this refusal is the backstop.
        raise ValueError(
            "release_input_coverage needs the spine build state: the certifier "
            "supplies --spine-h5 and a graph build the checkpoint's "
            "spine_build_state artifact; none arrived, so the family "
            "build-state half cannot be evaluated."
        )
    if isinstance(spine_frame, Frame):
        build_state = _uk_gate_surface(spine_frame)
    else:
        build_state = spine_frame
    # The required inputs are the ones the cut's reference build carries
    # (microcosm#1095); the artifact selector marks the gate evidence_absent
    # when no reference surface arrived.
    # The export of the context's line: on the national line the geographic
    # clone indices leave too (microcosm#931). The line is read raw: the
    # export refuses one it does not know.
    return uk_release_input_coverage_gate(
        _uk_gate_surface(
            uk_release_export_frame(
                context.frame, line=context.artifacts.get("release_line")
            )
        ),
        engine,
        reference_surface=context.artifacts["reference_surface"],
        manifest=manifest,
        build_state_frame=build_state,
    )


def _evaluate_source_coverage(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    stage_names = tuple(str(name) for name in context.artifacts["build_stage_names"])
    assert_uk_release_input_coverage_build_stages(
        stage_names, manifest=context.artifacts.get("coverage_manifest")
    )
    return GateResult(
        name="source_coverage",
        passed=True,
        details={"stage_names": stage_names},
    )


def _evaluate_calibration_reference_coverage(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    if parameters:
        raise ValueError("calibration_reference_coverage takes no parameters.")
    evidence = context.artifacts["national_calibration"]
    declared = int(evidence["activated_reference_count"])
    resolved = int(evidence["resolved_reference_count"])
    matrix = int(evidence["matrix_target_count"])
    passed = declared == resolved == matrix
    return GateResult(
        name="calibration_reference_coverage",
        passed=passed,
        failures=()
        if passed
        else (
            f"Activated/resolved/matrix target counts differ: {declared}/{resolved}/{matrix}.",
        ),
        details={"activated": declared, "resolved": resolved, "matrix": matrix},
    )


#: The stage-health checks that read the phase's frame beside their stage's
#: receipt: the band donors' check recomputes a capped seating's seats from
#: the transferred phase's frame, the copy area check compares each copy with
#: its parent there, the council-tax check holds each household's reductions
#: within its bill there, and the area mapping check re-derives every
#: household's ladder from its phase's frame (microcosm#931). Every other
#: check reads its receipt alone and runs without a frame.
_STAGE_HEALTH_FRAME_CHECKS = frozenset(
    {
        "spi_income_band_donor_support",
        "copy_area_agreement",
        "council_tax_reduction_within_bill",
        "atomic_mapping_integrity",
    }
)
#: The one stage-health check that reads evidence artifacts beside the stage
#: evidence: the area mapping check reads the spine's geography block and the
#: bytes of the conditioned supports it pins, which the spine gate kernel
#: hands the gates of a node that carries the block (microcosm#931). Without
#: them its gate is evidence_absent.
_STAGE_HEALTH_BINDING_CHECK = "atomic_mapping_integrity"


def _stage_health_requires_frame(check: str) -> bool:
    return check in _STAGE_HEALTH_FRAME_CHECKS


def _stage_health_required_artifacts(check: str) -> frozenset[str]:
    if check == _STAGE_HEALTH_BINDING_CHECK:
        return frozenset(
            {"stage_evidence", SPINE_GEOGRAPHY_ARTIFACT, ATOMIC_AREA_SUPPORTS_ARTIFACT}
        )
    return frozenset({"stage_evidence"})


def _evaluate_stage_health(
    context: EvidenceContext, parameters: Mapping[str, Any], check: str
) -> GateResult:
    stage = str(parameters["stage"])
    evidence_by_stage = context.artifacts["stage_evidence"]
    if not isinstance(evidence_by_stage, Mapping):
        raise TypeError("stage_evidence must map stage names to receipt payloads.")
    receipt = evidence_by_stage.get(stage)
    if not isinstance(receipt, Mapping):
        raise ValueError(f"stage_evidence has no receipt object for {stage!r}.")
    binding = check == _STAGE_HEALTH_BINDING_CHECK

    def health(evidence: Mapping[str, object]) -> GateResult:
        return uk_stage_health_gate(
            evidence=evidence,
            stage=stage,
            check=check,
            parameters=parameters,
            frame=context.frame if _stage_health_requires_frame(check) else None,
            geography=(
                context.artifacts.get(SPINE_GEOGRAPHY_ARTIFACT) if binding else None
            ),
            supports=(
                context.artifacts.get(ATOMIC_AREA_SUPPORTS_ARTIFACT)
                if binding
                else None
            ),
        )

    # A stage the build ran once per pooled FRS year keeps each year's
    # receipt (microcosm#1765), and the check holds each one on its own. No
    # check that reads the frame is declared on such a stage, since the frame
    # holds every year's rows.
    by_year = frs_year_receipts(receipt)
    if by_year is None:
        return health(receipt)
    return frs_years_gate_result(
        stage, check, {vintage: health(year) for vintage, year in by_year.items()}
    )


def _stage_health_evidence(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> object:
    stage = str(parameters["stage"])
    evidence_by_stage = context.artifacts["stage_evidence"]
    if not isinstance(evidence_by_stage, Mapping):
        raise TypeError("stage_evidence must map stage names to receipt payloads.")
    return {stage: evidence_by_stage.get(stage)}


#: The stage receipt checks: each receipt check that
#: :func:`~microcosm.build.uk_runtime.stage_health.uk_stage_health_gate`
#: evaluates is a check of its own, declared in ``uk/checks.json`` as
#: ``uk_stage_<check>``.
UK_STAGE_RECEIPT_CHECKS: tuple[str, ...] = (
    "age_tail_targets",
    "apprentice_draw",
    "area_home_values",
    "atomic_mapping_integrity",
    "bus_pricing",
    "bus_support_pricing",
    "bus_travel_facts",
    "cgt_asset_type_summary",
    "cgt_imputation_summary",
    "cgt_incidence_anchor",
    "cgt_incidence_mass",
    "cgt_residential_split",
    "cgt_support_split",
    "child_benefit_take_up",
    "company_cars",
    "consumption_basis",
    "copy_area_agreement",
    "council_tax_reduction_within_bill",
    "decile_fit",
    "energy_rake",
    "excise_quantities",
    "frs_annual_income_spells",
    "gambling_participation",
    "high_value_home_support",
    "household_composition",
    "isa_subscriptions",
    "isa_subscriptions_invariants",
    "latent_attribute_realization",
    "legacy_closure_take_up",
    "occupation_redraw",
    "pension_credit_take_up",
    "property_components",
    "property_purchases",
    "realization_target",
    "recomposed_totals",
    "road_fuel_incidence",
    "road_fuel_level",
    "source_signal",
    "spi_benefit_coherence",
    "spi_hourly_pay",
    "spi_income_band_donor_support",
    "spi_income_spine",
    "spi_support_channel",
    "student_loan_plans",
    "sub_major_draw",
    "support_clip",
    "take_up_signal",
    "uc_take_up",
    "was_lisa_anchor",
    "wealth_coherence",
)

#: The parameters a stage receipt check routes to its receipt's check: the
#: union every receipt check reads, so each binding accepts every entry the
#: one ``stage_health`` binding accepted before the checks were named.
_STAGE_RECEIPT_PARAMETER_KEYS: frozenset[str] = frozenset(
    {
        "stage",
        "columns",
        "exempt_columns",
        "max_clipped_low_rows_by_column",
        "max_clipped_high_rows_by_column",
        "target",
        "maximum_abs_realization_deviation",
        "allow_cap_bound",
        "stocks",
        # microcosm#1049 student_loan_plans stage-health check.
        "maximum_stock_relative_deviation",
        "maximum_relative_mass_imbalance",
        "spi_prior_mass_share",
        # microcosm#1069 c6 spi_support_channel stage-health check.
        "pension_age_spi_prior_mass_share",
        # microcosm#1069 c7 pension_credit_take_up stage-health check.
        "maximum_take_up_deviation",
        "minimum_entitled_units",
        # microcosm#1334 uc_take_up stage-health check.
        "maximum_caseload_deviation",
        "maximum_reachable_pool_deviation",
        # frs_annual_income_spells stage-health check.
        "pay_concept_ratio_bounds",
        "annual_over_current_earners_bounds",
        "minimum_observed_pay_share",
        # microcosm#1095 spi_benefit_coherence stage-health check.
        "zeroed_columns",
        "restored_columns",
        "restored_within_earnings_limit_columns",
        # microcosm#1063 child_benefit_take_up stage-health check; its
        # per-age standard errors from María's ruling of 2026-11-10
        # (microcosm#931).
        "maximum_claim_rate_deviation",
        "maximum_age_claim_rate_deviation",
        "maximum_age_claim_rate_standard_errors",
        "minimum_age_child_rows",
        "maximum_opt_out_share_deviation",
        "minimum_eligible_family_units",
        # microcosm#1508: the SPI copies' redrawn reports.
        "maximum_copy_report_rate_deviation",
        # microcosm#1095 take_up_signal stage-health check (María's
        # ruling of 2026-10-29: the flags at their drawing stages).
        "maximum_share_deviation",
        "under_two_usage_maximum_share_deviation",
        "outputs",
        "absolute_tolerance",
        "household_weight_kind",
        "minimum_spi_households",
        # microcosm#1240 high_value_home_support stage-health check.
        "stratum_lower",
        "copies",
        "minimum_identity_rows",
        "minimum_target_count",
        "minimum_signal_rows",
        "structural_zero_columns",
        "maximum_relative_deviation",
        # #791 household_composition stage-health check.
        "max_grid_reciprocity_mismatches",
        "require_partition_closure",
        # #725 cgt_asset_type_summary stage-health check.
        "maximum_solve_relative_error",
        "support_bounds_resource",
        "minimum_band_rows",
        # #970 cgt_incidence_anchor stage-health check.
        "maximum_relative_composition_error",
        "maximum_pair_relative_error",
        "minimum_pair_count",
        # #1045 cgt_support_split stage-health check: the split rule's
        # declared constants and the conservation tolerance.
        "clone_split_factor",
        "headroom",
        "maximum_copy_weight",
        "maximum_relative_mass_deviation",
        # #1063 cgt_residential_split stage-health check: the
        # identities' tolerance and the arm-count ceiling.
        "maximum_identity_relative_error",
        "maximum_liable_gainers_per_household",
        # #1063 c9 lcfs support_clip check: the declared donor floor.
        "donor_floor",
        # spi_income_band_donor_support check (PolicyEngine/chronicle#280
        # lane; mass-conserving since #1063): the reserved bands, the
        # seating rule's constants and the funding floor.
        "band_lower_bounds",
        "minimum_donors_per_band",
        "maximum_donor_weight",
        "minimum_funding_factor",
        "maximum_band_taxpayer_deviation",
        # #890 energy_rake check: NEED shape at the DESNZ level at
        # prior weights, with the published gas-connected share, and
        # a converged (not truncated) terminal residual (#1012).
        "margins",
        "margins_period_value",
        "maximum_connected_share_deviation",
        "convergence_window_sweeps",
        "maximum_residual_change_over_window",
        # #1418: the bounds on an ONS-spend level over Energy Trends',
        # which catch a wrong input row the recomputation shares, and
        # the QEP payment method the stage must price at.
        "ons_level_to_energy_trends_ratio",
        "qep_payment_method",
        # #930 bus_travel_facts check: NTS0313 incidence and NTS0303
        # trip rates recomputed from the vendored rows.
        "trip_rates_period_value",
        "maximum_user_share_deviation",
        "maximum_trip_rate_deviation",
        # #1063 wealth_coherence check: the reviewed excess of owner
        # households without a main-residence value over the donor's.
        "maximum_owner_share_without_main_residence_excess",
        # #1113 road_fuel_level check: the ceiling on the LCFS donor
        # share of other personal-transport fuels netted off 07.2.2.
        "maximum_other_fuels_share",
        # #1359 excise_quantities check: the ceiling on the donor
        # share whose published total sits beside its diary lines, and
        # the support band each excise share must rest on.
        "maximum_parent_residual_share",
        "required_support_band",
        # #1359 gambling_participation check: how far a stratum's
        # topped-up share may sit from its published target, and the
        # bounds on the scale that anchors the added stakes.
        "maximum_stratum_shortfall",
        "amount_scale_bounds",
        # #1415 isa_subscriptions check: how far a total may sit from
        # its target, and how far person balances may miss the
        # household draws they split.
        "maximum_relative_total_deviation",
        "maximum_household_sum_error_gbp",
        # The company_cars check (dashboard #316): how far SPI-channel
        # pay plus its carved benefits may miss the tape's total.
        "maximum_pay_identity_error_gbp",
        # The occupation_redraw check (microcosm#1490): the held-out
        # log-loss gain over the constant, the calibration slope's
        # bounds, the occupation-share gaps within pay bands and status
        # groups, and the blend's allowance over its better learner.
        "minimum_log_loss_gain",
        "calibration_slope_bounds",
        "maximum_pay_band_share_gap",
        "maximum_status_group_share_gap",
        "maximum_blend_log_loss_excess",
        # The sub_major_draw check (microcosm#1490) shares those and adds
        # the sub-major share gap within regions and the FRS rows' gap
        # from the APS donors within a major group.
        "maximum_region_share_gap",
        "maximum_frame_share_gap",
        # #1113 road_fuel_incidence check: the ceiling on the draw's
        # zero share among flagged fuel-car households.
        "maximum_flagged_zero_share",
        # #1717 decile_fit check (report-only): the deciles held to the
        # donor's shape of spending by income, the donor they are held
        # to (as surveyed, or reweighted to the frame's household mix),
        # and how far each may move.
        "deciles",
        "shape_reference",
        "maximum_shape_deviation",
        # #1113 consumption_basis check: the one base year of every
        # LCFS spend column.
        "period_type",
        "period_value",
        # #1106 property_components check: no receipts below profit,
        # no landlord banded below their profit, the walk's rounding
        # within its recorded boundary allowance.
        "maximum_rows_receipts_below_profit",
        "maximum_rows_with_profit_above_band",
        "maximum_band_error_in_boundary_weights",
        # #1308's three stages, gated with the next policyengine-uk
        # bump (María's ruling of 2026-10-17): the purchase kinds and
        # their fit, the home-value ranking, the Move to UC draw.
        "kinds",
        "maximum_transactions_relative_deviation",
        "maximum_value_shortfall_share",
        "regions",
        "maximum_sources_at_cap",
        "knots_basis_year",
        "rank_basis",
        "p_basis",
        "rate_sources",
        # The apprentice draw (microcosm#1373).
        "rate_key",
        "maximum_relative_realization_deviation",
        "maximum_implied_relief",
        # uk-data#629 spi_hourly_pay check: the drawn employees' share
        # below the minimum wage may exceed the FRS rows' by this much.
        "maximum_share_above_frs",
        # The spine geography checks (microcosm#931): the area home
        # values' knots level and, since microcosm#1521, the level of
        # the cells they read first, beside the ranking check's keys
        # above; the mapping-integrity check's accepted outcomes, validation
        # scope and support systems, and the receipt key that holds a
        # stage's area record where it is not the receipt's top (the
        # high-value copies' copy_areas); and each copy layer's
        # columns the copy area check holds to the copy's parent.
        "knots_level",
        "cells_level",
        "accepted_outcomes",
        "validation_scope",
        "support_systems",
        "evidence_record",
        "columns_by_copy_layer",
        # The copy area check's two holds on the copies placed again
        # (microcosm#1815): the council tax columns of a layer's copies
        # that are their parents' carried to their own authority, and
        # the knots every England and Wales owner's home is read off.
        "rescaled_by_copy_layer",
        "home_values",
        # The council_tax_reduction_within_bill check (microcosm#931):
        # the bill, the household and person reduction columns it
        # holds within the bill, and the regions whose households it
        # leaves out; its tolerance is absolute_tolerance above.
        "bill_column",
        "household_reduction_columns",
        "person_reduction_columns",
        "excluded_regions",
    }
)

#: The names the coverage evaluators mint, and the check's name before the
#: preflight's mode became a check of its own.
_RELEASE_INPUT_COVERAGE_NAMES = frozenset(
    {"release_input_coverage", "uk_release_input_coverage"}
)


@dataclass(frozen=True)
class UKStageReceiptBinding:
    """One stage receipt check (:class:`~microcosm.build.gate_battery.GateBinding`).

    Evaluates ``check`` of
    :func:`~microcosm.build.uk_runtime.stage_health.uk_stage_health_gate`
    over the receipt of the entry's ``stage`` parameter, and re-mints the
    gate's ``stage_health`` result under ``name``. The frame and the
    evidence artifacts it needs follow ``check``: four checks read the
    phase's frame, and the area mapping check also reads the spine's
    geography block. Its evidence digest is the receipt's, as before the
    checks were named.

    Attributes:
        name: The declared check name, ``uk_stage_<check>``.
        check: The receipt check it evaluates.
        parameter_keys: The parameters it routes.
    """

    name: str
    check: str
    parameter_keys: frozenset[str] = _STAGE_RECEIPT_PARAMETER_KEYS

    def required_artifacts(self, parameters: Mapping[str, Any]) -> frozenset[str]:
        return _stage_health_required_artifacts(self.check)

    def requires_frame(self, parameters: Mapping[str, Any]) -> bool:
        return _stage_health_requires_frame(self.check)

    def evaluate(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> GateResult:
        result = _evaluate_stage_health(context, parameters, self.check)
        if result.name == "stage_health":
            result = replace(result, name=self.name)
        return result

    def evidence_payload(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> object | None:
        return _stage_health_evidence(context, parameters)


def _evaluate_nonnegative_columns(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    if parameters:
        raise ValueError(
            "uk_nonnegative_columns takes no parameters; the checked columns "
            "come from source_stages.json nonnegative_outputs."
        )
    # The required set is every nonnegative output declared by a stage the
    # build actually scheduled — absence of a scheduled stage's declared
    # column is a failure (the shared gate's missing-column path), while
    # unscheduled stages' columns are not demanded. Never pre-filter to
    # present columns: that would let a frame missing every declared output
    # pass with columns_required=0.
    stage_names = tuple(context.artifacts["build_stage_names"])
    required = tuple(
        dict.fromkeys(
            column
            for stage in stage_names
            for column in UK_NONNEGATIVE_OUTPUTS_BY_STAGE.get(str(stage), ())
        )
    )
    column_values: dict[str, Any] = {}
    for entity in context.frame.entities:
        table = context.frame.table(entity)
        for column in table.columns:
            column_values.setdefault(str(column), table[column])
    # A declared column the release boundary drops is checked where it
    # lives: on the spine frame the certifier supplies. Without that frame
    # the column stays required and its absence fails, as before.
    for column, values in _export_dropped_columns_from_spine(
        context, [column for column in required if column not in column_values]
    ).items():
        column_values[column] = values
    return nonnegative_columns_gate(
        column_values,
        required,
    )


def _export_dropped_columns_from_spine(
    context: EvidenceContext, columns: Iterable[str]
) -> dict[str, Any]:
    """Columns the release export drops, read from the certifier's spine frame.

    The columns ``national_frame.uk_release_export_dropped_columns`` lists
    for the context's release line leave at the release boundary
    (microcosm#1063 c9 and the salary-sacrifice pre-conversion pay carrier
    on every line, and on the national line the geographic clone indices of
    its one-clone spine, microcosm#931), so a gate that checks every declared
    stage output cannot find them on the release candidate. The certifier
    passes the spine frame as the ``spine_frame`` artifact; this returns each
    requested column that the context's line drops at export and that is
    present on that frame, keyed by column name. Any other requested column,
    or any column when no spine frame is supplied, is left to the caller's
    missing-column path.
    """

    spine_frame = context.artifacts.get("spine_frame")
    if spine_frame is None:
        return {}
    dropped = {
        column: entity
        for entity, names in uk_release_export_dropped_columns(
            _release_line(context)
        ).items()
        for column in names
    }
    found: dict[str, Any] = {}
    for column in columns:
        entity = dropped.get(str(column))
        if entity is None:
            continue
        table = spine_frame.table(entity)
        if column in table.columns:
            found[str(column)] = table[column]
    return found


def _evaluate_column_implication(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    """Bind a person signal to a benunit flag and its same-source carrier.

    The capital checks (sentinel floor, sentinel parity, same-source
    equality, nonfinite) are deliberately re-derived at the terminal frame
    even though ``cohere_uc_capital`` establishes them at stage time: they
    guard the pipeline BETWEEN that stage and the terminal boundary — CGT
    cloning and donor stacking, salary sacrifice, student loans, age tail,
    and assembly — any of which could rebuild an entity table and corrupt
    one column without the other. Against the producer itself they cannot
    fail; that is not their job (adversarial-review finding 3).
    """

    frame = context.frame
    assert frame is not None  # GateBinding enforces frame evidence first.
    source_entity = str(parameters["numeric_entity"])
    target_entity = str(parameters["boolean_entity"])
    source = frame.table(source_entity)
    target = frame.table(target_entity)
    numeric_column = str(parameters["numeric_column"])
    source_group_column = str(parameters["numeric_group_column"])
    target_id_column = str(parameters["boolean_id_column"])
    boolean_column = str(parameters["boolean_column"])
    threshold = float(parameters.get("threshold", 0.0))

    required_source = {numeric_column, source_group_column}
    missing_source = sorted(required_source - set(source.columns))
    required_target = {target_id_column, boolean_column}
    missing_target = sorted(required_target - set(target.columns))
    if missing_source or missing_target:
        raise ValueError(
            "column_implication evidence is missing columns: "
            f"{source_entity}={missing_source}, {target_entity}={missing_target}."
        )
    if target[target_id_column].duplicated().any():
        raise ValueError(f"{target_entity}.{target_id_column} must be unique.")

    if threshold < 0:
        raise ValueError(
            f"column_implication amount threshold must be nonnegative, got {threshold!r}."
        )
    numeric = pd.to_numeric(source[numeric_column], errors="coerce")
    positive_ids = set(source.loc[numeric > threshold, source_group_column].tolist())
    aggregated = target[target_id_column].isin(positive_ids).to_numpy(dtype=np.int8)
    # The configured threshold applies to the person-level amounts above; the
    # aggregated evidence is a 0/1 indicator, so the primitive's threshold is
    # pinned at 0.0 regardless — reusing the amount threshold there would make
    # any configuration >= 1 vacuously green (adversarial-review finding 2).
    result = column_implication_gate(
        aggregated,
        target[boolean_column],
        numeric_column=f"{source_entity}.{numeric_column} aggregated to {target_entity}",
        boolean_column=f"{target_entity}.{boolean_column}",
        threshold=0.0,
    )

    capital_column = str(parameters["capital_column"])
    carrier_column = str(parameters["carrier_column"])
    sentinel = float(parameters.get("sentinel", -1.0))
    property_shares = _declared_property_shares(parameters)
    capital_columns = tuple(dict.fromkeys((capital_column, *property_shares)))
    missing_capital = sorted({*capital_columns, carrier_column} - set(target.columns))
    if missing_capital:
        raise ValueError(
            f"column_implication {target_entity} capital evidence is missing "
            f"columns {missing_capital}."
        )
    carrier = pd.to_numeric(target[carrier_column], errors="coerce").to_numpy(
        dtype=float
    )
    shares = _capital_property_shares(frame, target, property_shares)
    # A declared tolerance admits GBP sum_tolerance plus one float32 step of
    # the expected value, so the carrier-plus-share sum survives a float32
    # round-trip of the export; without one the capital must equal it exactly.
    sum_tolerance = parameters.get("sum_tolerance")
    carrier_out_of_domain = np.isfinite(carrier) & ~(
        (carrier == sentinel) | (carrier >= 0.0)
    )

    failures = list(result.failures)
    if carrier_out_of_domain.any():
        failures.append(
            f"{target_entity}.{carrier_column}: "
            f"{int(carrier_out_of_domain.sum())} value(s) outside the declared "
            f"domain (exactly the {sentinel:g} sentinel or >= 0)."
        )
    counts: dict[str, dict[str, int]] = {}
    for column in capital_columns:
        capital = pd.to_numeric(target[column], errors="coerce").to_numpy(dtype=float)
        expected = np.where(carrier >= 0.0, carrier + shares.get(column, 0.0), carrier)
        if sum_tolerance is None:
            tolerance = np.zeros_like(expected)
        else:
            tolerance = float(sum_tolerance) + np.spacing(
                np.abs(np.nan_to_num(expected)).astype(np.float32)
            ).astype(float)
        nonfinite = ~np.isfinite(capital) | ~np.isfinite(carrier)
        # The -1 contract reserves exactly one negative: a value is either the
        # sentinel or nonnegative. A bare floor (`< sentinel`) would admit the
        # open interval between them — the one region the contract does not
        # define (adversarial-review verification residual 1). Sentinel
        # equality is exact (#833): every producer writes the -1.0 literal or
        # a nonnegative amount, and a tolerance band would silently reclassify
        # a corrupted near-sentinel value as a declared absence.
        out_of_domain = np.isfinite(capital) & ~(
            (capital == sentinel) | (capital >= 0.0)
        )
        sentinel_mismatch = (capital == sentinel) != (carrier == sentinel)
        # Where the carrier is available, the capital is it plus the unit's
        # declared property share (microcosm#1095).
        sum_mismatch = (
            np.isfinite(capital)
            & np.isfinite(carrier)
            & (carrier >= 0.0)
            & ~(np.abs(capital - expected) <= tolerance)
        )
        if nonfinite.any():
            failures.append(
                f"{target_entity}.{column}/{carrier_column}: "
                f"{int(nonfinite.sum())} row(s) have non-finite carrier evidence."
            )
        if out_of_domain.any():
            failures.append(
                f"{target_entity}.{column}: {int(out_of_domain.sum())} "
                f"value(s) outside the declared domain (exactly the {sentinel:g} "
                "sentinel or >= 0)."
            )
        if sentinel_mismatch.any():
            failures.append(
                f"{target_entity}.{column}: sentinel {sentinel:g} is allowed "
                f"only where {carrier_column} has the same sentinel; "
                f"{int(sentinel_mismatch.sum())} mismatch(es)."
            )
        if sum_mismatch.any():
            share_text = (
                " plus the unit's declared property share"
                if column in property_shares
                else ""
            )
            failures.append(
                f"{target_entity}.{column} must equal {carrier_column}{share_text} "
                f"where {carrier_column} >= 0; {int(sum_mismatch.sum())} mismatch(es)."
            )
        counts[column] = {
            "capital_domain_violation_count": int(out_of_domain.sum()),
            "sentinel_mismatch_count": int(sentinel_mismatch.sum()),
            "same_source_mismatch_count": int(sum_mismatch.sum()),
            "nonfinite_capital_count": int(nonfinite.sum()),
        }
    # From policyengine-uk 2.136.1 a unit on the sentinel takes its own share
    # of its household's property for each scheme, which a recording unit
    # beside it already holds, so the property would count twice there
    # (Vahid's review of microcosm#1333). No unit may sit on the sentinel
    # beside a unit that records a property share for either scheme.
    person = frame.table("person")
    unit_household = (
        person.drop_duplicates("person_benunit_id")
        .set_index("person_benunit_id")["person_household_id"]
        .reindex(target[target_id_column])
        .to_numpy()
    )
    on_sentinel = carrier == sentinel
    sentinel_beside: dict[str, int] = {}
    for column in property_shares:
        share = np.asarray(shares.get(column, 0.0), dtype=float)
        recording = (carrier >= 0.0) & (share > 0.0)
        beside = on_sentinel & np.isin(unit_household, unit_household[recording])
        sentinel_beside[column] = int(beside.sum())
        if beside.any():
            failures.append(
                f"{target_entity}: {int(beside.sum())} unit(s) on the "
                f"{sentinel:g} sentinel beside a unit that records {column}'s "
                "property share; the engine would count that property twice."
            )
    return GateResult(
        name="column_implication",
        passed=not failures,
        failures=tuple(failures),
        details={
            **dict(result.details),
            "amount_threshold": threshold,
            "capital_column": f"{target_entity}.{capital_column}",
            "carrier_column": f"{target_entity}.{carrier_column}",
            "sentinel": sentinel,
            **counts[capital_column],
            "carrier_domain_violation_count": int(carrier_out_of_domain.sum()),
            "sum_tolerance": sum_tolerance,
            "property_shares": {
                column: dict(rule) for column, rule in property_shares.items()
            },
            "capital_columns": {
                f"{target_entity}.{column}": counts[column]
                for column in capital_columns
            },
            "sentinel_units_beside_recorded_property": sentinel_beside,
        },
    )


def _declared_property_shares(
    parameters: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """The declared property-share rules, refused unless they are the code's."""

    from microcosm.build.uk_runtime.uc_capital_coherence import (
        PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES,
        PROPERTY_CAPITAL_OWNERS,
        PROPERTY_CAPITAL_SECURED_DEBT,
        PROPERTY_CAPITAL_VALUATION,
        UC_PROPERTY_CAPITAL_REPORTER_RULE,
        UC_PROPERTY_CAPITAL_SOURCES,
    )

    def secured_debt(sources: tuple[str, ...]) -> dict[str, str]:
        return {
            source: PROPERTY_CAPITAL_SECURED_DEBT[source]
            for source in sources
            if source in PROPERTY_CAPITAL_SECURED_DEBT
        }

    rules = {
        "uc_reported_capital": {
            "sources": list(UC_PROPERTY_CAPITAL_SOURCES),
            "owners": PROPERTY_CAPITAL_OWNERS,
            "valuation": PROPERTY_CAPITAL_VALUATION,
            "secured_debt": secured_debt(UC_PROPERTY_CAPITAL_SOURCES),
            # A unit that reports Universal Credit keeps its receipt.
            "units_reporting_universal_credit": UC_PROPERTY_CAPITAL_REPORTER_RULE,
        },
        "pension_credit_reported_capital": {
            "sources": list(PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES),
            "owners": PROPERTY_CAPITAL_OWNERS,
            "valuation": PROPERTY_CAPITAL_VALUATION,
            "secured_debt": secured_debt(PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES),
        },
    }
    declared = {
        str(column): {**dict(rule), "sources": list(rule.get("sources") or ())}
        for column, rule in dict(parameters.get("property_shares") or {}).items()
    }
    drifted = sorted(
        column for column, rule in declared.items() if rules.get(column) != rule
    )
    if drifted:
        raise ValueError(
            f"column_implication property shares for {drifted} are not the "
            f"recorded-capital rules uc_capital_coherence applies: {rules}."
        )
    return declared


def _capital_property_shares(
    frame: Frame,
    target: pd.DataFrame,
    property_shares: Mapping[str, Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    """Each declared capital column's property share, in target row order."""

    from microcosm.build.uk_runtime.uc_capital_coherence import (
        pension_credit_property_capital_share,
        uc_recorded_property_share,
    )

    shares: dict[str, np.ndarray] = {}
    if not property_shares:
        return shares
    person = frame.table("person")
    household = frame.table("household")
    if "uc_reported_capital" in property_shares:
        shares["uc_reported_capital"] = uc_recorded_property_share(
            person, target, household
        )
    if "pension_credit_reported_capital" in property_shares:
        shares["pension_credit_reported_capital"] = (
            pension_credit_property_capital_share(person, target, household)
        )
    return shares


def _evaluate_take_up_signal(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return uk_take_up_signal_gate(context.frame, **dict(parameters))


def _engine_enum_domain(engine: Any, column: str) -> Any:
    """Resolve an enum column's domain from whichever engine adapter is armed.

    The public ``enum_domain`` accessor is the contract (both UK adapters
    carry it); the private ``_variable`` lookup stays as the fallback for an
    engine that predates it. An adapter with neither names itself in the
    failure instead of surfacing as an AttributeError that reads like a
    gate crash — the first release-cut run failed both enum gates that way.
    """

    accessor = getattr(engine, "enum_domain", None)
    if callable(accessor):
        return accessor(column)
    lookup = getattr(engine, "_variable", None)
    if callable(lookup):
        return getattr(lookup(column), "possible_values", None)
    raise ValueError(
        f"{column} enum domain could not be resolved: the armed rules engine "
        f"({type(engine).__name__}) exposes neither enum_domain nor _variable."
    )


def _nation_partitioned_domains(
    column: str, parameters: Mapping[str, Any]
) -> dict[str, tuple[str, ...]] | None:
    """The declared domains by nation, refused unless they are the code's.

    A nation-partitioned gate names its row partition (the household's
    ``region``, whose nation the region tier fixes) and repeats the domains in
    ``checks.json`` so the declaration is reviewable; the declaration must equal
    the shared constant the stages draw from.
    """

    from microcosm.build.uk_runtime.council_tax_constants import (
        UK_COUNCIL_TAX_BANDS_BY_NATION,
    )

    declared_keys = {"partition_column", "domains_by_nation"} & set(parameters)
    if not declared_keys:
        return None
    if declared_keys != {"partition_column", "domains_by_nation"}:
        raise ValueError(
            "A nation-partitioned enum_domain gate declares both "
            "partition_column and domains_by_nation."
        )
    if parameters["partition_column"] != "region":
        raise ValueError(
            "enum_domain gates partition by nation through the household region."
        )
    code = {"council_tax_band": UK_COUNCIL_TAX_BANDS_BY_NATION}.get(column)
    declared = {
        str(nation): tuple(str(member) for member in members)
        for nation, members in dict(parameters["domains_by_nation"]).items()
    }
    if code is None or declared != dict(code):
        raise ValueError(
            f"{column} domains by nation must equal the shared constant "
            f"{dict(code) if code is not None else None}, got {declared}."
        )
    return declared


def _evaluate_enum_domain(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    columns = tuple(parameters.get("columns", ()))
    if len(columns) != 1 or not isinstance(columns[0], str):
        raise ValueError("UK enum_domain gates must declare exactly one column.")
    column = columns[0]
    domain = context.artifacts.get(f"{column}_enum_domain")
    if domain is None:
        domain = _engine_enum_domain(context.artifacts["rules_engine"], column)
    if domain is None:
        raise ValueError(f"{column} enum domain could not be resolved from evidence.")
    tables = [
        context.frame.table(entity)
        for entity in context.frame.entities
        if column in context.frame.table(entity).columns
    ]
    if len(tables) != 1:
        raise ValueError(
            f"{column} must occur on exactly one frame entity; found {len(tables)}."
        )
    (table,) = tables
    by_nation = _nation_partitioned_domains(column, parameters)
    if by_nation is None:
        return _count_free_enum_domain_result(
            enum_domain_gate({column: table[column]}, {column: domain}),
            partitioned=False,
        )

    from microcosm.build.uk_runtime.council_tax_constants import UK_NATION_BY_REGION

    if "region" not in table.columns:
        raise ValueError(f"{column} is partitioned by region, which its table lacks.")
    nations = table["region"].astype(str).map(UK_NATION_BY_REGION)
    if nations.isna().any():
        # The battery prints a raised refusal as the gate's failure, so it
        # names the column, never the rows' values (C-32, microcosm#931).
        raise ValueError(f"{column} rows carry regions with no nation.")
    return _count_free_enum_domain_result(
        enum_domain_gate(
            {column: table[column]},
            {column: domain},
            partitions={column: nations},
            partition_domains={column: by_nation},
        ),
        partitioned=True,
    )


def _count_free_enum_domain_result(
    result: GateResult, *, partitioned: bool
) -> GateResult:
    """The shared enum gate's verdict, rebuilt without counts or examples (C-32).

    The UK's enum gates run on frames whose rows are SPI copies and geographic
    clones of survey households (microcosm#931), so the shared gate's count of
    values outside the domain and its examples of them could say something of
    a few records. The verdict is the shared gate's: each failure names the
    column and its domain, and the details keep the columns checked, the
    allowed values (and each partition's), and the columns with a value
    outside the domain. ``microcosm.build.gates`` is untouched.
    """

    details = dict(result.details)
    outside = sorted(str(column) for column in dict(details.get("invalid_counts", {})))
    domain = "its nation's domain" if partitioned else "the engine's enum domain"
    rebuilt: dict[str, object] = {
        "columns_checked": details.get("columns_checked", 0),
        "allowed_values": details.get("allowed_values", {}),
    }
    if "partition_allowed_values" in details:
        rebuilt["partition_allowed_values"] = details["partition_allowed_values"]
    rebuilt["columns_outside_domain"] = outside
    failures: tuple[str, ...] = ()
    if not result.passed:
        failures = tuple(
            f"{column}: a value lies outside {domain}." for column in outside
        ) or (f"A value lies outside {domain}.",)
    return GateResult(
        name=result.name,
        passed=result.passed,
        failures=failures,
        details=rebuilt,
    )


def _evaluate_support(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    resource_names = parameters.get("support_bounds_resources")
    if resource_names is None:
        single = parameters.get("support_bounds_resource")
        resource_names = [single] if isinstance(single, str) else None
    if not isinstance(resource_names, (list, tuple)) or not all(
        isinstance(name, str) for name in resource_names
    ):
        raise ValueError(
            "uk_support must declare support_bounds_resources as a list of "
            "support-bound resource filenames."
        )
    allowed = {
        "was_wealth_support_bounds.json",
        "lcfs_consumption_support_bounds.json",
        "etb_vat_support_bounds.json",
        "etb_services_support_bounds.json",
        "uc_deduction_support_bounds.json",
        "nts_bus_travel_support_bounds.json",
        "was_lisa_support_bounds.json",
        # The WAS stage's area home values (microcosm#931) read main residences
        # off the knots, up to their declared cap, past the WAS donor bound for
        # main_residence_value and property_wealth. The price-paid bounds, first
        # built for microcosm#1240, are listed after the WAS resource so they win
        # for both.
        "price_paid_property_support_bounds.json",
    }
    if set(resource_names) - allowed:
        raise ValueError(
            "uk_support declared unknown support-bound resource(s): "
            f"{sorted(set(resource_names) - allowed)}."
        )
    donor_ranges: dict[str, tuple[float, float]] = {}
    aged: dict[str, object] = {}
    for resource_name in resource_names:
        resource = json.loads(country_resource("uk", str(resource_name)).read_text())
        raw_bounds = resource.get("bounds")
        if not isinstance(raw_bounds, Mapping):
            raise ValueError(f"{resource_name} is missing bounds.")
        plan, factors = _support_bound_aging(str(resource_name))
        if plan is not None:
            aged[str(resource_name)] = {
                "plan": plan,
                "factors": {
                    str(column): list(factors[str(column)])
                    for column in raw_bounds
                    if str(column) in factors
                },
            }
        for column, bounds in raw_bounds.items():
            low, high = float(bounds[0]), float(bounds[1])
            low_factor, high_factor = factors.get(str(column), (1.0, 1.0))
            donor_ranges[str(column)] = (
                min(low * low_factor, low * high_factor),
                max(high * low_factor, high * high_factor),
            )
    values: dict[str, np.ndarray] = {}
    for entity in context.frame.entities:
        table = context.frame.table(entity)
        for column in donor_ranges:
            if column in table.columns:
                values.setdefault(column, table[column].to_numpy())
    result = support_gate(values, donor_ranges)
    if not aged:
        return result
    return replace(result, details={**result.details, "aged_bounds": aged})


#: The support-bound resources whose bounds stand at a donor's levels before
#: its aging, by the stage whose declared plan ages that donor. The committed
#: bounds keep the survey's own levels; the gate moves each by its column's
#: factors, so the bounds and the aged draws share one price basis.
_AGED_SUPPORT_BOUND_STAGES = MappingProxyType(
    {
        "was_wealth_support_bounds.json": "was_wealth",
        "was_lisa_support_bounds.json": "was_lisa",
    }
)


def _support_bound_aging(
    resource_name: str,
) -> tuple[str | None, dict[str, tuple[float, float]]]:
    """The plan that ages a support-bound resource's donor and its factors.

    None and no factors where the resource is at the build's levels or its
    stage declares no aging. The plan is the packaged spec's, resolved on the
    installed engine's indices, as the stage resolved it.
    """

    stage_name = _AGED_SUPPORT_BOUND_STAGES.get(resource_name)
    if stage_name is None:
        return None, {}
    spec = load_country_spec("uk")
    if spec.sources is None:
        raise ValueError("uk_support needs the UK source manifest.")
    plan = declared_plan_name(spec.sources.stage_map()[stage_name])
    if plan is None:
        return None, {}
    resolved = resolve_uk_donor_aging_plan(plan)
    return resolved.plan_id, plan_column_factor_ranges(resolved)


def _evaluate_aggregate_admin(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    aggregate_artifact = context.artifacts["aggregate_admin"]
    if not isinstance(aggregate_artifact, Mapping):
        raise ValueError("aggregate_admin artifact must be a mapping.")
    anchors_payload = parameters.get("anchors")
    if not isinstance(anchors_payload, (list, tuple)):
        raise ValueError("aggregate_admin requires an anchors list.")
    anchors = tuple(
        TargetSpec(
            name=str(anchor["name"]),
            entity=str(anchor.get("entity", "household")),
            value=float(anchor["value"]),
            measure=str(anchor.get("measure", anchor["name"])),
            period=str(anchor.get("period", "2023")),
            source=str(anchor["source"]),
            family=str(anchor.get("family", "uk_admin")),
            tolerance=(
                None if anchor.get("tolerance") is None else float(anchor["tolerance"])
            ),
        )
        for anchor in anchors_payload
    )
    return aggregate_admin_gate(
        {str(key): float(value) for key, value in aggregate_artifact.items()},
        anchors,
        default_rtol=float(parameters.get("default_rtol", 0.5)),
    )


_CGT_PROJECTION_PARAMETER_KEYS = frozenset(
    {
        "horizon_year",
        "gains_growth_parameter",
        "exempt_amount_parameter",
        "expected_yoy_growth_by_year",
        "expected_exempt_amount_by_year",
        "maximum_growth_drift",
        "bound_resource",
        "bound_size_band_lower_bound",
    }
)


def _evaluate_cgt_projection_entrants(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    """Fence projected sub-exempt entrants against the vendored HMRC band.

    The seam supplies the projection artifact; the binding refuses one that
    does not match the declared base year (the frame's period), horizon and
    parameter paths, and takes the bound from the vendored conditioning
    facts the amounts stage itself is pinned to, never from a literal.
    """

    unrouted = sorted(set(parameters) - _CGT_PROJECTION_PARAMETER_KEYS)
    if unrouted:
        raise ValueError(f"cgt_projection_entrants cannot route {unrouted}.")
    projection = context.artifacts[UK_CGT_PROJECTION_ARTIFACT_KEY]
    if not isinstance(projection, UKCGTProjection):
        raise TypeError(
            f"{UK_CGT_PROJECTION_ARTIFACT_KEY} artifact must be a UKCGTProjection."
        )
    horizon_year = parameters["horizon_year"]
    if not isinstance(horizon_year, int) or isinstance(horizon_year, bool):
        raise ValueError("cgt_projection_entrants horizon_year must be an integer.")
    lower_bound = parameters["bound_size_band_lower_bound"]
    if not isinstance(lower_bound, int) or isinstance(lower_bound, bool):
        raise ValueError(
            "cgt_projection_entrants bound_size_band_lower_bound must be an integer."
        )
    bound_resource = str(parameters["bound_resource"])
    if bound_resource != HMRC_CGT_CONDITIONING_RESOURCE:
        raise ValueError(
            f"cgt_projection_entrants bound_resource {bound_resource!r} is not the "
            f"vendored conditioning resource {HMRC_CGT_CONDITIONING_RESOURCE!r}."
        )
    surface = _uk_gate_surface(context.frame)
    base_year = int(surface.time_period)
    declared = {
        "base_year": base_year,
        "horizon_year": horizon_year,
        "growth_parameter": str(parameters["gains_growth_parameter"]),
        "exempt_amount_parameter": str(parameters["exempt_amount_parameter"]),
    }
    actual = {
        "base_year": projection.base_year,
        "horizon_year": projection.horizon_year,
        "growth_parameter": projection.growth_parameter,
        "exempt_amount_parameter": projection.exempt_amount_parameter,
    }
    if actual != declared:
        raise ValueError(
            "cgt_projection_entrants artifact disagrees with the declared "
            f"projection: declared {declared}, supplied {actual}."
        )
    # The engine's growth path and exempt amount are pinned in the manifest:
    # an engine bump that moves either fails the gate visibly instead of
    # moving the verdict silently, and re-pinning is a reviewed change.
    expected_growth = parameters["expected_yoy_growth_by_year"]
    if not isinstance(expected_growth, Mapping):
        raise ValueError(
            "cgt_projection_entrants expected_yoy_growth_by_year must map years "
            "to rates."
        )
    drift_tolerance = float(parameters["maximum_growth_drift"])
    expected_exempt = parameters["expected_exempt_amount_by_year"]
    if not isinstance(expected_exempt, Mapping):
        raise ValueError(
            "cgt_projection_entrants expected_exempt_amount_by_year must map years "
            "to amounts."
        )
    drifts: list[str] = []
    for year in projection.projected_years:
        pinned = expected_growth.get(str(year))
        if pinned is None:
            drifts.append(f"no pinned growth rate for {year}")
            continue
        actual_rate = float(projection.yoy_growth_by_year[str(year)])
        if abs(actual_rate - float(pinned)) > drift_tolerance:
            drifts.append(f"growth {year}: engine {actual_rate} vs pinned {pinned}")
    for year, amount in projection.exempt_amount_by_year.items():
        pinned_amount = expected_exempt.get(str(year))
        if pinned_amount is None:
            drifts.append(f"no pinned exempt amount for {year}")
        elif abs(float(amount) - float(pinned_amount)) > 0.5:
            drifts.append(
                f"exempt amount {year}: engine {amount} vs pinned {pinned_amount}"
            )
    if drifts:
        raise ValueError(
            "cgt_projection_entrants projection drifted from the pinned path "
            f"({projection.engine}): " + "; ".join(drifts) + "."
        )
    facts = load_hmrc_cgt_conditioning_facts(bound_resource)
    band = facts.size_band(lower_bound)
    bound_source = (
        f"{bound_resource}: HMRC Table 2.1a tax year {facts.tax_year}, taxpayers "
        f"with gains from {band.lower_bound:,} to {band.upper_bound:,}"
    )
    household = surface.household
    household_weights = _household_weights(household)
    positions = pd.Series(
        np.arange(len(household)), index=household["household_id"].to_numpy()
    ).reindex(surface.person["person_household_id"].to_numpy())
    if positions.isna().any():
        raise ValueError("cgt_projection_entrants found a person without a household.")
    person_weights = household_weights[positions.to_numpy(dtype=np.int64)]
    return uk_cgt_projection_entrants_gate(
        surface.person,
        person_weights,
        projection,
        bound=float(band.taxpayers),
        bound_source=bound_source,
    )


def _cgt_projection_evidence(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> object:
    projection = context.artifacts[UK_CGT_PROJECTION_ARTIFACT_KEY]
    if not isinstance(projection, UKCGTProjection):
        raise TypeError(
            f"{UK_CGT_PROJECTION_ARTIFACT_KEY} artifact must be a UKCGTProjection."
        )
    return {UK_CGT_PROJECTION_ARTIFACT_KEY: projection.payload()}


def _stage_names_evidence(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> object:
    return {
        "stage_names": [str(name) for name in context.artifacts["build_stage_names"]]
    }


def _exclusion_clock(context: EvidenceContext) -> date:
    """The one expiry clock every exclusion-consuming gate shares.

    Exclusion receipts carry approval and expiry dates, and the release
    contract requires every gate in one report to evaluate them on the same
    date. A per-gate default could straddle midnight, so the clock is a
    required artifact and anything but a plain ``date`` is refused.
    """

    clock = context.artifacts["exclusions_evaluated_on"]
    if isinstance(clock, datetime) or not isinstance(clock, date):
        raise ValueError(
            "exclusions_evaluated_on must be a datetime.date, got "
            f"{type(clock).__name__}; expiry must be evaluated on one "
            "shared clock."
        )
    return clock


def _release_line(context: EvidenceContext) -> str | None:
    """The release line the gate context declares (``release_line``), if any."""

    line = context.artifacts.get("release_line")
    if line is not None and line not in UK_RELEASE_LINES:
        raise ValueError(
            f"release_line must be one of {sorted(UK_RELEASE_LINES)}, got {line!r}."
        )
    return line


def _in_line(
    records: Mapping[str, UKReviewedExclusion], context: EvidenceContext
) -> tuple[Mapping[str, UKReviewedExclusion], list[str]]:
    """The records in scope on the context's line, and the names out of line."""

    line = _release_line(context)
    applied = {
        name: record for name, record in records.items() if record.applies_on(line)
    }
    return MappingProxyType(applied), sorted(set(records) - set(applied))


def _with_out_of_line(
    result: GateResult, context: EvidenceContext, out_of_line: list[str]
) -> GateResult:
    """Record the register entries a line-scoped evaluation set aside."""

    if not out_of_line:
        return result
    return replace(
        result,
        details={
            **dict(result.details),
            "release_line": _release_line(context),
            "out_of_line_exclusions": out_of_line,
        },
    )


def _resolve_degenerate_exclusions(
    context: EvidenceContext,
) -> tuple[Mapping[str, UKReviewedExclusion], str]:
    """The exclusion records the degenerate gate runs, and their source.

    The committed register is the reviewed policy of record (#630/#610);
    a supplied ``reviewed_degenerate_exclusions`` artifact is the loud
    review-time override — the evidence hook digests whichever resolved,
    so an overridden run self-describes in the signed report. The label
    follows the *content*, not the artifact's presence: records identical
    to the committed register are the committed policy whichever route
    delivered them, so an override cannot masquerade as a deviation (or a
    caller re-supplying the register as a false one).
    """

    committed = uk_default_degenerate_reviewed_exclusions()
    override = context.artifacts.get("reviewed_degenerate_exclusions")
    if override is None:
        return committed, "committed"
    resolved = coerce_reviewed_exclusions(
        override, label="UK degenerate-surface policy"
    )
    committed_payload = {
        name: record.policy_payload() for name, record in committed.items()
    }
    resolved_payload = {
        name: record.policy_payload() for name, record in resolved.items()
    }
    if resolved_payload == committed_payload:
        return committed, "committed"
    return resolved, "override"


def _exclusion_payload(
    records: Mapping[str, UKReviewedExclusion],
) -> dict[str, dict[str, str]]:
    return {name: record.policy_payload() for name, record in sorted(records.items())}


def _validate_input_mass_exclusion_references(
    register: Mapping[str, Mapping[str, UKReviewedExclusion]],
    *,
    label: str,
) -> None:
    from microcosm.build.uk_runtime.cut_reference import UK_CUT_REFERENCE_RELEASES

    malformed = sorted(
        name
        for name in register
        if name.count("@") != 1
        or name.split("@", 1)[0] not in UK_CUT_REFERENCE_RELEASES
        or not name.split("@", 1)[1]
    )
    if malformed:
        raise ValueError(
            f"{label} names {malformed}; an input-mass exclusion is signed for "
            "one reference build, named <release>@<build> for a UK line "
            "(microcosm#1095)."
        )


def _resolve_input_mass_exclusions(
    context: EvidenceContext, *, reference: str
) -> tuple[Mapping[str, UKReviewedExclusion], str]:
    """The exclusions signed for this reference build, and their source.

    ``reference`` is the build's ``<release>@<build>``; entries signed for
    any other build are dormant (microcosm#1095).
    """

    committed = uk_default_input_mass_reviewed_exclusions()
    _validate_input_mass_exclusion_references(
        committed, label="committed input-mass exclusion register"
    )
    committed_active = dict(committed.get(reference, {}))
    override = context.artifacts.get("reviewed_input_mass_exclusions")
    if override is None:
        return MappingProxyType(committed_active), "committed"
    if not isinstance(override, Mapping):
        raise TypeError("reviewed_input_mass_exclusions must be a mapping.")
    resolved: dict[str, Mapping[str, UKReviewedExclusion]] = {}
    for name, exclusions in override.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError(
                "reviewed_input_mass_exclusions reference names must be "
                f"non-empty trimmed strings; got {name!r}."
            )
        resolved[name] = MappingProxyType(
            coerce_reviewed_exclusions(
                exclusions, label=f"UK input-mass override reference {name!r}"
            )
        )
    _validate_input_mass_exclusion_references(
        resolved, label="input-mass exclusion override"
    )
    active = dict(resolved.get(reference, {}))
    if _exclusion_payload(active) == _exclusion_payload(committed_active):
        return MappingProxyType(committed_active), "committed"
    return MappingProxyType(active), "override"


def _evaluate_degenerate_release_surface(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    kwargs = dict(parameters)
    register = kwargs.pop("reviewed_exclusions_resource", None)
    if register != UK_DEGENERATE_EXCLUSION_REGISTER_RESOURCE:
        raise ValueError(
            f"uk/checks.json names exclusion register {register!r} but the "
            f"runtime loads {UK_DEGENERATE_EXCLUSION_REGISTER_RESOURCE!r}."
        )
    resolved, _source = _resolve_degenerate_exclusions(context)
    resolved, out_of_line = _in_line(resolved, context)
    result = uk_degenerate_release_surface_gate(
        _uk_gate_surface(context.frame),
        reviewed_exclusions=resolved,
        now=_exclusion_clock(context),
        # The release boundary drops these before writing; the certifier never
        # sees them on the exported H5, so a gate fed the pre-export frame
        # must not report them (found by the first graph dense build). What
        # it drops is the context's line's: on the national line, the
        # geographic clone indices too, constant on its one-clone spine
        # (microcosm#931).
        dropped_at_export=uk_release_export_dropped_columns(_release_line(context)),
        **kwargs,
    )
    return _with_out_of_line(result, context, out_of_line)


def _degenerate_exclusions_evidence(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> object:
    resolved, source = _resolve_degenerate_exclusions(context)
    # ``exclusions_policy`` answers "which register content governed this
    # run" — deliberately distinct from the build record's
    # ``degenerate_exclusions_override_supplied``, which answers "did the
    # operator invoke the override path". The two can honestly disagree
    # (a review file byte-identical to the committed register), so they
    # carry different names.
    return {
        "exclusions_policy": source,
        "reviewed_exclusions": {
            name: record.policy_payload() for name, record in sorted(resolved.items())
        },
    }


def _evaluate_zero_weight_strata(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    kwargs = dict(parameters)
    declared = kwargs.pop("declarations", None)
    if declared is None:
        raise ValueError(
            "zero_weight_strata requires declared strata; an undeclared "
            "zero-weight surface is not a reviewed one."
        )
    declaration_keys = {"name", "selector", "maximum_zero_weight_rows", "reason"}
    for entry in declared:
        unknown = sorted(set(entry) - declaration_keys)
        if unknown:
            raise ValueError(
                f"zero_weight_strata declaration has unknown keys {unknown}; "
                f"allowed: {sorted(declaration_keys)}. A silently ignored key "
                "would sit in the policy hash while binding nothing."
            )
    declarations = tuple(
        UKZeroWeightStratumDeclaration(
            name=entry["name"],
            selector=entry["selector"],
            maximum_zero_weight_rows=entry["maximum_zero_weight_rows"],
            reason=entry["reason"],
        )
        for entry in declared
    )
    return uk_zero_weight_strata_gate(
        _uk_gate_surface(context.frame).household,
        declarations=declarations,
        **kwargs,
    )


def _evaluate_weight_ess(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    household = _uk_gate_surface(context.frame).household
    family_weights, family_fold = uk_support_family_weights(household)
    return uk_weight_ess_gate(
        _household_weights(household),
        family_weights=family_weights,
        family_fold=family_fold,
        **dict(parameters),
    )


def _evaluate_weight_ratio(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    household = _uk_gate_surface(context.frame).household
    family_weights, family_fold = uk_support_family_weights(household)
    return uk_weight_ratio_gate(
        _household_weights(household),
        family_weights=family_weights,
        family_fold=family_fold,
        **dict(parameters),
    )


def _evaluate_geography_ladder(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    household = _uk_gate_surface(context.frame).household
    weights = _household_weights(household)
    return uk_geography_ladder_gate(household, weights, **dict(parameters))


def _local_area_roster(
    resource: str, levels: tuple[str, ...]
) -> dict[str, tuple[str, ...]]:
    payload = json.loads(country_resource("uk", resource).read_text())
    declared = payload.get("levels")
    if not isinstance(declared, Mapping):
        raise ValueError(f"{resource} must expose a levels object.")
    roster: dict[str, tuple[str, ...]] = {}
    for level in levels:
        row = declared.get(level)
        if not isinstance(row, Mapping):
            raise ValueError(f"{resource} must expose level {level!r}.")
        area_ids = row.get("area_ids")
        if not isinstance(area_ids, (list, tuple)):
            raise ValueError(f"{resource} level {level!r} must expose area_ids.")
        roster[level] = tuple(str(area_id) for area_id in area_ids)
    return roster


#: The evidence of stage ``national_feed.pin``: the lines
#: ``chronicle_feed.uk_chronicle_feed_pin_mismatches`` gave for the Ledger
#: artifact the national targets node loaded, none on the committed feed.
UK_CHRONICLE_FEED_PIN_MISMATCHES = "uk_chronicle_feed_pin_mismatches"


def _evaluate_ledger_feed_pin(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    """Fail with each digest of the loaded feed that is not the committed
    pin's; pass when there are none."""

    mismatches = tuple(
        str(line) for line in context.artifacts[UK_CHRONICLE_FEED_PIN_MISMATCHES]
    )
    return GateResult(
        name="uk_ledger_feed_pin",
        passed=not mismatches,
        failures=mismatches,
        details={"mismatch_count": len(mismatches)},
    )


def _evaluate_high_value_home_benchmarks(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return high_value_home_benchmarks_gate(
        context.artifacts["uk_high_value_home_evidence"], **dict(parameters)
    )


def _evaluate_high_value_home_support(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return high_value_home_support_gate(
        context.artifacts["uk_high_value_home_evidence"], **dict(parameters)
    )


def _evaluate_area_support(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    kwargs = dict(parameters)
    resource = str(kwargs.pop("crosswalk_resource"))
    exclusions_resource = str(kwargs.pop("exclusions_resource"))
    register = load_uk_local_area_support_exclusion_register(
        None,
        resource=exclusions_resource,
    )
    # The exclusions are gate-only (microcosm#1301): an entry, keyed
    # ``local_authority/<code>`` or ``constituency/<code>``, excuses its
    # area's floor miss here and defers none of its cells. The Isles of
    # Scilly and City of London cell deferrals are the local reference
    # generator's own constants, lockstep-tested against this block. An
    # entry scoped to another release line stands aside; the
    # ``bound_despite_support_floor`` approvals stay window-checked whatever
    # the line.
    records, out_of_line = _in_line(register["exclusions"], context)
    clock = _exclusion_clock(context)
    invalid = {}
    for block, entries in (
        ("exclusions", records),
        ("bound_despite_support_floor", register["bound_despite_support_floor"]),
    ):
        for key, record in entries.items():
            if record.expired(clock) or record.premature(clock):
                invalid[f"{block}/{key}"] = record
    if invalid:
        return _with_out_of_line(
            GateResult(
                name="area_support",
                passed=False,
                failures=tuple(
                    f"{key}: reviewed exclusion is outside its approval window "
                    f"{record.approved_on}..{record.expires_on} at "
                    f"{clock.isoformat()}."
                    for key, record in sorted(invalid.items())
                ),
                details={"invalid_reviewed_exclusions": sorted(invalid)},
            ),
            context,
            out_of_line,
        )
    levels = tuple(str(level) for level in kwargs["geography_levels"])
    result = area_support_gate(
        context.artifacts["uk_area_support_summary"],
        area_roster=_local_area_roster(resource, levels),
        reviewed_exclusions=_exclusion_payload(records),
        **kwargs,
    )
    return _with_out_of_line(result, context, out_of_line)


def uk_area_support_floors() -> dict[str, float | int]:
    """The local support floors the ``uk_local_area_support`` gate declares."""

    from microcosm.build import load_country_spec

    (entry,) = (
        entry
        for entry in load_country_spec("uk").gates.gates
        if entry.id == "uk_local_area_support"
    )
    floors = entry.parameters
    return {
        "minimum_rows": int(floors["minimum_rows"]),
        "minimum_effective_sample_size": float(floors["minimum_effective_sample_size"]),
        "minimum_distinct_sources": int(floors["minimum_distinct_sources"]),
    }


def uk_area_support_below_floor(area_support: pd.DataFrame) -> pd.Series:
    """``support_below_floor`` for each area, under the declared local floors.

    The flag a consumer reads and the gate that blocks a release apply one rule
    (microcosm#1278). A reviewed exclusion does not clear the flag.
    """

    return area_support_below_floor(area_support, **uk_area_support_floors())


def _local_target_error_items(evidence: object) -> tuple[tuple[str, float], ...]:
    if hasattr(evidence, "to_dict"):
        rows = evidence.to_dict(orient="records")
    elif isinstance(evidence, (list, tuple)):
        rows = evidence
    else:
        raise TypeError(
            "local_target_diagnostics must be a DataFrame or a sequence of rows."
        )
    items: list[tuple[str, float]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"local target diagnostic row {index} must be a mapping.")
        family = str(row.get("family", "")).strip()
        area_code = str(row.get("area_code", "")).strip()
        metric = str(row.get("metric", "")).strip()
        if not family or not area_code or not metric:
            raise ValueError(
                f"local target diagnostic row {index} must name family, "
                "area_code, and metric."
            )
        error = float(row["relative_error"])
        if not np.isfinite(error):
            raise ValueError(
                f"local target diagnostic {family}/{area_code}/{metric} has "
                "a non-finite relative_error."
            )
        items.append((f"{family}/{area_code}/{metric}", error))
    if not items:
        raise ValueError("local_target_diagnostics must not be empty.")
    return tuple(items)


def _evaluate_per_family_fit(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    items = _local_target_error_items(context.artifacts["local_target_diagnostics"])
    return per_family_fit_gate(
        (name for name, _ in items),
        (error for _, error in items),
        **dict(parameters),
    )


def _evaluate_weights_audit(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    # The shared binding would pass a present-but-empty record tuple to the
    # gate, which audits it vacuously; the legacy battery's guard is that a
    # fit stage which emitted nothing is a failed audit, not a passing one.
    records = tuple(context.artifacts["fit_weight_records"])
    if not records:
        return _missing_fit_weight_evidence_gate()
    return weights_audit_gate(records, **dict(parameters))


def _evaluate_export_surface(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    # The reference side is the export surface of the cut's reference build,
    # the current build of the line (microcosm#1095).
    parity = context.artifacts["parity_evidence"]
    reference = context.artifacts["reference_surface"]
    return uk_export_surface_gate(
        parity.candidate_columns,
        reference.export_columns,
        reference_name=reference.label,
        **dict(parameters),
    )


def _evaluate_target_surface(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    if parameters.get("expected") == "local_default_surface":
        return _evaluate_local_default_target_surface(context, parameters)
    # National path: declared parameters forward to the gate unchanged, so an
    # entry that later declares reviewed exclusions keeps working and an
    # unknown parameter still fails closed inside the gate call (PR #795
    # review finding 4 restored the forward the local branch had dropped).
    parity = context.artifacts["parity_evidence"]
    return uk_target_surface_gate(
        parity.candidate_targets,
        parity.reference_targets,
        **dict(parameters),
    )


def _evaluate_local_default_target_surface(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    registry_artifact = _ledger_compile_parity_registry_artifact(parameters)
    if registry_artifact != "uk_ledger_compiled_local_registries":
        raise ValueError(
            "local_default_surface target_surface requires "
            "registry_artifact='uk_ledger_compiled_local_registries'."
        )
    target_period = parameters["target_period"]
    registry = _ledger_compile_parity_registry(
        context,
        target_period,
        registry_artifact=registry_artifact,
    )
    crosswalk_resource = str(parameters["crosswalk_resource"])
    membership_resource = str(parameters["membership_resource"])
    reviewed = dict(_local_default_reviewed_exclusions(membership_resource))
    return target_surface_gate(
        _local_default_candidate_surface(registry),
        _local_default_expected_surface(crosswalk_resource),
        candidate_name="UK local compiled Ledger surface",
        reference_name="UK local default metric surface",
        reviewed_exclusions=reviewed,
    )


def _target_surface_required_artifacts(
    parameters: Mapping[str, Any],
) -> frozenset[str]:
    if parameters.get("expected") == "local_default_surface":
        return frozenset({_ledger_compile_parity_registry_artifact(parameters)})
    return frozenset({"parity_evidence"})


def _target_surface_evidence(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> object | None:
    if parameters.get("expected") != "local_default_surface":
        return None
    registry_artifact = _ledger_compile_parity_registry_artifact(parameters)
    target_period = parameters["target_period"]
    registry = _ledger_compile_parity_registry(
        context,
        target_period,
        registry_artifact=registry_artifact,
    )
    crosswalk_resource = str(parameters["crosswalk_resource"])
    membership_resource = str(parameters["membership_resource"])
    crosswalk_text = country_resource("uk", crosswalk_resource).read_text()
    membership_text = country_resource("uk", membership_resource).read_text()
    candidate_targets = sorted(_local_default_candidate_surface(registry))
    reference_targets = sorted(_local_default_expected_surface(crosswalk_resource))
    reviewed_exclusions = _local_default_reviewed_exclusions(membership_resource)
    return {
        "expected": "local_default_surface",
        "registry_artifact": registry_artifact,
        "registry_count": len(registry) if hasattr(registry, "__len__") else None,
        "target_period": target_period,
        "crosswalk_resource": crosswalk_resource,
        "crosswalk_sha256": hashlib.sha256(crosswalk_text.encode("utf-8")).hexdigest(),
        "membership_resource": membership_resource,
        "membership_sha256": hashlib.sha256(
            membership_text.encode("utf-8")
        ).hexdigest(),
        "candidate_targets": candidate_targets,
        "reference_targets": reference_targets,
        "reviewed_exclusions": {
            name: reviewed_exclusions[name] for name in sorted(reviewed_exclusions)
        },
    }


def _local_default_candidate_surface(registry: object) -> frozenset[str]:
    targets: set[str] = set()
    for spec in registry:
        name = str(spec.name)
        if "@" not in name:
            raise ValueError(
                f"UK local compiled target {name!r} is missing the @ area suffix."
            )
        area_id = name.split("@", 1)[1]
        measure = str(spec.measure)
        if not measure:
            raise ValueError(f"UK local compiled target {name!r} has no measure.")
        targets.add(f"{measure}@{area_id}")
    return frozenset(targets)


def _local_default_expected_surface(crosswalk_resource: str) -> frozenset[str]:
    crosswalk = json.loads(country_resource("uk", crosswalk_resource).read_text())
    levels = crosswalk.get("levels")
    if not isinstance(levels, Mapping):
        raise ValueError(f"{crosswalk_resource} must expose levels.")
    expected: set[str] = set()
    for area_type, geography_level in (
        ("constituency", "constituency"),
        ("la", "local_authority"),
        # Scotland's PIPR BRMAs (microcosm#1262).
        ("brma", "statistical_scope"),
    ):
        level = levels.get(geography_level)
        if not isinstance(level, Mapping):
            raise ValueError(f"{crosswalk_resource} must expose {geography_level!r}.")
        area_ids = level.get("area_ids")
        if not isinstance(area_ids, (list, tuple)):
            raise ValueError(
                f"{crosswalk_resource} level {geography_level!r} must expose area_ids."
            )
        for metric_name in metric_names(area_type):
            scoped = _metric_area_scope(metric_name, geography_level)
            expected.update(
                f"{metric_name}@{area_id}"
                for area_id in area_ids
                if scoped is None or str(area_id).startswith(scoped)
            )
    return frozenset(expected)


def _metric_area_scope(
    metric_name: str, geography_level: str
) -> tuple[str, ...] | None:
    """GSS prefixes the metric's contract targets cover at this level, or None.

    A metric that nation-scoped targets share (the council-tax stock by_area
    rows, microcosm#929) has cells only where one of its targets declares an
    ``area_scope``; the default surface expects nothing elsewhere. A metric
    with an unscoped target expects every roster area.
    """

    from microcosm.build.uk_runtime.ledger_targets import _uk_local_metric_targets

    sharers = _uk_local_metric_targets().get(metric_name)
    if not sharers:
        return None
    prefixes: list[str] = []
    for _, target_prefixes in sharers:
        if not target_prefixes:
            return None
        prefixes.extend(target_prefixes)
    del geography_level
    return tuple(dict.fromkeys(prefixes))


def _local_default_reviewed_exclusions(
    membership_resource: str,
) -> dict[str, str]:
    membership = json.loads(country_resource("uk", membership_resource).read_text())
    metric_by_target_id = _local_metric_by_target_id()
    reviewed: dict[str, str] = {}
    for deferral in membership.get("signed_deferrals", ()):
        if not isinstance(deferral, Mapping):
            continue
        target_id = str(deferral.get("target_id", ""))
        metric_name = metric_by_target_id.get(target_id)
        if metric_name is None:
            continue
        rationale = str(deferral.get("rationale", ""))
        for area_id in deferral.get("area_ids", ()):
            reviewed[f"{metric_name}@{area_id}"] = rationale
    return reviewed


def _local_metric_by_target_id() -> dict[str, str]:
    contract = load_uk_local_geography_contract()
    mapping: dict[str, str] = {}
    for target in contract.get("targets", ()):
        if not isinstance(target, Mapping):
            continue
        target_id = target.get("target_id")
        bindings = target.get("bindings")
        if not isinstance(target_id, str) or not isinstance(bindings, Mapping):
            continue
        policyengine = bindings.get("policyengine")
        if not isinstance(policyengine, Mapping):
            continue
        metric_name = policyengine.get("metric_name")
        if isinstance(metric_name, str):
            mapping[target_id] = metric_name
    return mapping


def _resolve_target_fit_exclusions(
    context: EvidenceContext,
) -> tuple[Mapping[str, UKReviewedExclusion], str]:
    """Target-fit deferral exclusions and their content source."""

    committed = uk_default_target_fit_reviewed_exclusions()
    override = context.artifacts.get("reviewed_target_fit_exclusions")
    if override is None:
        return committed, "committed"
    resolved = coerce_reviewed_exclusions(override, label="UK target-fit policy")
    if _exclusion_payload(resolved) == _exclusion_payload(committed):
        return committed, "committed"
    return MappingProxyType(resolved), "override"


def _evaluate_target_fit(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    kwargs = dict(parameters)
    register = kwargs.pop("reviewed_exclusions_resource", None)
    if kwargs.pop("surface", None) == "local_candidate":
        # The local cells have their own register, keyed by this gate's
        # family/area_code/metric names (microcosm#1301). An entry lifts the
        # fence for its cell only; the cell stays bound in the solve.
        if register != UK_LOCAL_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE:
            raise ValueError(
                f"uk/checks.json names local exclusion register {register!r} but "
                f"the runtime loads {UK_LOCAL_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE!r}."
            )
        errors = dict(
            _local_target_error_items(context.artifacts["local_target_diagnostics"])
        )
        exclusions, out_of_line = _in_line(
            uk_default_local_target_fit_reviewed_exclusions(), context
        )
        result = uk_target_fit_gate(
            errors,
            reviewed_exclusions=exclusions,
            now=_exclusion_clock(context),
            **kwargs,
        )
        return _with_out_of_line(result, context, out_of_line)
    if register != UK_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE:
        raise ValueError(
            f"uk/checks.json names exclusion register {register!r} but the "
            f"runtime loads {UK_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE!r}."
        )
    exclusions, _source = _resolve_target_fit_exclusions(context)
    exclusions, out_of_line = _in_line(exclusions, context)
    parity = context.artifacts["parity_evidence"]
    result = uk_target_fit_gate(
        parity.target_relative_errors,
        reviewed_exclusions=exclusions,
        now=_exclusion_clock(context),
        **kwargs,
    )
    return _with_out_of_line(result, context, out_of_line)


def _evaluate_named_target_fit(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    """The named targets' rows in the calibration's own relative errors, the
    figures the target-fit gate reads; no exclusion register applies."""

    parity = context.artifacts["parity_evidence"]
    return uk_named_target_fit_gate(
        parity.target_relative_errors,
        targets=parameters["targets"],
        max_abs_relative_error=parameters["max_abs_relative_error"],
    )


def _target_fit_required_artifacts(
    parameters: Mapping[str, Any],
) -> frozenset[str]:
    if parameters.get("surface") == "local_candidate":
        return frozenset({"local_target_diagnostics", "exclusions_evaluated_on"})
    return frozenset({"parity_evidence", "exclusions_evaluated_on"})


def _evaluate_input_mass_parity(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    kwargs = dict(parameters)
    reference_name = kwargs.pop("reference", None)
    declared_registry = kwargs.pop("reference_registry", None)
    register = kwargs.pop("reviewed_exclusions_resource", None)
    relative_tolerance = kwargs.pop("relative_tolerance", None)
    minimum_reference_total = kwargs.pop("minimum_reference_total", None)
    maximum_relative_drop = kwargs.pop("maximum_relative_drop", None)
    if maximum_relative_drop is None:
        raise ValueError(
            "uk/checks.json input_mass_parity declares no maximum_relative_drop; "
            "the drop limit is part of the reviewed policy (microcosm#1095)."
        )
    coerced_registry = coerce_input_mass_reference_registry(
        declared_registry, label="uk/checks.json input_mass_parity"
    )
    if coerced_registry != dict(UK_INPUT_MASS_REFERENCE_REGISTRY):
        raise ValueError(
            "uk/checks.json declares input-mass reference_registry that does "
            "not match the runtime registry; the declared pins and enforced "
            "pins must move together."
        )
    if reference_name not in coerced_registry:
        raise ValueError(
            f"uk/checks.json declares input-mass reference {reference_name!r} "
            f"but known references are {sorted(coerced_registry)}."
        )
    reference = context.artifacts["input_mass_reference"]
    descriptor = coerced_registry[reference_name].descriptor_for(reference)
    if register != UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE:
        raise ValueError(
            f"uk/checks.json names exclusion register {register!r} but the "
            f"runtime loads {UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE!r}."
        )
    exclusions, _source = _resolve_input_mass_exclusions(
        context, reference=reference.label
    )
    exclusions, out_of_line = _in_line(exclusions, context)
    policy = UKInputMassParityPolicy(
        relative_tolerance=relative_tolerance,
        minimum_reference_total=minimum_reference_total,
        maximum_relative_drop=maximum_relative_drop,
        reviewed_exclusions=exclusions,
    )
    # The reference is compared against the surface the release ships: the
    # export frame, with the reviewed export exclusions dropped (and on the
    # national line the geographic clone indices, microcosm#931). The release
    # cut already loads that frame; at the national seam the raw frame still
    # carries the spine's WAS property_wealth, which the reference also
    # stores, so comparing it there would call the signed exclusion stale
    # (microcosm#1106).
    export_frame = uk_release_export_frame(context.frame, line=_release_line(context))
    result = uk_input_mass_parity_gate(
        uk_input_mass_totals(export_frame),
        reference,
        descriptor=descriptor,
        policy=policy,
        now=_exclusion_clock(context),
        candidate_carriers=uk_input_mass_carriers(export_frame),
        **kwargs,
    )
    return _with_out_of_line(result, context, out_of_line)


def _input_mass_reference_evidence(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> object:
    reference_name = str(parameters["reference"])
    reference = context.artifacts["input_mass_reference"]
    exclusions, source = _resolve_input_mass_exclusions(
        context, reference=reference.label
    )
    return {
        "reference": reference_name,
        "reference_label": reference.label,
        "reference_evidence_sha256": _input_mass_reference_evidence_sha256(reference),
        "exclusions_policy": source,
        "reviewed_exclusions": _exclusion_payload(exclusions),
    }


def _evaluate_ledger_compile_parity(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    fixture_resource = str(parameters["fixture_resource"])
    fixture = _load_ledger_compile_parity_fixture(fixture_resource)
    signed_differences = parameters.get("signed_differences", ())
    signed_resource = parameters.get("signed_differences_resource")
    if signed_resource is not None:
        signed_differences = json.loads(
            country_resource("uk", str(signed_resource)).read_text()
        )["differences"]
    target_period = parameters["target_period"]
    registry_artifact = _ledger_compile_parity_registry_artifact(parameters)
    return ledger_compile_parity_gate(
        _ledger_compile_parity_registry(
            context,
            target_period,
            registry_artifact=registry_artifact,
        ),
        fixture,
        signed_differences=signed_differences,
        # The compile's own report of the references that did not resolve at
        # this period: the signed resource classifies their fixture rows as
        # ledger_absent, and the gate can only reproduce that kind with it.
        unsupported=_ledger_compile_parity_unsupported(
            context, target_period, registry_artifact=registry_artifact
        ),
    )


def _load_ledger_compile_parity_fixture(fixture_resource: str) -> dict[str, Any]:
    fixture = json.loads(country_resource("uk", fixture_resource).read_text())
    if fixture_resource == LOCAL_REGISTRY_PARITY_FIXTURE_RESOURCE:
        return align_uk_local_registry_parity_fixture(fixture)
    # The national fixtures spell the incumbent's regional rows their own way;
    # the receipts are signed against the region-tier names (microcosm#905).
    return align_uk_national_registry_parity_fixture(fixture)


def _ledger_compile_parity_evidence(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> object:
    target_period = parameters["target_period"]
    registry_artifact = _ledger_compile_parity_registry_artifact(parameters)
    registry = _ledger_compile_parity_registry(
        context,
        target_period,
        registry_artifact=registry_artifact,
    )
    fixture_resource = str(parameters["fixture_resource"])
    fixture_text = country_resource("uk", fixture_resource).read_text()
    return {
        "registry_artifact": registry_artifact,
        "registry_version": getattr(registry, "version", None),
        "registry_count": len(registry) if hasattr(registry, "__len__") else None,
        "fixture_resource": fixture_resource,
        "fixture_sha256": hashlib.sha256(fixture_text.encode("utf-8")).hexdigest(),
        "target_period": target_period,
        "signed_differences": parameters.get("signed_differences", ()),
        "signed_differences_resource": parameters.get("signed_differences_resource"),
        # The report decides the verdict (a fixture row is ledger_absent only
        # where the compile reported its reference), so it is attested with
        # the registry: the same registry with and without the report must not
        # share one evidence digest.
        "unsupported_references": sorted(
            str(row["name"])
            for row in _ledger_compile_parity_unsupported(
                context, target_period, registry_artifact=registry_artifact
            )
        ),
    }


def _ledger_compile_parity_registry(
    context: EvidenceContext,
    target_period: object,
    *,
    registry_artifact: str = "uk_ledger_compiled_registries",
) -> object:
    registries = context.artifacts[registry_artifact]
    if not isinstance(registries, Mapping):
        raise TypeError(f"{registry_artifact} must map target periods to registries.")
    if target_period in registries:
        return registries[target_period]
    target_period_key = str(target_period)
    if target_period_key in registries:
        return registries[target_period_key]
    raise KeyError(
        f"UK Ledger compile parity artifact {registry_artifact!r} has no registry "
        f"for target period {target_period!r}; available periods: "
        f"{sorted(map(str, registries))}."
    )


_LEDGER_COMPILE_PARITY_REGISTRY_ARTIFACTS = frozenset(
    {
        "uk_ledger_compiled_registries",
        "uk_ledger_compiled_local_registries",
    }
)
#: Beside each compiled-registries artifact, the compile's unsupported
#: references by target period: one entry for every compiled period, empty
#: where every reference resolved. A producer that leaves it out gives the
#: parity gates no evidence, and a release candidate blocks on that.
_LEDGER_COMPILE_PARITY_UNSUPPORTED_ARTIFACTS: Mapping[str, str] = MappingProxyType(
    {
        "uk_ledger_compiled_registries": "uk_ledger_compile_unsupported",
        "uk_ledger_compiled_local_registries": "uk_ledger_compile_local_unsupported",
    }
)


def _ledger_compile_parity_registry_artifact(
    parameters: Mapping[str, Any],
) -> str:
    artifact = str(parameters.get("registry_artifact", "uk_ledger_compiled_registries"))
    if artifact not in _LEDGER_COMPILE_PARITY_REGISTRY_ARTIFACTS:
        raise ValueError(
            "ledger_compile_parity registry_artifact must be one of "
            f"{sorted(_LEDGER_COMPILE_PARITY_REGISTRY_ARTIFACTS)}, got "
            f"{artifact!r}."
        )
    return artifact


def _ledger_compile_parity_unsupported(
    context: EvidenceContext,
    target_period: object,
    *,
    registry_artifact: str,
) -> tuple[Mapping[str, object], ...]:
    """The compile's unsupported references at ``target_period``.

    The producer writes an entry for every period it compiled, so a period
    with no entry is a producer that dropped the report, not a clean compile.
    """

    artifact = _LEDGER_COMPILE_PARITY_UNSUPPORTED_ARTIFACTS[registry_artifact]
    by_period = context.artifacts[artifact]
    if not isinstance(by_period, Mapping):
        raise TypeError(
            f"{artifact} must map target periods to the compile's unsupported "
            "references."
        )
    for key in (target_period, str(target_period)):
        if key in by_period:
            rows = tuple(by_period[key])
            if not all(isinstance(row, Mapping) and "name" in row for row in rows):
                raise TypeError(
                    f"{artifact} rows for target period {target_period!r} must be "
                    "mappings that name their reference."
                )
            return rows
    raise KeyError(
        f"UK Ledger compile parity artifact {artifact!r} has no entry for target "
        f"period {target_period!r}; available periods: "
        f"{sorted(map(str, by_period))}."
    )


def _ledger_compile_parity_required_artifacts(
    parameters: Mapping[str, Any],
) -> frozenset[str]:
    registry_artifact = _ledger_compile_parity_registry_artifact(parameters)
    return frozenset(
        {
            registry_artifact,
            _LEDGER_COMPILE_PARITY_UNSUPPORTED_ARTIFACTS[registry_artifact],
        }
    )


def _evaluate_current_build_comparison(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return current_build_comparison(
        candidate_folder=context.artifacts["candidate_build_folder"],
        current_build_folder=context.artifacts["current_build_folder"],
        current_build_absent_reason=context.artifacts["current_build_absent_reason"],
        candidate_check_results=context.artifacts["build_check_results"],
        **dict(parameters),
    )


def _evaluate_build_commit_on_main(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return build_commit_on_main(context.artifacts["build_commit_evidence"])


def _evaluate_reference_is_current_build(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return reference_is_current_build(context.artifacts["candidate_build_folder"])


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

#: The UK consumer registry: the shared defaults plus a binding for every
#: gate ``uk/checks.json`` declares. ``weights_audit`` overrides the shared
#: binding to keep the legacy guard the shared one lacks — a fit stage
#: that emitted an empty record set is a failed audit, not a vacuous pass.
#: ``input_mass_parity`` overrides the generic data-in-artifacts binding
#: with a UK one that derives candidate evidence from the frame and holds the
#: supplied reference to the spec-declared pin (the microcosm#327 rule: a
#: parity gate's reference is a declared input, never implicit module
#: state).
UK_CHECK_BINDINGS: tuple[GateBinding, ...] = (
    UKGateBinding(
        name="uk_high_value_home_benchmarks",
        evaluator=_evaluate_high_value_home_benchmarks,
        parameter_keys=frozenset(
            {"minimum_rank_correlation", "maximum_regional_share_gap"}
        ),
        artifact_keys=frozenset({"uk_high_value_home_evidence"}),
        needs_frame=False,
        legacy_names=frozenset({"high_value_home_benchmarks"}),
    ),
    UKGateBinding(
        name="uk_high_value_home_support",
        evaluator=_evaluate_high_value_home_support,
        parameter_keys=frozenset(
            {"minimum_distinct_sources", "minimum_target_homes", "dominance_share"}
        ),
        artifact_keys=frozenset({"uk_high_value_home_evidence"}),
        needs_frame=False,
        legacy_names=frozenset({"high_value_home_support"}),
    ),
    UKGateBinding(
        name="uk_weights_audit",
        evaluator=_evaluate_weights_audit,
        parameter_keys=frozenset({"allowed_unweighted"}),
        artifact_keys=frozenset({"fit_weight_records"}),
        needs_frame=False,
        legacy_names=frozenset({"weights_audit"}),
    ),
    UKGateBinding(
        name="uk_release_input_coverage_manifest_current",
        evaluator=_evaluate_release_input_coverage_manifest_current,
        artifact_keys=frozenset({"coverage_engine"}),
        needs_frame=False,
        legacy_names=_RELEASE_INPUT_COVERAGE_NAMES,
    ),
    # The evaluation needs the spine build state beside the engine
    # (microcosm#1115 review): without it the check is evidence_absent,
    # never a verdict on the calibrated frame.
    UKGateBinding(
        name="uk_release_input_coverage",
        evaluator=_evaluate_release_input_coverage,
        artifact_keys=frozenset(
            {"coverage_engine", "spine_frame", "reference_surface"}
        ),
        legacy_names=_RELEASE_INPUT_COVERAGE_NAMES,
    ),
    UKGateBinding(
        name="uk_source_coverage",
        evaluator=_evaluate_source_coverage,
        artifact_keys=frozenset({"build_stage_names"}),
        needs_frame=False,
        evidence=_stage_names_evidence,
        legacy_names=frozenset({"source_coverage"}),
    ),
    UKGateBinding(
        name="uk_calibration_reference_coverage",
        evaluator=_evaluate_calibration_reference_coverage,
        artifact_keys=frozenset({"national_calibration"}),
        needs_frame=False,
        legacy_names=frozenset({"calibration_reference_coverage"}),
    ),
    UKGateBinding(
        name="uk_nonnegative_columns",
        evaluator=_evaluate_nonnegative_columns,
        artifact_keys=frozenset({"build_stage_names"}),
        legacy_names=frozenset({"nonnegative_columns"}),
    ),
    UKGateBinding(
        name="uk_column_implication",
        evaluator=_evaluate_column_implication,
        parameter_keys=frozenset(
            {
                "numeric_entity",
                "numeric_column",
                "numeric_group_column",
                "boolean_entity",
                "boolean_id_column",
                "boolean_column",
                "threshold",
                "capital_column",
                "carrier_column",
                "sentinel",
                # The recorded capitals' property shares (microcosm#1095).
                "property_shares",
                "sum_tolerance",
            }
        ),
        legacy_names=frozenset({"column_implication"}),
    ),
    UKGateBinding(
        name="uk_take_up_signal",
        evaluator=_evaluate_take_up_signal,
        parameter_keys=frozenset(
            {
                "maximum_share_deviation",
                "under_two_usage_maximum_share_deviation",
                # microcosm#1521: the flags measured and recorded, never
                # failed on.
                "diagnostic_outputs",
            }
        ),
        legacy_names=frozenset({"take_up_signal"}),
    ),
    UKGateBinding(
        name="uk_enum_domain",
        evaluator=_evaluate_enum_domain,
        parameter_keys=frozenset({"columns", "partition_column", "domains_by_nation"}),
        legacy_names=frozenset({"enum_domain"}),
    ),
    UKGateBinding(
        name="uk_support",
        evaluator=_evaluate_support,
        parameter_keys=frozenset(
            {"support_bounds_resource", "support_bounds_resources"}
        ),
        legacy_names=frozenset({"support"}),
    ),
    UKGateBinding(
        name="uk_cgt_projection_entrants",
        evaluator=_evaluate_cgt_projection_entrants,
        parameter_keys=_CGT_PROJECTION_PARAMETER_KEYS,
        artifact_keys=frozenset({UK_CGT_PROJECTION_ARTIFACT_KEY}),
        evidence=_cgt_projection_evidence,
        legacy_names=frozenset({"cgt_projection_entrants"}),
    ),
    UKGateBinding(
        name="uk_aggregate_admin",
        evaluator=_evaluate_aggregate_admin,
        parameter_keys=frozenset({"anchors", "default_rtol"}),
        artifact_keys=frozenset({"aggregate_admin"}),
        needs_frame=False,
        legacy_names=frozenset({"aggregate_admin", "aggregate_vs_admin"}),
    ),
    UKGateBinding(
        name="uk_degenerate_release_surface",
        evaluator=_evaluate_degenerate_release_surface,
        parameter_keys=frozenset({"reviewed_exclusions_resource"}),
        artifact_keys=frozenset({"exclusions_evaluated_on"}),
        evidence=_degenerate_exclusions_evidence,
        legacy_names=frozenset({"degenerate_release_surface"}),
    ),
    UKGateBinding(
        name="uk_zero_weight_strata",
        evaluator=_evaluate_zero_weight_strata,
        parameter_keys=frozenset({"declarations"}),
        legacy_names=frozenset({"zero_weight_strata"}),
    ),
    UKGateBinding(
        name="uk_weight_ess",
        evaluator=_evaluate_weight_ess,
        parameter_keys=frozenset({"minimum_ess_fraction"}),
        legacy_names=frozenset({"weight_ess"}),
    ),
    UKGateBinding(
        name="uk_weight_ratio",
        evaluator=_evaluate_weight_ratio,
        parameter_keys=frozenset({"maximum_max_to_median_ratio"}),
        legacy_names=frozenset({"weight_ratio"}),
    ),
    UKGateBinding(
        name="uk_spine_agreement",
        evaluator=_evaluate_geography_ladder,
        legacy_names=frozenset({"spine_agreement", "uk_geography_ladder"}),
    ),
    UKGateBinding(
        name="uk_area_support",
        evaluator=_evaluate_area_support,
        parameter_keys=frozenset(
            {
                "crosswalk_resource",
                "geography_levels",
                "minimum_rows",
                "minimum_effective_sample_size",
                "minimum_distinct_sources",
                "exclusions_resource",
            }
        ),
        artifact_keys=frozenset({"uk_area_support_summary", "exclusions_evaluated_on"}),
        needs_frame=False,
        legacy_names=frozenset({"area_support"}),
    ),
    UKGateBinding(
        name="uk_per_family_fit",
        evaluator=_evaluate_per_family_fit,
        parameter_keys=frozenset(
            {
                "within",
                "min_family_share",
                "hard_within",
                "min_hard_family_share",
                "min_family_size",
            }
        ),
        artifact_keys=frozenset({"local_target_diagnostics"}),
        needs_frame=False,
        legacy_names=frozenset({"per_family_fit"}),
    ),
    UKGateBinding(
        name="uk_export_surface",
        evaluator=_evaluate_export_surface,
        parameter_keys=frozenset({"allowed_extra_columns", "reviewed_exclusions"}),
        artifact_keys=frozenset({"parity_evidence", "reference_surface"}),
        needs_frame=False,
        legacy_names=frozenset({"export_surface"}),
    ),
    UKGateBinding(
        name="uk_target_surface",
        evaluator=_evaluate_target_surface,
        parameter_keys=frozenset(
            {
                "expected",
                "registry_artifact",
                "target_period",
                "crosswalk_resource",
                "membership_resource",
            }
        ),
        artifact_selector=_target_surface_required_artifacts,
        needs_frame=False,
        evidence=_target_surface_evidence,
        legacy_names=frozenset({"target_surface"}),
    ),
    UKGateBinding(
        name="uk_target_fit",
        evaluator=_evaluate_target_fit,
        parameter_keys=frozenset(
            {"max_abs_relative_error", "reviewed_exclusions_resource", "surface"}
        ),
        artifact_selector=_target_fit_required_artifacts,
        needs_frame=False,
        legacy_names=frozenset({"target_fit"}),
    ),
    UKGateBinding(
        name="uk_named_target_fit",
        evaluator=_evaluate_named_target_fit,
        parameter_keys=frozenset({"targets", "max_abs_relative_error"}),
        artifact_keys=frozenset({"parity_evidence"}),
        needs_frame=False,
        legacy_names=frozenset({"named_target_fit"}),
    ),
    UKGateBinding(
        name="uk_input_mass_parity",
        evaluator=_evaluate_input_mass_parity,
        parameter_keys=frozenset(
            {
                "reference",
                "reference_registry",
                "reviewed_exclusions_resource",
                "relative_tolerance",
                "minimum_reference_total",
                "maximum_relative_drop",
                "candidate_name",
            }
        ),
        artifact_keys=frozenset({"input_mass_reference", "exclusions_evaluated_on"}),
        evidence=_input_mass_reference_evidence,
        legacy_names=frozenset({"input_mass_parity"}),
    ),
    UKGateBinding(
        name="uk_ledger_compile_parity",
        evaluator=_evaluate_ledger_compile_parity,
        parameter_keys=frozenset(
            {
                "fixture_resource",
                "signed_differences",
                "signed_differences_resource",
                "target_period",
                "registry_artifact",
            }
        ),
        artifact_selector=_ledger_compile_parity_required_artifacts,
        needs_frame=False,
        evidence=_ledger_compile_parity_evidence,
        legacy_names=frozenset({"ledger_compile_parity"}),
    ),
    # The local-area release candidate's data checks, which the candidate
    # preflight decides on the finished build's candidate manifest
    # (local_release.final).
    FunctionBinding(
        name="uk_local_doctrine",
        gate=local_doctrine,
        parameter_keys=frozenset(
            {
                "max_weight_ratio",
                "target_weight_rule",
                "solve_epochs",
                "clone_count",
                "frs_vintages",
            }
        ),
        artifact_arguments={"manifest": CANDIDATE_MANIFEST},
    ),
    FunctionBinding(
        name="uk_local_size_doctrine",
        gate=local_size_doctrine,
        parameter_keys=frozenset(
            {
                "dataset_households",
                "selection_pi_hi",
                "baseline_pi_floor",
                "refit_l2",
                "selection_search_bracket",
            }
        ),
        artifact_arguments={"manifest": CANDIDATE_MANIFEST},
    ),
    FunctionBinding(
        name="uk_local_measure_resolution",
        gate=local_measure_resolution,
        artifact_arguments={"manifest": CANDIDATE_MANIFEST},
    ),
    FunctionBinding(
        name="uk_local_holdout_record",
        gate=local_holdout_record,
        parameter_keys=frozenset({"folds"}),
        artifact_arguments={"manifest": CANDIDATE_MANIFEST},
    ),
    FunctionBinding(
        name="uk_local_census_uprating",
        gate=local_census_uprating,
        parameter_keys=frozenset({"grains"}),
        artifact_arguments={"manifest": CANDIDATE_MANIFEST},
    ),
    FunctionBinding(
        name="uk_local_measure_exclusions_in_force",
        gate=local_measure_exclusions_in_force,
        artifact_arguments={
            "manifest": CANDIDATE_MANIFEST,
            "evaluated_on": EVALUATED_ON,
        },
    ),
    *(
        UKStageReceiptBinding(name=f"uk_stage_{check}", check=check)
        for check in UK_STAGE_RECEIPT_CHECKS
    ),
    # The household base's admission checks (stage calibration.household_base)
    # and the certifier's own checks (stage national_release.final).
    UKGateBinding(
        name="uk_household_base_spine_checks",
        evaluator=evaluate_household_base_spine_checks,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS["uk_household_base_spine_checks"],
        needs_frame=False,
    ),
    UKGateBinding(
        name="uk_household_base_roster",
        evaluator=evaluate_household_base_roster,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS["uk_household_base_roster"],
        needs_frame=False,
    ),
    UKGateBinding(
        name="uk_household_base_national_shape",
        evaluator=evaluate_household_base_national_shape,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS[
            "uk_household_base_national_shape"
        ],
        needs_frame=False,
    ),
    UKGateBinding(
        name="uk_household_base_isa_income_contract",
        evaluator=evaluate_household_base_isa_income_contract,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS[
            "uk_household_base_isa_income_contract"
        ],
        needs_frame=True,
    ),
    UKGateBinding(
        name="uk_national_area_basis_exclusion_signed",
        evaluator=evaluate_national_area_basis_exclusion_signed,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS[
            "uk_national_area_basis_exclusion_signed"
        ],
        needs_frame=False,
    ),
    UKGateBinding(
        name="uk_household_base_release_candidate",
        evaluator=evaluate_household_base_release_candidate,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS[
            "uk_household_base_release_candidate"
        ],
        needs_frame=False,
    ),
    UKGateBinding(
        name="uk_household_base_geography",
        evaluator=evaluate_household_base_geography,
        parameter_keys=frozenset({"clone_count"}),
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS["uk_household_base_geography"],
        needs_frame=False,
    ),
    UKGateBinding(
        name="uk_household_base_package",
        evaluator=evaluate_household_base_package,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS["uk_household_base_package"],
        needs_frame=False,
    ),
    UKGateBinding(
        name="uk_reform_validation_complete",
        evaluator=evaluate_reform_validation_complete,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS["uk_reform_validation_complete"],
        needs_frame=False,
    ),
    UKGateBinding(
        name="uk_no_clone_index",
        evaluator=evaluate_no_clone_index,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS["uk_no_clone_index"],
        needs_frame=True,
    ),
    UKGateBinding(
        name="uk_score_receipt",
        evaluator=evaluate_score_receipt,
        artifact_keys=HOUSEHOLD_BASE_CHECK_ARTIFACTS["uk_score_receipt"],
        needs_frame=False,
    ),
    # The promotion parts' checks: where the build came from (3.1 · 1), and
    # the build against its release's current build, read from both builds'
    # folders by the entry's release (2.1 · 5). The build verification
    # command (3.1 · 1) gives every artifact these read.
    UKGateBinding(
        name="uk_build_commit_on_main",
        evaluator=_evaluate_build_commit_on_main,
        parameter_keys=frozenset(),
        artifact_keys=frozenset({"build_commit_evidence"}),
        needs_frame=False,
        legacy_names=frozenset({BUILD_COMMIT_ON_MAIN}),
    ),
    UKGateBinding(
        name="uk_reference_is_current_build",
        evaluator=_evaluate_reference_is_current_build,
        parameter_keys=frozenset(),
        artifact_keys=frozenset({"candidate_build_folder"}),
        needs_frame=False,
        legacy_names=frozenset({REFERENCE_IS_CURRENT_BUILD}),
    ),
    UKGateBinding(
        name="uk_current_build_comparison",
        evaluator=_evaluate_current_build_comparison,
        parameter_keys=frozenset(
            {
                "release",
                "tolerance",
                "strictly_lower",
                "same_target_rows",
                "minimum_current_target_share",
            }
        ),
        artifact_keys=frozenset(
            {
                "candidate_build_folder",
                "current_build_folder",
                "current_build_absent_reason",
                "build_check_results",
            }
        ),
        needs_frame=False,
        legacy_names=frozenset({CURRENT_BUILD_COMPARISON}),
    ),
    # The national targets node's check of the Ledger artifact against the
    # committed feed pin (stage national_feed.pin), which
    # --allow-unpinned-feed waives.
    UKGateBinding(
        name="uk_ledger_feed_pin",
        evaluator=_evaluate_ledger_feed_pin,
        artifact_keys=frozenset({UK_CHRONICLE_FEED_PIN_MISMATCHES}),
        needs_frame=False,
    ),
)

#: Every first-party module the UK bindings compute through: each binding's
#: evaluator and hooks, what they call, to a fixed point, this module among
#: them, and :mod:`microcosm.build.check_registry`, which decides which
#: bindings a UK run gets. A kernel that evaluates whichever checks its node
#: names through the registry keys on them all: the national gates, whose node's gate scope
#: names their gates (microcosm#931 ruling 6). The gate batteries, whose
#: phases declare their gates, key each phase on its own gates' share of
#: these instead. test_uk_graph derives the set from the registry and holds
#: this list to it exactly.
UK_GATE_REGISTRY_MODULES: tuple[str, ...] = (
    "microcosm.build.atomic_geography",
    "microcosm.build.atomic_support_conditioning",
    "microcosm.build.bounded_amounts",
    "microcosm.build.build_commit_check",
    "microcosm.build.cell_pooling",
    "microcosm.build.check_registry",
    "microcosm.build.chronicle_epoch",
    "microcosm.build.copy_agreement",
    "microcosm.build.current_build_comparison",
    "microcosm.build.declared_registers",
    "microcosm.build.derived_resource",
    "microcosm.build.donor_aging",
    "microcosm.build.donor_aging_declaration",
    "microcosm.build.gate_battery",
    "microcosm.build.gates",
    "microcosm.build.head_to_head",
    "microcosm.build.input_mass",
    "microcosm.build.input_mass_policy",
    "microcosm.build.ledger_targets",
    "microcosm.build.plan",
    "microcosm.build.reviewed_exclusions",
    "microcosm.build.source_lineage",
    "microcosm.build.spec_release_files",
    "microcosm.build.stochastic_assignment",
    "microcosm.build.stored_target_comparison",
    "microcosm.build.target_holdouts",
    "microcosm.build.trace",
    "microcosm.build.transport.evidence_contract",
    "microcosm.build.transport.gate_bindings",
    "microcosm.build.transport.weight_quality",
    "microcosm.build.uk_runtime.area_home_values",
    "microcosm.build.uk_runtime.atomic_area_conditioning",
    "microcosm.build.uk_runtime.atomic_area_support",
    "microcosm.build.uk_runtime.battery_bindings",
    "microcosm.build.uk_runtime.brma_area_layer",
    "microcosm.build.uk_runtime.bus_fare_pricing",
    "microcosm.build.uk_runtime.bus_support_pricing",
    "microcosm.build.uk_runtime.bus_use_incidence",
    "microcosm.build.uk_runtime.calibration_run",
    "microcosm.build.uk_runtime.candidate_score",
    "microcosm.build.uk_runtime.cgt_projection",
    "microcosm.build.uk_runtime.chronicle_feed",
    "microcosm.build.uk_runtime.copy_id_table",
    "microcosm.build.uk_runtime.council_tax_band_d",
    "microcosm.build.uk_runtime.council_tax_constants",
    "microcosm.build.uk_runtime.country_adapter",
    "microcosm.build.uk_runtime.cut_reference",
    "microcosm.build.uk_runtime.dfe_spring_term",
    "microcosm.build.uk_runtime.diagnostics",
    "microcosm.build.uk_runtime.donor_aging",
    "microcosm.build.uk_runtime.energy_pricing",
    "microcosm.build.uk_runtime.etb_services",
    "microcosm.build.uk_runtime.float_tolerance",
    "microcosm.build.uk_runtime.frs_annual_income",
    "microcosm.build.uk_runtime.frs_area_draw_columns",
    "microcosm.build.uk_runtime.frs_release",
    "microcosm.build.uk_runtime.frs_take_up",
    "microcosm.build.uk_runtime.gambling_participation",
    "microcosm.build.uk_runtime.geography_first_roster",
    "microcosm.build.uk_runtime.geography_ladder",
    "microcosm.build.uk_runtime.high_value_home_gates",
    "microcosm.build.uk_runtime.high_value_homes",
    "microcosm.build.uk_runtime.hmrc_capital_gains",
    "microcosm.build.uk_runtime.household_base_checks",
    "microcosm.build.uk_runtime.household_lineage",
    "microcosm.build.uk_runtime.lcfs_consumption",
    "microcosm.build.uk_runtime.ledger_fact_vendoring",
    "microcosm.build.uk_runtime.ledger_targets",
    "microcosm.build.uk_runtime.local_authority_input",
    "microcosm.build.uk_runtime.local_doctrine",
    "microcosm.build.uk_runtime.local_release_checks",
    "microcosm.build.uk_runtime.local_targets",
    "microcosm.build.uk_runtime.national_frame",
    "microcosm.build.uk_runtime.nts_bus_travel",
    "microcosm.build.uk_runtime.property_localisation",
    "microcosm.build.uk_runtime.receipt_counts",
    "microcosm.build.uk_runtime.reference_surface",
    "microcosm.build.uk_runtime.reform_validation",
    "microcosm.build.uk_runtime.release_certification",
    "microcosm.build.uk_runtime.release_identity",
    "microcosm.build.uk_runtime.release_input_coverage",
    "microcosm.build.uk_runtime.rfdr_area_layer",
    "microcosm.build.uk_runtime.rowwise_geography",
    "microcosm.build.uk_runtime.source_runtime",
    "microcosm.build.uk_runtime.spine_build",
    "microcosm.build.uk_runtime.spine_council_tax",
    "microcosm.build.uk_runtime.spine_geography",
    "microcosm.build.uk_runtime.spine_posture",
    "microcosm.build.uk_runtime.stage_health",
    "microcosm.build.uk_runtime.stock_cell_declarations",
    "microcosm.build.uk_runtime.stock_cells",
    "microcosm.build.uk_runtime.support_channel_names",
    "microcosm.build.uk_runtime.take_up_contract",
    "microcosm.build.uk_runtime.tenure_constants",
    "microcosm.build.uk_runtime.terminal_gates",
    "microcosm.build.uk_runtime.uc_capital_coherence",
    "microcosm.build.uk_runtime.weighted_integrity",
    "microcosm.build.us_runtime.battery_bindings",
    "microcosm.build.weighted_quantiles",
    "microcosm.calibrate.geography_constants",
    "microcosm.calibrate.hierarchy",
    "microcosm.calibrate.registry",
    "microcosm.calibrate.solve",
    "microcosm.calibrate.target",
    "microcosm.data.contract",
    "microcosm.diagnostics.check_constants",
    "microcosm.diagnostics.check_results",
    "microcosm.diagnostics.schema",
    "microcosm.frame.adapters.policyengine_uk",
    "microcosm.frame.materialize",
    "microcosm.graph.canonical",
    "microcosm.graph.randomness",
)


def uk_gate_registry_modules() -> tuple[ModuleType, ...]:
    """The modules :data:`UK_GATE_REGISTRY_MODULES` names, imported, for a
    kernel's implementation hash."""

    return tuple(importlib.import_module(name) for name in UK_GATE_REGISTRY_MODULES)
