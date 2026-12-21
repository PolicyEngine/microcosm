"""Stage-time health gates for the UK FRS spine build."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

from microcosm.build.bounded_amounts import FINITE_NONNEGATIVE, amounts_within_bound
from microcosm.build.copy_agreement import rows_agree_with_parents
from microcosm.build.gates import GateResult
from microcosm.build.stochastic_assignment import binomial_share_tolerance
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime.float_tolerance import UK_FLOAT_RELATIVE_TOLERANCE
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.receipt_counts import (
    UK_BELOW_TEN_BAND,
    UK_COUNTED_AMONG_CLONE_ZERO,
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
)
from microcosm.build.uk_runtime.support_channel_names import (
    HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
    PERSON_IS_SPI_INCOME_BAND_CARRIER,
    SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
    SPI_INCOME_BAND_FULL_SEATING,
    SPI_INCOME_BAND_SEATINGS,
    SPI_SUPPORT_COPY_ID_FIELD,
)

_UK_PACKAGE = "microcosm.build.uk"
_FLOAT_RELATIVE_TOLERANCE = UK_FLOAT_RELATIVE_TOLERANCE


def uk_stage_health_gate(
    *,
    evidence: Mapping[str, object],
    stage: str,
    check: str,
    parameters: Mapping[str, object],
    frame: object | None = None,
    geography: object | None = None,
    supports: object | None = None,
) -> GateResult:
    """Evaluate one spine-stage receipt against spec-declared thresholds.

    ``frame`` is the gate phase's frame, which four checks read: the band
    donor check recomputes a capped seating's seats there, the copy area
    check compares each copy with its parent there, the council-tax check
    holds each household's reductions within its bill there, and the area
    mapping check re-derives every household's ladder there (microcosm#931).
    ``geography`` and ``supports`` are the spine's geography block and the
    bytes of the conditioned supports it pins, which the area mapping check
    alone reads (:data:`SPINE_GEOGRAPHY_ARTIFACT`,
    :data:`ATOMIC_AREA_SUPPORTS_ARTIFACT`).
    """

    if evidence.get("stage") not in {stage, _legacy_receipt_stage(stage)}:
        return GateResult(
            name="stage_health",
            passed=False,
            failures=(
                f"{stage}: receipt stage {evidence.get('stage')!r} does not match.",
            ),
            details={"stage": stage, "check": check},
        )
    if check == "support_clip":
        return _support_clip_gate(stage, evidence, parameters)
    if check == "realization_target":
        return _realization_target_gate(stage, evidence, parameters)
    if check == "student_loan_plans":
        return _student_loan_plans_gate(stage, evidence, parameters)
    if check == "cgt_incidence_mass":
        return _cgt_incidence_mass_gate(stage, evidence, parameters)
    if check == "spi_support_channel":
        return _spi_support_channel_gate(stage, evidence, parameters)
    if check == "spi_income_spine":
        return _spi_income_spine_gate(stage, evidence, parameters)
    if check == "frs_annual_income_spells":
        return _frs_annual_income_spells_gate(stage, evidence, parameters)
    if check == "pension_credit_take_up":
        return _pension_credit_take_up_gate(stage, evidence, parameters)
    if check == "uc_take_up":
        return _uc_take_up_gate(stage, evidence, parameters)
    if check == "child_benefit_take_up":
        return _child_benefit_take_up_gate(stage, evidence, parameters)
    if check == "take_up_signal":
        return _take_up_signal_gate(stage, evidence, parameters)
    if check == "spi_benefit_coherence":
        return _spi_benefit_coherence_gate(stage, evidence, parameters)
    if check == "source_signal":
        return _source_signal_gate(stage, evidence, parameters)
    if check == "age_tail_targets":
        return _age_tail_targets_gate(stage, evidence, parameters)
    if check == "cgt_residential_split":
        return _cgt_residential_split_gate(stage, evidence, parameters)
    if check == "cgt_support_split":
        return _cgt_support_split_gate(stage, evidence, parameters)
    if check == "high_value_home_support":
        return _high_value_home_support_gate(stage, evidence, parameters)
    if check == "spi_income_band_donor_support":
        return _spi_income_band_donor_support_gate(
            stage, evidence, parameters, frame=frame
        )
    if check == "cgt_imputation_summary":
        return _cgt_imputation_summary_gate(stage, evidence, parameters)
    if check == "cgt_asset_type_summary":
        return _cgt_asset_type_summary_gate(stage, evidence, parameters)
    if check == "cgt_incidence_anchor":
        return _cgt_incidence_anchor_gate(stage, evidence, parameters)
    if check == "latent_attribute_realization":
        return _latent_attribute_realization_gate(stage, evidence)
    if check == "household_composition":
        return _household_composition_gate(stage, evidence, parameters)
    if check == "wealth_coherence":
        return _wealth_coherence_gate(stage, evidence, parameters)
    if check == "energy_rake":
        return _energy_rake_gate(stage, evidence, parameters)
    if check == "bus_travel_facts":
        return _bus_travel_facts_gate(stage, evidence, parameters)
    if check == "bus_pricing":
        return _bus_pricing_gate(stage, evidence, parameters)
    if check == "consumption_basis":
        return _consumption_basis_gate(stage, evidence, parameters)
    if check == "recomposed_totals":
        return _recomposed_totals_gate(stage, evidence, parameters)
    if check == "decile_fit":
        return _decile_fit_gate(stage, evidence, parameters)
    if check == "road_fuel_incidence":
        return _road_fuel_incidence_gate(stage, evidence, parameters)
    if check == "road_fuel_level":
        return _road_fuel_level_gate(stage, evidence, parameters)
    if check == "excise_quantities":
        return _excise_quantities_gate(stage, evidence, parameters)
    if check == "gambling_participation":
        return _gambling_participation_gate(stage, evidence, parameters)
    if check == "bus_support_pricing":
        return _bus_support_pricing_gate(stage, evidence, parameters)
    if check == "property_components":
        return _property_components_gate(stage, evidence, parameters)
    if check == "property_purchases":
        return _property_purchases_gate(stage, evidence, parameters)
    if check == "spi_hourly_pay":
        return _spi_hourly_pay_gate(stage, evidence, parameters)
    if check == "legacy_closure_take_up":
        return _legacy_closure_take_up_gate(stage, evidence, parameters)
    if check == "apprentice_draw":
        return _apprentice_draw_gate(stage, evidence, parameters)
    if check == "isa_subscriptions":
        return _isa_subscriptions_gate(stage, evidence, parameters)
    if check == "isa_subscriptions_invariants":
        return _isa_subscriptions_invariants_gate(stage, evidence, parameters)
    if check == "was_lisa_anchor":
        return _was_lisa_anchor_gate(stage, evidence, parameters)
    if check == "company_cars":
        return _company_cars_gate(stage, evidence, parameters)
    if check == "occupation_redraw":
        return _occupation_redraw_gate(stage, evidence, parameters)
    if check == "sub_major_draw":
        return _sub_major_draw_gate(stage, evidence, parameters)
    if check == "atomic_mapping_integrity":
        return _atomic_mapping_integrity_gate(
            stage,
            evidence,
            parameters,
            frame=frame,
            geography=geography,
            supports=supports,
        )
    if check == "area_home_values":
        return _area_home_values_gate(stage, evidence, parameters)
    if check == "copy_area_agreement":
        return _copy_area_agreement_gate(stage, evidence, parameters, frame=frame)
    if check == "council_tax_reduction_within_bill":
        return _council_tax_reduction_within_bill_gate(stage, parameters, frame=frame)
    return GateResult(
        name="stage_health",
        passed=False,
        failures=(f"{stage}: unknown stage-health check {check!r}.",),
        details={"stage": stage, "check": check},
    )


def _legacy_receipt_stage(stage: str) -> str:
    if stage == "age_tail":
        return "uk_age_tail_disaggregation"
    return stage


def _pass(stage: str, check: str, details: Mapping[str, object]) -> GateResult:
    return GateResult(
        name="stage_health",
        passed=True,
        details={"stage": stage, "check": check, **dict(details)},
    )


def _fail(
    stage: str,
    check: str,
    failures: list[str],
    details: Mapping[str, object],
) -> GateResult:
    return GateResult(
        name="stage_health",
        passed=False,
        failures=tuple(failures),
        details={"stage": stage, "check": check, **dict(details)},
    )


#: Where a stage the build ran once per pooled FRS year keeps each year's
#: receipt, by the year's vintage (``frs_pool.FRS_YEARS_EVIDENCE``,
#: microcosm#1765). The key is written out here, not imported, so the stages
#: that bind this module do not compute through ``frs_pool``.
FRS_YEAR_RECEIPTS = "frs_years"


def frs_year_receipts(
    evidence: Mapping[str, object],
) -> dict[str, Mapping[str, object]] | None:
    """Each pooled FRS year's receipt by vintage, or None for one receipt.

    A stage the build ran once per pooled FRS year keeps the receipt of each
    year's run under :data:`FRS_YEAR_RECEIPTS` and names no stage itself
    (microcosm#1765). Each is the receipt a one-year build of that year
    gives, so a check holds each one on its own. A receipt that names its
    stage is one run's, as every one-year build's is.
    """

    if "stage" in evidence or FRS_YEAR_RECEIPTS not in evidence:
        return None
    receipts = _mapping(evidence[FRS_YEAR_RECEIPTS], label=FRS_YEAR_RECEIPTS)
    if not receipts:
        raise ValueError(f"{FRS_YEAR_RECEIPTS} names no FRS year.")
    return {
        str(vintage): _mapping(receipt, label=f"{FRS_YEAR_RECEIPTS}.{vintage}")
        for vintage, receipt in receipts.items()
    }


def frs_years_gate_result(
    stage: str, check: str, results: Mapping[str, GateResult]
) -> GateResult:
    """One verdict over a pooled stage's years, which passes when each year's does.

    Each failure names its year's vintage, and the details keep each year's
    own details under it (microcosm#1765).
    """

    if not results:
        raise ValueError(f"{stage}: a pooled {check} verdict needs an FRS year.")
    details = {
        FRS_YEAR_RECEIPTS: {
            vintage: dict(result.details) for vintage, result in results.items()
        }
    }
    if all(result.passed for result in results.values()):
        return _pass(stage, check, details)
    failures = [
        f"{vintage}: {failure}"
        for vintage, result in results.items()
        for failure in result.failures
    ]
    return _fail(stage, check, failures, details)


def _finite_number(value: object, *, label: str) -> float:
    if not isinstance(value, int | float) or not np.isfinite(float(value)):
        raise ValueError(f"{label} must be finite, got {value!r}.")
    return float(value)


def _mapping(value: object, *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object.")
    return value


def _receipt_clone_count(receipt: Mapping[str, object], *, label: str) -> int:
    """The geographic clone count ``K`` a receipt gives, or 1 where it gives none.

    A stage whose checked row counts grow with the clone count records
    ``clone_count`` only when ``K`` is more than one (microcosm#931), so a
    one-clone receipt keeps its form and its check reads the declared
    allowances as they stand.
    """

    clone_count = receipt.get("clone_count", 1)
    if (
        not isinstance(clone_count, int)
        or isinstance(clone_count, bool)
        or clone_count < 1
    ):
        raise ValueError(f"{label}.clone_count must be a positive integer.")
    return clone_count


def _rows_allowed(allowance: object, clone_count: int) -> str:
    """A row allowance as a failure prints it: as declared at one clone, and
    at ``K`` clones as the total, then the declared figure for each clone."""

    if clone_count == 1:
        return f"{allowance}"
    return (
        f"{int(allowance) * clone_count}, {allowance} for each of the "
        f"{clone_count} geographic clones"
    )


def _support_clip_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Every declared column's clip within its row allowances.

    The allowances are declared for one geographic clone. On ``K`` clones
    the stage clips every clone's rows, so each allowance is multiplied by
    the receipt's ``clone_count`` (microcosm#931); a receipt without one is
    one clone.
    """

    check = "support_clip"
    clip = _mapping(evidence.get("support_clip"), label=f"{stage}.support_clip")
    columns = _mapping(clip.get("columns"), label=f"{stage}.support_clip.columns")
    clone_count = _receipt_clone_count(clip, label=f"{stage}.support_clip")
    expected_columns = tuple(str(column) for column in parameters["columns"])
    exempt_columns = {str(column) for column in parameters.get("exempt_columns", ())}
    max_low = _mapping(
        parameters.get("max_clipped_low_rows_by_column", {}),
        label=f"{stage}.max_clipped_low_rows_by_column",
    )
    max_high = _mapping(
        parameters.get("max_clipped_high_rows_by_column", {}),
        label=f"{stage}.max_clipped_high_rows_by_column",
    )
    failures: list[str] = []
    for column in expected_columns:
        receipt = columns.get(column)
        if column in exempt_columns:
            if isinstance(receipt, Mapping) and receipt.get("exempt") is True:
                continue
            failures.append(f"{stage}: exempt column {column!r} is not marked exempt.")
            continue
        if not isinstance(receipt, Mapping):
            failures.append(f"{stage}: missing support-clip receipt for {column!r}.")
            continue
        for key in ("donor_min", "donor_max", "rows_considered"):
            if key not in receipt:
                failures.append(f"{stage}: {column!r} receipt is missing {key}.")
        low_rows = int(receipt.get("clipped_low_rows", -1))
        high_rows = int(receipt.get("clipped_high_rows", -1))
        allowed_low = max_low.get(column)
        allowed_high = max_high.get(column)
        # A missing allowance is not permission: without it the gate asserts
        # receipt shape only, and a stage clipping every row would pass a
        # release-blocking check — a green reflecting the absence of a check.
        if allowed_low is None:
            failures.append(
                f"{stage}: {column!r} declares no clipped_low_rows allowance; "
                "pin one at the receipted baseline or exempt the column."
            )
        elif low_rows > int(allowed_low) * clone_count:
            failures.append(
                f"{stage}: {column!r} clipped_low_rows {low_rows} exceeds "
                f"{_rows_allowed(allowed_low, clone_count)}."
            )
        if allowed_high is None:
            failures.append(
                f"{stage}: {column!r} declares no clipped_high_rows allowance; "
                "pin one at the receipted baseline or exempt the column."
            )
        elif high_rows > int(allowed_high) * clone_count:
            failures.append(
                f"{stage}: {column!r} clipped_high_rows {high_rows} exceeds "
                f"{_rows_allowed(allowed_high, clone_count)}."
            )
        if "donor_min" in receipt and "donor_max" in receipt:
            lower = _finite_number(receipt["donor_min"], label=f"{column}.donor_min")
            upper = _finite_number(receipt["donor_max"], label=f"{column}.donor_max")
            if lower > upper:
                failures.append(f"{stage}: {column!r} donor_min exceeds donor_max.")
    details: dict[str, object] = {
        "columns_checked": len(expected_columns) - len(exempt_columns),
        "exempt_columns": sorted(exempt_columns),
    }
    if clone_count > 1:
        details["clone_count"] = clone_count
    # The donor floor (microcosm#1063 c9): negative diary consumption is raised
    # to the declared floor before the clip ranges are read, so no clip range
    # may start below it and no negative donor row may remain.
    declared_floor = parameters.get("donor_floor")
    floor = evidence.get("donor_floor")
    if declared_floor is None:
        pass
    elif floor is None:
        failures.append(f"{stage}: missing the donor_floor receipt.")
    else:
        floor = _mapping(floor, label=f"{stage}.donor_floor")
        level = _finite_number(floor.get("floor"), label=f"{stage}.donor_floor.floor")
        if level != float(declared_floor):
            failures.append(
                f"{stage}: the donor floor {level} is not the declared {declared_floor}."
            )
        remaining = int(floor.get("remaining_negative_rows", -1))
        if remaining != 0:
            failures.append(
                f"{stage}: the donor floor left {remaining} negative consumption row(s)."
            )
        for column, receipt in columns.items():
            if isinstance(receipt, Mapping) and "donor_min" in receipt:
                lower = _finite_number(
                    receipt["donor_min"], label=f"{column}.donor_min"
                )
                if column in _mapping(floor.get("columns", {}), label="floor") and (
                    lower < level
                ):
                    failures.append(
                        f"{stage}: {column!r} clip range starts at {lower}, below "
                        f"the donor floor {level}."
                    )
        # Banded in the receipt (receipt_counts.extreme_count): passed through.
        details["donor_floor_rows_raised"] = floor.get("rows_raised", 0)
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _energy_rake_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The energy kWh rake fits the NEED shape at the published level, at prior weights.

    Fact checks on the lcfs ``energy_rake`` receipt, every published value
    recomputed here from the vendored rows the stage declares (never taken
    from the receipt): each cell's ``shape_target`` must be the vendored NEED
    mean of the declared consumption year; each fuel's level block must be
    the stage's declared published level over its level year (calendar 2024;
    microcosm#1113): the vendored DESNZ Energy Trends total, or for a fuel in
    ``spend_level_fuels`` the kWh the vendored ONS household spending buys at
    QEP's United Kingdom average prices (microcosm#1418); its ``factor`` that
    total over the frame's pre-level total, and the levelled frame total the
    published one; each cell's ``target`` must be shape times factor; and,
    where the stage declares the published gas-connected share, every region
    with a published share must sit within ``maximum_connected_share_deviation``
    of it after the imposition (a region the draw could not fill records a
    shortfall instead; with a declared ``connect_rule`` the walk connects
    households there, the receipt must name the declared rule and salt, and a
    shortfall stands only where the region ran out of households to connect).
    The residual check then holds the maximum absolute
    relative deviation of any cell mean from its levelled target, per margin
    and fuel, to ``maximum_relative_deviation``, one fixed tolerance on the
    IPF's cross-margin residual. That residual must be converged, not
    truncated: across each fuel's last ``convergence_window_sweeps`` sweeps,
    its ``sweep_residuals`` may range (maximum minus minimum) by at most
    ``maximum_residual_change_over_window``, so a rake stopped while its
    residual was still falling fails even when the truncated value sits inside
    the tolerance, and so does one oscillating inside the window. The window
    presupposes the rake runs more sweeps than the window is long; a shorter
    series fails closed. The rake must have run in kWh with gas over gas-connected rows
    and no zero-current cell; a missing margin, block, tolerance or sweep
    series fails closed. A cell the rake started at its NEED mean because
    every household in it drew no kWh must be one the stage declares in
    ``zero_kwh_cells_at_need_mean`` (microcosm#1240).

    The recomputation shares the stage's inputs, so it cannot see a wrong
    input row (Anthony's review of microcosm#1420). For a fuel levelled to
    ONS spending (electricity; gas keeps Energy Trends while ONS 04.5.2 counts
    bottled gas), the level over Energy Trends' volume must therefore sit
    inside ``ons_level_to_energy_trends_ratio``: 0.926 on the September 2026
    vintage, so a wrong ONS class or vintage, or a unit error, that moves it
    by more than about 8% fails. ONS's own revisions can move it as far: the
    June 2026 vintage gave 0.840 (Vahid's review of microcosm#1420), so a
    re-pin that crosses the bounds asks for the level to be re-adjudicated
    and is not by itself a data error. Every QEP payment method's level falls
    inside the bounds (0.882 to 0.970), so the stage's declared
    ``payment_method`` must equal the gate's ``qep_payment_method`` instead.

    This is where NEED, DESNZ and the connection share are checked; the
    calibrated frame is held to the bound ONS 04.5.1 electricity spend row
    instead (María's ruling, 2026-09-15; the 04.5.2 gas row is measured but
    held out while it counts bottled gas, microcosm#1095), and no gate
    re-checks these facts after calibration.
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.energy_pricing import (
        ELECTRICITY_KWH,
        GAS_CONNECTED_PUBLISHED_METER_SHARE,
        GAS_KWH,
        LEVEL_BASIS_ONS_HOUSEHOLD_SPEND,
        PRICE_DOMESTIC_ENERGY_KIND,
        declared_household_kwh_ceilings,
        declared_zero_kwh_cells_at_need_mean,
        need_margins_from_facts,
        pricing_operation,
        published_energy_level,
        published_gas_connected_shares,
    )

    check = "energy_rake"
    receipt = _mapping(evidence.get("energy_rake"), label=f"{stage}.energy_rake")
    tolerance = _finite_number(
        parameters.get("maximum_relative_deviation"),
        label=f"{stage}.maximum_relative_deviation",
    )
    share_tolerance = _finite_number(
        parameters.get("maximum_connected_share_deviation"),
        label=f"{stage}.maximum_connected_share_deviation",
    )
    window = parameters.get("convergence_window_sweeps")
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError(
            f"{stage}: energy_rake declares no positive convergence_window_sweeps."
        )
    flatness = _finite_number(
        parameters.get("maximum_residual_change_over_window"),
        label=f"{stage}.maximum_residual_change_over_window",
    )
    expected_margins = [str(m) for m in parameters.get("margins", ())]
    if not expected_margins:
        raise ValueError(f"{stage}: energy_rake declares no margins.")
    margins_period = parameters.get("margins_period_value")
    if not isinstance(margins_period, int) or isinstance(margins_period, bool):
        raise ValueError(f"{stage}: energy_rake declares no margins_period_value.")
    declared = pricing_operation(load_country_spec("uk").sources.stage_map()[stage])
    if declared is None:
        raise ValueError(
            f"{stage}: declares no {PRICE_DOMESTIC_ENERGY_KIND} operation."
        )
    if int(declared.get("margins_period_value", -1)) != margins_period:
        raise ValueError(
            f"{stage}: the gate's margins_period_value {margins_period} differs from "
            f"the stage's declared {declared.get('margins_period_value')!r}."
        )
    payment_method = parameters.get("qep_payment_method")
    if not isinstance(payment_method, str) or not payment_method:
        raise ValueError(f"{stage}: energy_rake declares no qep_payment_method.")
    if str(declared.get("payment_method")) != payment_method:
        raise ValueError(
            f"{stage}: the gate's qep_payment_method {payment_method!r} differs from "
            f"the stage's declared {declared.get('payment_method')!r}."
        )
    failures: list[str] = []
    if receipt.get("unit") != "kwh":
        failures.append(
            f"{stage}: energy rake unit is {receipt.get('unit')!r}, not kwh."
        )
    if receipt.get("gas_rake_population") != "gas_connected_rows":
        failures.append(
            f"{stage}: gas rake population is "
            f"{receipt.get('gas_rake_population')!r}, not gas_connected_rows."
        )
    if receipt.get("margins_period_value") != margins_period:
        failures.append(
            f"{stage}: receipt raked NEED {receipt.get('margins_period_value')!r}, "
            f"not the declared consumption year {margins_period}."
        )
    fit = receipt.get("fit")
    if not isinstance(fit, Mapping):
        failures.append(f"{stage}: energy_rake receipt carries no fit block.")
        fit = {}
    declared_margins = [str(m) for m in receipt.get("margins", ())]
    undeclared = sorted(set(declared_margins) - set(expected_margins))
    if undeclared:
        failures.append(f"{stage}: receipt rakes undeclared margins {undeclared}.")
    published = need_margins_from_facts(period_value=margins_period).targets
    level, level_receipt = published_energy_level(declared)
    factors_block = receipt.get("level_factor")
    level_block = receipt.get("level")
    factors: dict[str, float] = {}
    details: dict[str, object] = {
        "margins": expected_margins,
        "margins_period_value": margins_period,
        "maximum_relative_deviation": tolerance,
        "maximum_connected_share_deviation": share_tolerance,
        "convergence_window_sweeps": window,
        "maximum_residual_change_over_window": flatness,
        "residual_change_over_window": {},
        "level_factor": {},
        "worst": {},
        "cells_fact_checked": 0,
        "connected_share": {},
        "ons_level_to_energy_trends_ratio": {},
    }
    ratio_bounds = parameters.get("ons_level_to_energy_trends_ratio")
    for fuel, fuel_level in sorted(level_receipt["by_fuel"].items()):
        if fuel_level.get("basis") != LEVEL_BASIS_ONS_HOUSEHOLD_SPEND:
            continue
        if not isinstance(ratio_bounds, Mapping) or set(ratio_bounds) != {
            "minimum",
            "maximum",
        }:
            raise ValueError(
                f"{stage}: energy_rake declares no ons_level_to_energy_trends_ratio "
                "minimum and maximum for its ONS-spend levels."
            )
        lower = _finite_number(
            ratio_bounds["minimum"],
            label=f"{stage}.ons_level_to_energy_trends_ratio.minimum",
        )
        upper = _finite_number(
            ratio_bounds["maximum"],
            label=f"{stage}.ons_level_to_energy_trends_ratio.maximum",
        )
        ratio = float(fuel_level["total_kwh"]) / float(fuel_level["energy_trends_kwh"])
        details["ons_level_to_energy_trends_ratio"][fuel] = ratio
        if not lower <= ratio <= upper:
            failures.append(
                f"{stage}: {fuel}'s ONS-spend level is {ratio:.4f} of Energy Trends', "
                f"outside [{ratio_bounds['minimum']}, {ratio_bounds['maximum']}]: check "
                "the ONS class and vintage and the units."
            )
    if not isinstance(factors_block, Mapping) or not isinstance(level_block, Mapping):
        failures.append(f"{stage}: energy_rake receipt carries no level block.")
        factors_block, level_block = {}, {}

    def _close(observed: object, expected: float, rtol: float) -> bool:
        return isinstance(observed, int | float) and abs(
            float(observed) - expected
        ) <= rtol * max(1.0, abs(expected))

    for fuel in (ELECTRICITY_KWH, GAS_KWH):
        block = level_block.get(fuel)
        factor = factors_block.get(fuel)
        if not isinstance(block, Mapping) or not isinstance(factor, int | float):
            failures.append(f"{stage}: level block lacks {fuel}.")
            continue
        published_kwh = float(level[fuel])
        before = block.get("frame_kwh_before")
        if not _close(block.get("published_kwh"), published_kwh, 1e-9):
            failures.append(
                f"{stage}: {fuel} was levelled to {block.get('published_kwh')!r}, not "
                f"the declared published level {published_kwh}."
            )
        if not isinstance(before, int | float) or float(before) <= 0:
            failures.append(f"{stage}: {fuel} level block has no positive frame total.")
        elif not _close(factor, published_kwh / float(before), 1e-9) or not _close(
            block.get("factor"), float(factor), 1e-12
        ):
            failures.append(
                f"{stage}: {fuel} level factor {factor!r} is not the published total "
                f"over the frame total {published_kwh / float(before)}."
            )
        if not _close(block.get("frame_kwh_after"), published_kwh, 1e-6):
            failures.append(
                f"{stage}: {fuel} frame total after levelling is "
                f"{block.get('frame_kwh_after')!r}, not the published {published_kwh}."
            )
        factors[fuel] = float(factor)
        details["level_factor"][fuel] = float(factor)
    ceilings = declared_household_kwh_ceilings(declared)
    if ceilings is not None:
        # No household above its fuel's domestic ceiling, and the cap kept the
        # levelled total (microcosm#1164).
        ceiling_block = receipt.get("ceiling")
        if not isinstance(ceiling_block, Mapping):
            failures.append(
                f"{stage}: the stage declares household kWh ceilings but the "
                "energy_rake receipt carries no ceiling block."
            )
            ceiling_block = {}
        details["ceiling"] = {}
        for fuel, ceiling in ceilings.items():
            entry = ceiling_block.get(fuel)
            if not isinstance(entry, Mapping):
                if ceiling_block:
                    failures.append(f"{stage}: ceiling block lacks {fuel}.")
                continue
            if not _close(entry.get("ceiling_kwh"), ceiling, 1e-12):
                failures.append(
                    f"{stage}: {fuel} was capped at {entry.get('ceiling_kwh')!r}, "
                    f"not the declared {ceiling}."
                )
            if entry.get("feasible") is False:
                failures.append(
                    f"{stage}: no household was left below the {fuel} ceiling to "
                    "take what the capped households gave up."
                )
            if entry.get("households_above_after") != 0:
                failures.append(
                    f"{stage}: {fuel} leaves households above the declared "
                    f"ceiling of {ceiling} kWh."
                )
            if not _close(entry.get("frame_kwh_after"), float(level[fuel]), 1e-6):
                failures.append(
                    f"{stage}: {fuel} total after the cap is "
                    f"{entry.get('frame_kwh_after')!r}, not the published "
                    f"{float(level[fuel])}."
                )
            details["ceiling"][fuel] = {
                "ceiling_kwh": ceiling,
                "households_capped": entry.get("households_capped"),
                "capped_share_of_total": entry.get("capped_share_of_total"),
            }
    for margin in expected_margins:
        if margin not in declared_margins:
            failures.append(f"{stage}: margin {margin!r} was not raked.")
            continue
        block = fit.get(margin)
        if not isinstance(block, Mapping) or not isinstance(
            block.get("max_abs_relative_deviation"), Mapping
        ):
            failures.append(f"{stage}: fit carries no block for margin {margin!r}.")
            continue
        for key, cell in _mapping(
            block.get("cells"), label=f"{stage}.{margin}.cells"
        ).items():
            geography, _, category = str(key).partition(":")
            fact = published.get(margin, {}).get((geography, category))
            if fact is None:
                failures.append(
                    f"{stage}: {margin} cell {key!r} has no vendored NEED row."
                )
                continue
            for fuel in (ELECTRICITY_KWH, GAS_KWH):
                entry = _mapping(
                    _mapping(cell, label=f"{stage}.{key}").get(fuel),
                    label=f"{stage}.{key}.{fuel}",
                )
                if not _close(entry.get("shape_target"), float(fact[fuel]), 1e-6):
                    failures.append(
                        f"{stage}: {margin} cell {key!r} {fuel} was raked to "
                        f"{entry.get('shape_target')!r}, not the vendored NEED mean "
                        f"{fact[fuel]}."
                    )
                if fuel in factors and not _close(
                    entry.get("target"), float(fact[fuel]) * factors[fuel], 1e-9
                ):
                    failures.append(
                        f"{stage}: {margin} cell {key!r} {fuel} target "
                        f"{entry.get('target')!r} is not the NEED mean times the level "
                        f"factor {factors[fuel]}."
                    )
            details["cells_fact_checked"] = int(details["cells_fact_checked"]) + 1
        worst = block["max_abs_relative_deviation"]
        for fuel in (ELECTRICITY_KWH, GAS_KWH):
            value = _finite_number(worst.get(fuel), label=f"{stage}.{margin}.{fuel}")
            details["worst"][f"{margin}:{fuel}"] = value
            if value > tolerance:
                failures.append(
                    f"{stage}: {margin} {fuel} cell mean deviates {value:.4f} "
                    f"from its levelled NEED target, above the residual tolerance "
                    f"{tolerance}."
                )
    sweeps = receipt.get("sweep_residuals")
    if not isinstance(sweeps, Mapping):
        failures.append(f"{stage}: energy_rake receipt carries no sweep_residuals.")
        sweeps = {}
    for fuel in (ELECTRICITY_KWH, GAS_KWH):
        series = sweeps.get(fuel)
        if (
            not isinstance(series, list | tuple)
            or len(series) <= window
            or not all(
                isinstance(v, int | float) and math.isfinite(float(v)) for v in series
            )
        ):
            failures.append(
                f"{stage}: {fuel} sweep_residuals do not cover the "
                f"{window}-sweep convergence window."
            )
            continue
        # The window's range, not its endpoints: a rake oscillating with a
        # period that divides the window would score zero on its endpoints.
        tail = [float(v) for v in series[-1 - window :]]
        change = max(tail) - min(tail)
        details["residual_change_over_window"][fuel] = change
        if change > flatness:
            failures.append(
                f"{stage}: {fuel} residual ranged over {change:.4f} across the last "
                f"{window} of {len(series)} sweeps, above {flatness}: the rake was "
                "truncated, not converged."
            )
    zero_cells = receipt.get("zero_current_cells")
    if zero_cells:
        failures.append(
            f"{stage}: {len(zero_cells)} NEED cell(s) had a zero current mean and "
            "could not be raked."
        )
    # A cell started at its NEED mean because every household in it drew no
    # kWh stands only where the stage declares it (microcosm#1240).
    held_rule = declared_zero_kwh_cells_at_need_mean(declared)
    held = receipt.get("cells_held_at_need_mean")
    if held is None and held_rule is not None:
        failures.append(
            f"{stage}: the stage declares zero_kwh_cells_at_need_mean but the "
            "energy_rake receipt carries no cells_held_at_need_mean."
        )
    held_entries = list(held or ())
    for entry in held_entries:
        entry = _mapping(entry, label=f"{stage}.cells_held_at_need_mean")
        margin = str(entry.get("margin"))
        cell = str(entry.get("cell"))
        if cell.partition(":")[2] not in (held_rule or {}).get(margin, ()):
            failures.append(
                f"{stage}: {margin} cell {cell!r} was started at its NEED mean, "
                "which the stage does not declare."
            )
    # The count only: a held cell can be a small one, so the details (which
    # receipts may quote) never say which cell drew no kWh.
    details["cells_held_at_need_mean"] = len(held_entries)
    if declared.get("gas_connected") == GAS_CONNECTED_PUBLISHED_METER_SHARE:
        connection = receipt.get("gas_connection")
        if (
            not isinstance(connection, Mapping)
            or connection.get("rule") != GAS_CONNECTED_PUBLISHED_METER_SHARE
        ):
            failures.append(
                f"{stage}: gas connection was not imposed at the published meter share."
            )
        else:
            shares, _ = published_gas_connected_shares(declared)
            by_region = connection.get("by_region")
            by_region = by_region if isinstance(by_region, Mapping) else {}
            if not by_region:
                failures.append(f"{stage}: gas-connection receipt names no region.")
            unknown = sorted(set(by_region) - set(shares))
            if unknown:
                failures.append(
                    f"{stage}: gas-connection receipt names regions outside the "
                    f"crosswalk {unknown}."
                )
            # Every region the frame carried is in the receipt (the imposition
            # walks the frame's regions); each with a published share is checked.
            for region, entry in sorted(by_region.items()):
                target = shares.get(region)
                if target is None or not isinstance(entry, Mapping):
                    continue
                after = entry.get("share_after")
                shortfall = entry.get("shortfall") or 0.0
                if not isinstance(after, int | float):
                    failures.append(f"{stage}: {region} has no connected share.")
                    continue
                details["connected_share"][region] = {
                    "published": target,
                    "achieved": float(after),
                    "shortfall": float(shortfall),
                }
                if (
                    float(shortfall) <= 0
                    and abs(float(after) - target) > share_tolerance
                ):
                    failures.append(
                        f"{stage}: {region} gas-connected share {float(after):.4f} is "
                        f"not the published {target:.4f} (tolerance {share_tolerance})."
                    )
                # With a declared connect_rule the walk fills a region below
                # its share (microcosm#1164); a shortfall is waived only where
                # the region ran out of households to connect.
                if (
                    declared.get("connect_rule") is not None
                    and float(shortfall) > 0
                    and entry.get("candidates_exhausted") is not True
                ):
                    failures.append(
                        f"{stage}: {region} keeps a gas-connection shortfall of "
                        f"{float(shortfall):.4f} with households left to connect."
                    )
            if declared.get("connect_rule") is not None and (
                connection.get("connect_rule") != declared.get("connect_rule")
                or connection.get("connect_salt") != declared.get("connect_salt")
            ):
                failures.append(
                    f"{stage}: gas connection ran connect rule "
                    f"{connection.get('connect_rule')!r} with salt "
                    f"{connection.get('connect_salt')!r}, not the declared "
                    f"{declared.get('connect_rule')!r} and "
                    f"{declared.get('connect_salt')!r}."
                )
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _realization_target_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    check = "realization_target"
    receipt = _mapping(
        evidence.get("headcount_receipt"), label=f"{stage}.headcount_receipt"
    )
    max_deviation = _finite_number(
        parameters["maximum_abs_realization_deviation"],
        label=f"{stage}.maximum_abs_realization_deviation",
    )
    target = _finite_number(parameters["target"], label=f"{stage}.target")
    failures: list[str] = []
    observed_target = _finite_number(receipt.get("target"), label=f"{stage}.target")
    if observed_target != target:
        failures.append(f"{stage}: target {observed_target} != declared {target}.")
    deviation = abs(
        _finite_number(
            receipt.get("realization_deviation"),
            label=f"{stage}.realization_deviation",
        )
    )
    if deviation > max_deviation:
        failures.append(
            f"{stage}: realization_deviation {deviation} exceeds {max_deviation}."
        )
    if bool(receipt.get("cap_bound")) and not bool(parameters.get("allow_cap_bound")):
        failures.append(f"{stage}: cap_bound is true but not allowed.")
    details = {"target": target, "abs_realization_deviation": deviation}
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _nonnegative_count(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}.")
    return value


def _student_loan_plans_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Each plan's top-up walked to its SLC stock, or the reason it could not.

    The stage realises a plan's shortfall by a greedy identity-keyed walk
    (microcosm#1049), so the check is on what the walk controls: the realised
    top-up sits within the lightest skipped person's weight of the shortfall
    and the final England count within ``maximum_stock_relative_deviation``
    of the stock. A pool lighter than the shortfall must have been taken
    whole; its attainment is recorded, not refused, because the gap between
    the SLC liable stock and what the FRS carries is a data question the
    stage cannot close. A plan already at or above its stock must have been
    left as reported. Every receipt field is required and the receipt must be
    self-consistent, so a tampered or partial receipt fails closed.
    """

    check = "student_loan_plans"
    plans = _mapping(evidence.get("plans"), label=f"{stage}.plans")
    declared_stocks = _mapping(parameters["stocks"], label=f"{stage}.stocks")
    tolerance = _finite_number(
        parameters["maximum_stock_relative_deviation"],
        label=f"{stage}.maximum_stock_relative_deviation",
    )
    if tolerance < 0.0:
        raise ValueError(f"{stage}: maximum_stock_relative_deviation must be >= 0.")
    failures: list[str] = []
    by_plan: dict[str, dict[str, object]] = {}
    worst_gap = 0.0
    worst_deviation = 0.0
    for plan, declared_stock in declared_stocks.items():
        receipt = plans.get(str(plan))
        if not isinstance(receipt, Mapping):
            failures.append(f"{stage}: missing receipt for {plan}.")
            continue
        label = f"{stage}.{plan}"
        stock = _finite_number(receipt.get("stock"), label=f"{label}.stock")
        expected = _finite_number(declared_stock, label=f"{label}.declared_stock")
        if stock != expected:
            failures.append(f"{stage}: {plan} stock {stock} != declared {expected}.")
        shortfall = _finite_number(receipt.get("shortfall"), label=f"{label}.shortfall")
        eligible_mass = _finite_number(
            receipt.get("eligible_mass"), label=f"{label}.eligible_mass"
        )
        topped_up_mass = _finite_number(
            receipt.get("topped_up_mass"), label=f"{label}.topped_up_mass"
        )
        gap = _finite_number(
            receipt.get("realization_gap"), label=f"{label}.realization_gap"
        )
        reported = _finite_number(
            receipt.get("reported_england_count"),
            label=f"{label}.reported_england_count",
        )
        final = _finite_number(
            receipt.get("final_england_count"), label=f"{label}.final_england_count"
        )
        eligible_rows = _nonnegative_count(
            receipt.get("eligible_rows"), label=f"{label}.eligible_rows"
        )
        topped_up_rows = _nonnegative_count(
            receipt.get("topped_up_rows"), label=f"{label}.topped_up_rows"
        )
        skipped_rows = _nonnegative_count(
            receipt.get("rows_skipped_for_weight"),
            label=f"{label}.rows_skipped_for_weight",
        )
        exhausted = receipt.get("pool_exhausted")
        if not isinstance(exhausted, bool):
            raise ValueError(
                f"{label}.pool_exhausted must be a bool, got {exhausted!r}."
            )
        lightest = receipt.get("lightest_skipped_weight")
        if lightest is not None:
            lightest = _finite_number(
                lightest, label=f"{label}.lightest_skipped_weight"
            )
        if not math.isclose(
            gap, topped_up_mass - shortfall, rel_tol=1e-9, abs_tol=1e-6
        ):
            failures.append(
                f"{stage}: {plan} realization_gap {gap} is not topped_up_mass minus "
                f"shortfall ({topped_up_mass - shortfall})."
            )
        if not math.isclose(
            final, reported + topped_up_mass, rel_tol=1e-9, abs_tol=1e-6
        ):
            failures.append(
                f"{stage}: {plan} final_england_count {final} is not the reported "
                f"count plus the top-up ({reported + topped_up_mass})."
            )
        if final < 0.0:
            failures.append(f"{stage}: {plan} final_england_count is negative.")
        deviation = abs(final - stock) / stock if stock > 0.0 else abs(final - stock)
        if shortfall <= 0.0:
            regime = "reported_at_or_above_stock"
            if topped_up_rows != 0 or topped_up_mass != 0.0:
                failures.append(
                    f"{stage}: {plan} was topped up ({topped_up_rows} rows) with no "
                    "shortfall."
                )
        elif exhausted:
            regime = "pool_exhausted"
            if (
                skipped_rows != 0
                or topped_up_rows != eligible_rows
                or not math.isclose(
                    topped_up_mass, eligible_mass, rel_tol=1e-9, abs_tol=1e-6
                )
            ):
                failures.append(
                    f"{stage}: {plan} pool is receipted as exhausted but was not taken "
                    f"whole ({topped_up_rows} of {eligible_rows} rows, mass "
                    f"{topped_up_mass} of {eligible_mass})."
                )
        else:
            regime = "walked_to_stock"
            # With nobody skipped the walk can only have met the shortfall
            # exactly; otherwise the gap is bounded by the lightest skip.
            if skipped_rows == 0 or lightest is None:
                if skipped_rows != 0 or lightest is not None or gap != 0.0:
                    failures.append(
                        f"{stage}: {plan} walk reports a fit to the shortfall "
                        "without a skipped person to bound it."
                    )
            elif abs(gap) >= lightest:
                failures.append(
                    f"{stage}: {plan} realization_gap {gap} is not within the lightest "
                    f"skipped weight {lightest} of the shortfall."
                )
            if deviation > tolerance:
                failures.append(
                    f"{stage}: {plan} final England count {final} deviates "
                    f"{deviation:.4f} from the stock {stock}, above "
                    f"{tolerance}."
                )
        worst_gap = max(worst_gap, abs(gap))
        if regime == "walked_to_stock":
            worst_deviation = max(worst_deviation, deviation)
        by_plan[str(plan)] = {
            "regime": regime,
            "stock_attainment": final / stock if stock > 0.0 else None,
            "realization_gap": gap,
            "rows_skipped_for_weight": skipped_rows,
            "lightest_skipped_weight": lightest,
        }
    details = {
        "plans_checked": len(declared_stocks),
        "worst_abs_realization_gap": worst_gap,
        "worst_walked_stock_deviation": worst_deviation,
        "plans": by_plan,
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _cgt_incidence_mass_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    check = "cgt_incidence_mass"
    mass = _mapping(
        evidence.get("mass_by_clone_flag"), label=f"{stage}.mass_by_clone_flag"
    )
    original = _finite_number(mass.get("false"), label=f"{stage}.mass.false")
    clone = _finite_number(mass.get("true"), label=f"{stage}.mass.true")
    tolerance = _finite_number(
        parameters["maximum_relative_mass_imbalance"],
        label=f"{stage}.maximum_relative_mass_imbalance",
    )
    denominator = max(abs(original), 1.0)
    imbalance = abs(clone - original) / denominator
    effective_tolerance = max(tolerance, _FLOAT_RELATIVE_TOLERANCE)
    failures = []
    if original <= 0.0 or clone <= 0.0:
        failures.append(f"{stage}: clone and original mass must both be positive.")
    if imbalance > effective_tolerance:
        failures.append(
            f"{stage}: clone/original mass imbalance {imbalance} exceeds "
            f"effective tolerance {effective_tolerance} (the greater of "
            f"configured tolerance {tolerance} and floating-point comparison "
            f"tolerance {_FLOAT_RELATIVE_TOLERANCE})."
        )
    details = {
        "original_mass": original,
        "clone_mass": clone,
        "relative_imbalance": imbalance,
        "configured_relative_tolerance": tolerance,
        "floating_point_relative_tolerance": _FLOAT_RELATIVE_TOLERANCE,
        "effective_relative_tolerance": effective_tolerance,
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _spi_support_channel_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    check = "spi_support_channel"
    expected_share = _finite_number(
        parameters["spi_prior_mass_share"], label=f"{stage}.spi_prior_mass_share"
    )
    share = _finite_number(
        evidence.get("spi_prior_mass_share"), label=f"{stage}.spi_prior_mass_share"
    )
    failures = []
    tolerance = _finite_number(
        parameters.get("absolute_tolerance", 0.0), label=f"{stage}.absolute_tolerance"
    )
    if abs(share - expected_share) > tolerance:
        failures.append(
            f"{stage}: spi_prior_mass_share {share} != declared {expected_share}."
        )
    details = {
        "spi_prior_mass_share": share,
        "spi_households": evidence.get("spi_households"),
    }
    if "pension_age_spi_prior_mass_share" in parameters:
        # microcosm#1069 c6: the channel takes its own share of the strata of
        # households with a member at or over State Pension age.
        expected_pension_share = _finite_number(
            parameters["pension_age_spi_prior_mass_share"],
            label=f"{stage}.pension_age_spi_prior_mass_share",
        )
        pension_share = evidence.get("pension_age_spi_prior_mass_share")
        details["pension_age_spi_prior_mass_share"] = pension_share
        if pension_share is None:
            failures.append(
                f"{stage}: the receipt carries no pension_age_spi_prior_mass_share."
            )
        elif (
            abs(
                _finite_number(
                    pension_share, label=f"{stage}.pension_age_spi_prior_mass_share"
                )
                - expected_pension_share
            )
            > tolerance
        ):
            failures.append(
                f"{stage}: pension_age_spi_prior_mass_share {pension_share} != "
                f"declared {expected_pension_share}."
            )
    if evidence.get("household_weight_kind") != parameters.get("household_weight_kind"):
        failures.append(f"{stage}: household_weight_kind drifted.")
    if int(evidence.get("spi_households", 0)) < int(
        parameters["minimum_spi_households"]
    ):
        failures.append(f"{stage}: spi_households below declared minimum.")
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _child_benefit_take_up_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Claims meet HMRC's rates by child age and opt-outs its family share.

    The claimed share of eligible children is held overall against the
    published rates at the frame's own age mix, and at each single year of age
    with enough child rows to measure it; an age whose solved rate was clipped
    (reporters alone exceed the published rate, or every family claiming
    falls short of it) is reported, not held. A measured age is held to the
    larger of ``maximum_age_claim_rate_deviation`` and
    ``maximum_age_claim_rate_standard_errors`` standard errors of a share
    drawn at its published rate p over its n child rows,
    ``sqrt(p (1 - p) / n)``, since the stage's keyed draws move each age's
    realised rate by sampling noise that at an age with few child rows can
    exceed the fixed deviation; an age with many rows keeps the fixed
    deviation (María's ruling of 2026-11-10, microcosm#931). The band treats
    the age's child rows as independent draws at p, an approximation as
    ruled: siblings share their family's draw, reporters always claim and the
    realised rate is weighted. The opted-out share of claiming families is
    held to the published share, or may fall short of it only where the
    receipt shows the charged families exhausted (microcosm#1063).
    The SPI copies' redrawn reports (microcosm#1508) must leave FRS rows
    unchanged, rest every cell on the declared number of FRS source
    households, and give the copy families a weighted reporting share within
    the tolerance of their cells' FRS rates.

    An age's child rows, for the floor ``minimum_age_child_rows`` and for the
    band's n alike, are the receipt's ``eligible_child_rows``, which the stage
    counts among geographic clone 0's rows (microcosm#931): the rows a
    one-clone frame has, so the gate measures the same ages, each against the
    same band, at every clone count. The realised rate is taken over every
    clone, each drawing on its own keys, so a band read on one clone's rows is
    no narrower than the noise of a rate realised over several clones.
    """

    check = "child_benefit_take_up"
    overall_tolerance = _finite_number(
        parameters["maximum_claim_rate_deviation"],
        label=f"{stage}.maximum_claim_rate_deviation",
    )
    age_tolerance = _finite_number(
        parameters["maximum_age_claim_rate_deviation"],
        label=f"{stage}.maximum_age_claim_rate_deviation",
    )
    age_standard_errors = _finite_number(
        parameters["maximum_age_claim_rate_standard_errors"],
        label=f"{stage}.maximum_age_claim_rate_standard_errors",
    )
    if age_standard_errors <= 0.0:
        raise ValueError(
            f"{stage}.maximum_age_claim_rate_standard_errors must be positive, "
            f"got {age_standard_errors:g}."
        )
    minimum_age_rows = int(parameters["minimum_age_child_rows"])
    opt_out_tolerance = _finite_number(
        parameters["maximum_opt_out_share_deviation"],
        label=f"{stage}.maximum_opt_out_share_deviation",
    )
    minimum_families = int(parameters["minimum_eligible_family_units"])
    copy_tolerance = _finite_number(
        parameters["maximum_copy_report_rate_deviation"],
        label=f"{stage}.maximum_copy_report_rate_deviation",
    )
    failures: list[str] = []
    claims = _mapping(evidence.get("claims"), label=f"{stage}.claims")
    opt_outs = _mapping(evidence.get("opt_outs"), label=f"{stage}.opt_outs")
    families = int(claims.get("eligible_family_units", 0))
    details: dict[str, object] = {"eligible_family_units": families}
    copy_reports = evidence.get("copy_reports")
    if not isinstance(copy_reports, Mapping):
        failures.append(f"{stage}: the receipt carries no SPI copy reports.")
    else:
        failures.extend(
            _child_benefit_copy_report_failures(
                stage, copy_reports, tolerance=copy_tolerance, details=details
            )
        )
    target = claims.get("target_rate")
    realized = claims.get("realized_rate")
    if families < minimum_families or target is None or realized is None:
        failures.append(f"{stage}: the receipt has {families} eligible families.")
    else:
        target = _finite_number(target, label=f"{stage}.claims.target_rate")
        realized = _finite_number(realized, label=f"{stage}.claims.realized_rate")
        details["claim_rate"] = {"target": target, "realized": realized}
        if abs(realized - target) > overall_tolerance:
            failures.append(
                f"{stage}: {realized:.4f} of eligible children are claimed for "
                f"against {target:.4f} at the published rates by age (tolerance "
                f"{overall_tolerance})."
            )
    ages = claims.get("ages")
    if not isinstance(ages, list) or not ages:
        failures.append(f"{stage}: the receipt carries no claim rates by age.")
        ages = []
    worst: tuple[float, int] | None = None
    clipped: list[int] = []
    measured = 0
    above_floor = 0
    for row in ages:
        row = _mapping(row, label=f"{stage}.claims.ages[]")
        age = int(row.get("age", -1))
        if row.get("clipped") is True:
            clipped.append(age)
            continue
        rows = int(row.get("eligible_child_rows", 0))
        if rows < minimum_age_rows:
            continue
        published = _finite_number(
            row.get("published_rate"), label=f"{stage}.age {age}.published_rate"
        )
        achieved = _finite_number(
            row.get("realized_rate"), label=f"{stage}.age {age}.realized_rate"
        )
        measured += 1
        # The age's own sampling noise where it exceeds the floor. At a
        # published rate of 0 or 1 the binomial term is 0, and a rate outside
        # [0, 1] or an age without rows has none, so the floor holds.
        tolerance = age_tolerance
        if rows > 0 and 0.0 <= published <= 1.0:
            tolerance = max(
                age_tolerance,
                age_standard_errors * math.sqrt(published * (1.0 - published) / rows),
            )
        if tolerance > age_tolerance:
            above_floor += 1
        deviation = abs(achieved - published)
        if worst is None or deviation > worst[0]:
            worst = (deviation, age)
        if deviation > tolerance:
            failures.append(
                f"{stage}: at age {age} {achieved:.4f} of eligible children are "
                f"claimed for against the published {published:.4f} (tolerance "
                f"{tolerance:.4f}: the larger of {age_tolerance} and "
                f"{age_standard_errors:g} standard errors of a share at the "
                "published rate over that age's child rows)."
            )
    details["ages_measured"] = measured
    details["ages_tolerance_above_floor"] = above_floor
    details["clipped_ages"] = clipped
    if worst is not None:
        details["largest_age_deviation"] = {"age": worst[1], "deviation": worst[0]}

    share = opt_outs.get("realized_share")
    target_share = _finite_number(
        opt_outs.get("target_share"), label=f"{stage}.opt_outs.target_share"
    )
    exhausted = opt_outs.get("pool_exhausted") is True
    if share is None:
        failures.append(f"{stage}: the receipt carries no opted-out share.")
    else:
        share = _finite_number(share, label=f"{stage}.opt_outs.realized_share")
        details["opt_out_share"] = {
            "target": target_share,
            "realized": share,
            "pool_exhausted": exhausted,
        }
        if share > target_share + opt_out_tolerance or (
            not exhausted and share < target_share - opt_out_tolerance
        ):
            failures.append(
                f"{stage}: {share:.4f} of claiming families opted out against "
                f"the published {target_share:.4f} (tolerance {opt_out_tolerance}, "
                f"charged families exhausted: {exhausted})."
            )
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _child_benefit_copy_report_failures(
    stage: str,
    receipt: Mapping[str, object],
    *,
    tolerance: float,
    details: dict[str, object],
) -> list[str]:
    failures: list[str] = []
    if receipt.get("frs_rows_unchanged") is not True:
        failures.append(f"{stage}: the copy report redraw did not keep FRS rows.")
    minimum = int(receipt.get("minimum_source_households", 0))
    cells = receipt.get("cells")
    if minimum < 1 or not isinstance(cells, list) or not cells:
        failures.append(f"{stage}: the copy report receipt carries no cells.")
        cells = []
    if receipt.get("counted_among") != UK_COUNTED_AMONG_CLONE_ZERO:
        failures.append(
            f"{stage}: the copy report does not count its units among geographic "
            "clone 0's."
        )
    short = 0
    for row in cells:
        row = _mapping(row, label=f"{stage}.copy_reports.cells[]")
        # The receipt prints a cell's support as a band (microcosm#1815): the
        # cell is short unless the lowest count its band stands for meets the
        # minimum.
        support = row.get("frs_source_households")
        if (
            support is None
            or isinstance(support, bool)
            or (isinstance(support, str) and support not in _SUPPORT_BAND_BOUNDS)
            or _count_bounds(support)[0] < minimum
        ):
            short += 1
    if short:
        failures.append(
            f"{stage}: {short} copy report cell(s) rest on fewer than {minimum} FRS "
            "source households."
        )
    expected = receipt.get("copy_rate_expected")
    realized = receipt.get("copy_rate_after")
    summary: dict[str, object] = {"cells": len(cells), "short_cells": short}
    if expected is not None or realized is not None:
        expected = _finite_number(expected, label=f"{stage}.copy_rate_expected")
        realized = _finite_number(realized, label=f"{stage}.copy_rate_after")
        summary.update({"expected": expected, "realized": realized})
        if abs(realized - expected) > tolerance:
            failures.append(
                f"{stage}: {realized:.4f} of SPI copy families report Child Benefit "
                f"against {expected:.4f} at their cells' FRS rates (tolerance "
                f"{tolerance})."
            )
    details["copy_reports"] = summary
    return failures


def _take_up_signal_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The stage's drawn take-up flags near their contract targets.

    María's ruling of 2026-10-29 (microcosm#1095): the flags the terminal
    ``uk_take_up_signal`` gate measures at the calibrated weights are checked
    where they are drawn too, at the stage's weights before calibration, so a
    draw defect fails at its stage apart from calibration's drift. The receipt
    must carry exactly the declared ``outputs``; each must vary, sit within the
    declared share deviation of its target (the under-2 usage row within its
    own bound) and, for the nested universal hours, have no benefit unit that
    claims the extended hours without them. A share or target the receipt
    withholds, its population resting on one or two source households, cannot
    be measured here: it is flagged, never failed (María's ruling of
    2026-10-26), and the terminal gate still measures it at the calibrated
    weights.
    """

    check = "take_up_signal"
    bound = _finite_number(
        parameters["maximum_share_deviation"],
        label=f"{stage}.maximum_share_deviation",
    )
    under_two = parameters.get("under_two_usage_maximum_share_deviation")
    under_two_bound = (
        bound
        if under_two is None
        else _finite_number(
            under_two, label=f"{stage}.under_two_usage_maximum_share_deviation"
        )
    )
    declared = parameters.get("outputs")
    if not isinstance(declared, list | tuple) or not declared:
        raise ValueError(f"{stage}.outputs must list the stage's take-up flags.")
    expected = [str(output) for output in declared]
    failures: list[str] = []
    details: dict[str, object] = {}
    withheld: list[str] = []
    receipt = _mapping(evidence.get("take_up_signal"), label=f"{stage}.take_up_signal")
    rows = receipt.get("flags")
    if not isinstance(rows, list):
        failures.append(f"{stage}: the receipt carries no take-up flags.")
        rows = []
    by_output: dict[str, Mapping[str, object]] = {}
    for row in rows:
        row = _mapping(row, label=f"{stage}.take_up_signal.flags[]")
        by_output[str(row.get("output"))] = row
    missing = sorted(set(expected) - set(by_output))
    undeclared = sorted(set(by_output) - set(expected))
    if missing:
        failures.append(f"{stage}: the receipt omits the declared flags {missing}.")
    if undeclared:
        failures.append(f"{stage}: the receipt carries undeclared flags {undeclared}.")
    for output in expected:
        row = by_output.get(output)
        if row is None:
            continue
        if "unmeasured" in row:
            failures.append(f"{stage}: {output}: {row['unmeasured']}")
            continue
        nested = row.get("extended_without_universal_units")
        if nested is not None and nested != 0:
            failures.append(
                f"{stage}: {output}: benefit units of {nested} source "
                "household(s) claim the extended hours without the universal hours."
            )
        share = row.get("weighted_share")
        target = row.get("target")
        if UK_WITHHELD in (share, target):
            withheld.append(output)
            continue
        if not isinstance(share, int | float) or not isinstance(target, int | float):
            failures.append(
                f"{stage}: {output}'s share or target is not a measured share "
                f"({share!r}, {target!r})."
            )
            continue
        share = _finite_number(share, label=f"{stage}.{output}.weighted_share")
        target = _finite_number(target, label=f"{stage}.{output}.target")
        limit = under_two_bound if row.get("under_two_usage") is True else bound
        deviation = abs(share - target)
        details[output] = {
            "weighted_share": share,
            "target": target,
            "absolute_deviation": deviation,
            "maximum_share_deviation": limit,
        }
        if int(row.get("distinct_values", 0)) < 2:
            failures.append(
                f"{stage}: {output} is constant; a stochastic take-up draw must "
                "not collapse to a universal default."
            )
        if deviation > limit:
            failures.append(
                f"{stage}: {output}'s weighted share {share:.4f} differs from its "
                f"contract target {target:.4f} by more than {limit}."
            )
    details["flags_withheld_unchecked"] = withheld
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


#: The structural counts the annual income receipt records, banded by
#: ``receipt_counts.extreme_count`` with zero exact; each must be zero.
_ANNUAL_INCOME_STRUCTURAL_ZEROS = (
    "full_year_rows_not_whole",
    "rows_outside_share_bounds",
    "rows_negative_other_spells",
)


def _frs_annual_income_spells_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The annual income descriptors keep their invariants and plausible sizes.

    Every share lies in [0, 1], no other-spell amount is negative and every
    full-year earner keeps the whole year, exactly. The usual-to-DV pay ratio
    the stage measures lies in its bounds, and so does the ratio of annual to
    current employee earners: the survey's spells can add part-year earners
    but cannot remove a current one. Where the receipt measures it, at least
    the declared share of the pay outside the current job is observed rather
    than drawn from a donor. A ratio or share carried by fewer than three
    households, which the receipt prints "<3", is flagged unmeasured, never
    failed: a small-cell rule never stops a build (María's ruling of
    2026-10-26). So is a pay concept ratio on fewer than ten households, which
    the stage holds to its bounds as noise
    (``frs_annual_income.PAY_CONCEPT_RATIO_MINIMUM_SUPPORT``).
    """

    from microcosm.build.uk_runtime.frs_annual_income import (
        PAY_CONCEPT_RATIO_MINIMUM_SUPPORT,
    )

    check = "frs_annual_income_spells"
    failures: list[str] = []
    for key in _ANNUAL_INCOME_STRUCTURAL_ZEROS:
        value = evidence.get(key)
        if value != 0:
            failures.append(f"{stage}: {key} is {value!r}, not 0.")
    details: dict[str, object] = {}
    for key, bounds_key in (
        ("pay_concept_ratio", "pay_concept_ratio_bounds"),
        ("annual_over_current_earners", "annual_over_current_earners_bounds"),
    ):
        bounds = parameters[bounds_key]
        if not isinstance(bounds, list | tuple) or len(bounds) != 2:
            raise ValueError(f"{stage}.{bounds_key} must be a [lower, upper] pair.")
        lower = _finite_number(bounds[0], label=f"{stage}.{bounds_key}[0]")
        upper = _finite_number(bounds[1], label=f"{stage}.{bounds_key}[1]")
        value = evidence.get(key)
        details[key] = value
        support = evidence.get("pay_concept_ratio_support")
        held = (
            key == "pay_concept_ratio"
            and support is not None
            and _count_bounds(support)[1] < PAY_CONCEPT_RATIO_MINIMUM_SUPPORT
        )
        if (
            key == "pay_concept_ratio"
            and evidence.get("pay_concept_ratio_held") is True
        ):
            # The stage moved the ratio onto a bound: the value printed is that
            # bound, not a measurement.
            details["pay_concept_ratio_held_to_bounds"] = True
        if value == UK_WITHHELD or held:
            details[f"{key}_measured"] = False
        elif isinstance(value, bool) or not isinstance(value, int | float):
            failures.append(f"{stage}: {key} is {value!r}, not a measured ratio.")
        elif not lower <= float(value) <= upper:
            failures.append(
                f"{stage}: {key} {float(value):.4f} lies outside [{lower}, {upper}]."
            )
    minimum = _finite_number(
        parameters["minimum_observed_pay_share"],
        label=f"{stage}.minimum_observed_pay_share",
    )
    observed = evidence.get("other_spells_pay_observed_share")
    details["other_spells_pay_observed_share"] = observed
    if observed == UK_WITHHELD:
        details["observed_pay_share_measured"] = False
    elif isinstance(observed, bool) or not isinstance(observed, int | float):
        failures.append(f"{stage}: other_spells_pay_observed_share is {observed!r}.")
    elif float(observed) < minimum:
        failures.append(
            f"{stage}: only {float(observed):.4f} of the pay outside the current "
            f"job is observed, below {minimum}."
        )
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _pension_credit_take_up_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Each component band realizes its DWP take-up rate (microcosm#1069 R9).

    A band whose reporters alone exceed the rate realizes their share instead;
    the receipt flags it and the gate requires the realized share to be at
    least the rate there. DWP's rates cover Great Britain, so each band is
    measured there, and a receipt measured over any other scope fails
    (uk-data#510).

    The receipt counts each band's entitled units in distinct source
    households among geographic clone 0's units and prints the count rounded
    or as a band (microcosm#1815), so the floor is held on the lowest count
    the printed one stands for. A receipt that counts another way fails, and
    so does a band whose realized take-up the receipt withholds.
    """

    check = "pension_credit_take_up"
    tolerance = _finite_number(
        parameters["maximum_take_up_deviation"],
        label=f"{stage}.maximum_take_up_deviation",
    )
    minimum_units = int(parameters["minimum_entitled_units"])
    bands = evidence.get("bands")
    failures: list[str] = []
    details: dict[str, object] = {}
    if not isinstance(bands, list) or not bands:
        failures.append(f"{stage}: the receipt carries no take-up bands.")
        bands = []
    if evidence.get("counted_among") != UK_COUNTED_AMONG_CLONE_ZERO:
        failures.append(
            f"{stage}: the receipt does not count its units among geographic clone 0's."
        )
    for band in bands:
        band = _mapping(band, label=f"{stage}.bands[]")
        name = str(band.get("band"))
        rate = _finite_number(band.get("rate"), label=f"{stage}.{name}.rate")
        units = band.get("entitled_units", 0)
        lowest_units, _ = _count_bounds(units)
        realized = band.get("realized_take_up")
        scope = band.get("scope")
        details[name] = {
            "rate": rate,
            "realized_take_up": realized,
            "units": units,
            "scope": scope,
        }
        if scope != "great_britain":
            failures.append(
                f"{stage}: band {name} is measured over {scope!r}, not Great Britain."
            )
            continue
        if lowest_units < minimum_units or realized in (None, UK_WITHHELD):
            failures.append(f"{stage}: band {name} has {units} entitled units.")
            continue
        realized = _finite_number(realized, label=f"{stage}.{name}.realized_take_up")
        if band.get("reporters_exceed_rate") is True:
            if realized + 1e-12 < rate:
                failures.append(
                    f"{stage}: band {name} reporters exceed the rate but realize "
                    f"{realized:.4f} < {rate:.4f}."
                )
        elif abs(realized - rate) > tolerance:
            failures.append(
                f"{stage}: band {name} realizes take-up {realized:.4f} against the "
                f"rate {rate:.4f} (tolerance {tolerance})."
            )
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _spi_benefit_coherence_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """SPI-channel benefit reports and take-up are coherent (microcosm#1095).

    Structural zeros only: no SPI row keeps a zeroed report, every restored
    report equals the FRS twin's, every contributory report equals the twin's
    within the permitted-work limit and is nil above it, no person's
    ``receives_benefits_in_own_right`` disagrees with their own reports, base
    rows are unchanged, every SPI unit with a Universal Credit reporter claims,
    and no SPI unit outside the Universal Credit age population claims without
    reporting.
    """

    check = "spi_benefit_coherence"
    failures: list[str] = []
    zeroed = _mapping(evidence.get("zeroed"), label=f"{stage}.zeroed")
    restored = _mapping(evidence.get("restored"), label=f"{stage}.restored")
    within_limit = _mapping(
        evidence.get("restored_within_earnings_limit"),
        label=f"{stage}.restored_within_earnings_limit",
    )
    own_right = _mapping(
        evidence.get("benefits_in_own_right"), label=f"{stage}.benefits_in_own_right"
    )
    take_up = _mapping(
        evidence.get("universal_credit_take_up"),
        label=f"{stage}.universal_credit_take_up",
    )
    for column in parameters["zeroed_columns"]:
        receipt = zeroed.get(column)
        if not isinstance(receipt, Mapping):
            failures.append(f"{stage}: the receipt does not record zeroing {column}.")
        elif int(receipt.get("rows_reporting_after", -1)) != 0:
            failures.append(f"{stage}: SPI rows still report {column}.")
    for column in parameters["restored_columns"]:
        receipt = restored.get(column)
        if not isinstance(receipt, Mapping):
            failures.append(f"{stage}: the receipt does not record restoring {column}.")
        elif int(receipt.get("rows_differing_from_twin_after", -1)) != 0:
            failures.append(f"{stage}: SPI {column} differs from the FRS twin.")
    for column in parameters["restored_within_earnings_limit_columns"]:
        receipt = within_limit.get(column)
        if not isinstance(receipt, Mapping):
            failures.append(
                f"{stage}: the receipt does not record restoring {column} within "
                "the permitted-work limit."
            )
        elif int(receipt.get("rows_breaking_rule_after", -1)) != 0:
            failures.append(
                f"{stage}: SPI {column} is not the FRS twin's within the "
                "permitted-work limit and nil above it."
            )
    if int(own_right.get("mismatches_after", -1)) != 0:
        failures.append(
            f"{stage}: receives_benefits_in_own_right disagrees with own reports."
        )
    if evidence.get("base_rows_unchanged") is not True:
        failures.append(f"{stage}: base rows are not recorded as unchanged.")
    for key, label in (
        ("reporters_not_claiming", "SPI Universal Credit reporters not claiming"),
        (
            "outside_population_non_reporters_claiming",
            "SPI units outside the Universal Credit population claiming",
        ),
    ):
        if int(take_up.get(key, -1)) != 0:
            failures.append(f"{stage}: {label}: {take_up.get(key)}.")
    details = {
        "zeroed": {
            column: _mapping(zeroed.get(column, {}), label=f"{stage}.zeroed").get(
                "rows_reporting_before"
            )
            for column in parameters["zeroed_columns"]
        },
        "spi_claiming_before": take_up.get("spi_claiming_before"),
        "spi_claiming_after": take_up.get("spi_claiming_after"),
        "own_right_changed": own_right.get("spi_rows_changed"),
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _uc_take_up_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Each family type's reachable pools realize DWP's caseload (microcosm#1334).

    Every reporter claims and no unit outside the draw changes. Over a family
    type's pools whose target the draw can reach, the realized Great Britain
    caseload is within ``maximum_reachable_pool_deviation`` of DWP's count, and
    the family type's whole caseload is no further from DWP's than before the
    redraw, give or take ``maximum_caseload_deviation`` of DWP's count. The two
    are separate, so that widening the second for what a stage before the
    redraw does to the caseload leaves the first as tight as the draw achieves.
    A family type whose
    caseload rests on fewer than three sources, which the receipt prints "<3",
    is flagged unchecked, never failed: a small-cell rule never stops a build
    (María's ruling of 2026-10-26).
    """

    check = "uc_take_up"
    tolerance = _finite_number(
        parameters["maximum_caseload_deviation"],
        label=f"{stage}.maximum_caseload_deviation",
    )
    pool_tolerance = _finite_number(
        parameters["maximum_reachable_pool_deviation"],
        label=f"{stage}.maximum_reachable_pool_deviation",
    )
    failures: list[str] = []
    details: dict[str, object] = {}
    for key in ("reporters_not_claiming", "changed_outside_draw"):
        value = evidence.get(key)
        details[key] = value
        if value != 0:
            failures.append(f"{stage}: {key} is {value!r}, not 0.")
    families = evidence.get("families")
    if not isinstance(families, Mapping) or not families:
        failures.append(f"{stage}: the receipt carries no family types.")
        families = {}
    unchecked: list[str] = []
    for name, family in families.items():
        family = _mapping(family, label=f"{stage}.families.{name}")
        values = {
            key: family.get(key)
            for key in (
                "dwp_caseload",
                "caseload_before",
                "caseload_after",
                "reachable_pools_dwp_caseload",
                "reachable_pools_caseload_after",
            )
        }
        details[str(name)] = values
        if any(value == UK_WITHHELD for value in values.values()):
            unchecked.append(str(name))
            continue
        if any(not isinstance(value, int | float) for value in values.values()):
            failures.append(f"{stage}: family type {name} carries no caseload.")
            continue
        dwp = _finite_number(values["dwp_caseload"], label=f"{stage}.{name}.dwp")
        before = _finite_number(values["caseload_before"], label=f"{stage}.{name}")
        after = _finite_number(values["caseload_after"], label=f"{stage}.{name}")
        target = _finite_number(
            values["reachable_pools_dwp_caseload"], label=f"{stage}.{name}"
        )
        realized = _finite_number(
            values["reachable_pools_caseload_after"], label=f"{stage}.{name}"
        )
        if target > 0.0 and abs(realized - target) > pool_tolerance * target:
            failures.append(
                f"{stage}: family type {name} realizes {realized:,.0f} against "
                f"DWP's {target:,.0f} over its reachable pools (tolerance "
                f"{pool_tolerance})."
            )
        if abs(after - dwp) > abs(before - dwp) + tolerance * dwp:
            failures.append(
                f"{stage}: family type {name} moves from {before:,.0f} to "
                f"{after:,.0f}, further from DWP's {dwp:,.0f}."
            )
    details["family_types_unchecked_small_cells"] = unchecked
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _spi_income_spine_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    check = "spi_income_spine"
    identity = _mapping(
        evidence.get("post_draw_identity"), label=f"{stage}.post_draw_identity"
    )
    prior = _mapping(evidence.get("spi_prior"), label=f"{stage}.spi_prior")
    targets = _mapping(evidence.get("targets"), label=f"{stage}.targets")
    failures: list[str] = []
    if identity.get("exact") is not True:
        failures.append(f"{stage}: post_draw_identity.exact is not true.")
    if int(identity.get("rows_checked", 0)) < int(parameters["minimum_identity_rows"]):
        failures.append(f"{stage}: post_draw_identity checked too few rows.")
    expected_share = _finite_number(
        parameters["spi_prior_mass_share"], label=f"{stage}.spi_prior_mass_share"
    )
    share = _finite_number(
        prior.get("mass_share"), label=f"{stage}.spi_prior.mass_share"
    )
    if abs(share - expected_share) > _finite_number(
        parameters.get("absolute_tolerance", 0.0), label=f"{stage}.absolute_tolerance"
    ):
        failures.append(
            f"{stage}: spi prior mass share {share} != declared {expected_share}."
        )
    if int(targets.get("count", 0)) < int(parameters["minimum_target_count"]):
        failures.append(f"{stage}: target count below declared minimum.")
    details = {
        "identity_rows": identity.get("rows_checked"),
        "target_count": targets.get("count"),
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _spi_hourly_pay_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Drawn SPI employees are paid at least their floor (uk-data#629).

    The employment pay floor lifts each eligible drawn employee's pay to its
    twin's hours at the lower of the minimum wage for its age and the twin's
    own hourly pay, so none may stay below its floor; and after the floor the
    drawn employees' weighted share below the minimum wage for their age may
    exceed the FRS employees' own share by at most the declared margin. A
    share the receipt withholds (one or two source households on a side)
    is not judged, and the details give only the verdicts, not the shares.
    """

    check = "spi_hourly_pay"
    floor = evidence.get("employment_pay_floor")
    if not isinstance(floor, Mapping):
        return _fail(
            stage, check, [f"{stage}: the receipt carries no employment pay floor."], {}
        )
    hourly = _mapping(
        floor.get("hourly_pay_check"),
        label=f"{stage}.employment_pay_floor.hourly_pay_check",
    )
    margin = _finite_number(
        parameters["maximum_share_above_frs"], label=f"{stage}.maximum_share_above_frs"
    )
    failures: list[str] = []
    below_floor = hourly.get("eligible_rows_below_their_floor_after")
    if below_floor != 0:
        failures.append(
            f"{stage}: eligible drawn employees remain below their pay floor "
            f"({below_floor})."
        )
    drawn = _mapping(
        hourly.get("spi_drawn_employees"),
        label=f"{stage}.hourly_pay_check.spi_drawn_employees",
    )
    reference = _mapping(
        hourly.get("frs_employees"), label=f"{stage}.hourly_pay_check.frs_employees"
    )
    after = drawn.get("below_minimum_wage_share_after")
    frs_share = reference.get("below_minimum_wage_share")
    judged = all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in (after, frs_share)
    )
    within = None
    if judged:
        after_share = _finite_number(
            after, label=f"{stage}.below_minimum_wage_share_after"
        )
        reference_share = _finite_number(
            frs_share, label=f"{stage}.frs_employees.below_minimum_wage_share"
        )
        # A share at exactly the margin passes, whatever the float rounding.
        within = after_share - reference_share <= margin + 1e-12
        if not within:
            failures.append(
                f"{stage}: after the floor, drawn employees sit below the minimum "
                f"wage more often than FRS employees, beyond the margin {margin}."
            )
    details = {
        "eligible_rows_below_their_floor_after": below_floor,
        "share_judged": judged,
        "share_within_margin": within,
    }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


def _source_signal_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    check = "source_signal"
    rows = _mapping(
        evidence.get("source_signal_rows"), label=f"{stage}.source_signal_rows"
    )
    allowed_zero = {
        str(column) for column in parameters.get("structural_zero_columns", ())
    }
    reported_zero = {
        str(column) for column in evidence.get("structural_zero_columns", ())
    }
    minimum = int(parameters["minimum_signal_rows"])
    failures: list[str] = []
    if reported_zero - allowed_zero:
        failures.append(
            f"{stage}: unreviewed structural zero columns {sorted(reported_zero - allowed_zero)}."
        )
    for column, value in rows.items():
        if str(column) in allowed_zero:
            continue
        if int(value) < minimum:
            failures.append(
                f"{stage}: {column} has {value} source-signal row(s), below {minimum}."
            )
    details = {
        "columns_checked": len(rows),
        "structural_zero_columns": sorted(reported_zero),
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _age_tail_targets_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    check = "age_tail_targets"
    achieved = _mapping(
        evidence.get("achieved_weighted"), label=f"{stage}.achieved_weighted"
    )
    targets = _mapping(
        evidence.get("band_populations"), label=f"{stage}.band_populations"
    )
    max_relative = _finite_number(
        parameters["maximum_relative_deviation"],
        label=f"{stage}.maximum_relative_deviation",
    )
    failures: list[str] = []
    worst = 0.0
    for key, target_value in targets.items():
        if ":" not in str(key):
            continue
        gender, band = str(key).split(":", 1)
        gender_rows = achieved.get(gender)
        if not isinstance(gender_rows, Mapping) or band not in gender_rows:
            failures.append(f"{stage}: missing achieved band {key}.")
            continue
        target = _finite_number(target_value, label=f"{stage}.{key}.target")
        value = _finite_number(gender_rows[band], label=f"{stage}.{key}.achieved")
        relative = abs(value - target) / max(abs(target), 1.0)
        worst = max(worst, relative)
        if relative > max_relative:
            failures.append(
                f"{stage}: {key} relative deviation {relative} exceeds {max_relative}."
            )
    details = {"bands_checked": len(targets), "worst_relative_deviation": worst}
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _cgt_support_split_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The support split conserved mass, capped every copy and met its rule.

    Exhaustion is a recorded regime, not a failure (microcosm#1045): a column
    whose pool is lighter than its support mass selects the whole pool and
    says so. The split assigns no value, so nothing distributional is held.
    The split counts copies on the receipt's geographic clone count ``K``
    times each household's weight (microcosm#931), so both weight checks
    compare ``K`` times the receipted weight with the maximum: every copy
    weighs at most the maximum over ``K``. At ``K = 1`` the checks and their
    messages are unchanged.
    """

    check = "cgt_support_split"
    clone_split_factor = _finite_number(
        parameters["clone_split_factor"], label=f"{stage}.clone_split_factor"
    )
    headroom = _finite_number(parameters["headroom"], label=f"{stage}.headroom")
    maximum_copy_weight = _finite_number(
        parameters["maximum_copy_weight"], label=f"{stage}.maximum_copy_weight"
    )
    tolerance = _finite_number(
        parameters["maximum_relative_mass_deviation"],
        label=f"{stage}.maximum_relative_mass_deviation",
    )
    effective_tolerance = max(tolerance, _FLOAT_RELATIVE_TOLERANCE)
    failures: list[str] = []

    declared = _mapping(evidence.get("parameters"), label=f"{stage}.parameters")
    for key, expected in (
        ("clone_split_factor", clone_split_factor),
        ("headroom", headroom),
        ("maximum_copy_weight", maximum_copy_weight),
    ):
        value = _finite_number(declared.get(key), label=f"{stage}.parameters.{key}")
        if value != expected:
            failures.append(
                f"{stage}: receipt {key} {value} differs from the gate's {expected}."
            )
    clone_count = declared.get("clone_count")
    if (
        not isinstance(clone_count, int)
        or isinstance(clone_count, bool)
        or clone_count < 1
    ):
        raise ValueError(f"{stage}.parameters.clone_count must be a positive integer.")
    over_clones = (
        ""
        if clone_count == 1
        else f" divided by the geographic clone count {clone_count}"
    )

    mass = _mapping(evidence.get("mass"), label=f"{stage}.mass")
    old_total = _finite_number(mass.get("old_total"), label=f"{stage}.mass.old_total")
    new_total = _finite_number(mass.get("new_total"), label=f"{stage}.mass.new_total")
    if old_total <= 0.0 or new_total <= 0.0:
        failures.append(f"{stage}: household mass must be positive before and after.")
    deviation = abs(new_total - old_total) / max(abs(old_total), 1.0)
    if deviation > effective_tolerance:
        failures.append(
            f"{stage}: household mass deviation {deviation} exceeds the effective "
            f"tolerance {effective_tolerance}."
        )

    rows = evidence.get("bands")
    if not isinstance(rows, list | tuple):
        raise ValueError(f"{stage}.bands must be a list.")
    exhausted: list[float] = []
    sums = {
        "support_mass": 0.0,
        "selected_mass": 0.0,
        "households_selected": 0,
        "copies_created": 0,
    }
    heaviest_copy = 0.0
    for row in rows:
        if not isinstance(row, Mapping):
            failures.append(f"{stage}: band row is not an object.")
            continue
        lower = _finite_number(
            row.get("income_lower_bound"), label=f"{stage}.income_lower_bound"
        )
        published = _finite_number(
            row.get("published_top_band_taxpayers"),
            label=f"{stage}.published_top_band_taxpayers",
        )
        support = _finite_number(row.get("support_mass"), label=f"{stage}.support_mass")
        selected = _finite_number(
            row.get("selected_mass"), label=f"{stage}.selected_mass"
        )
        pool_mass = _finite_number(row.get("pool_mass"), label=f"{stage}.pool_mass")
        counts = {}
        for key in ("pool_households", "households_selected", "copies_created"):
            value = row.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{stage}.{key} must be a non-negative integer.")
            counts[key] = value
        heaviest_selected = _finite_number(
            row.get("heaviest_selected_weight"),
            label=f"{stage}.heaviest_selected_weight",
        )
        row_heaviest_copy = _finite_number(
            row.get("heaviest_copy_weight"), label=f"{stage}.heaviest_copy_weight"
        )
        pool_exhausted = row.get("pool_exhausted")
        if not isinstance(pool_exhausted, bool):
            raise ValueError(f"{stage}.pool_exhausted must be a boolean.")
        expected_support = clone_split_factor * headroom * published
        if not np.isclose(support, expected_support, rtol=1e-12, atol=1e-9):
            failures.append(
                f"{stage}: column from {lower} support mass {support} differs from "
                f"{clone_split_factor} x {headroom} x {published}."
            )
        if clone_count * row_heaviest_copy > maximum_copy_weight * (1.0 + 1e-12):
            failures.append(
                f"{stage}: column from {lower} copy weight {row_heaviest_copy} "
                f"exceeds the maximum {maximum_copy_weight}{over_clones}."
            )
        if pool_exhausted:
            exhausted.append(lower)
            if counts["households_selected"] != counts["pool_households"] or not (
                np.isclose(selected, pool_mass, rtol=1e-12, atol=1e-9)
            ):
                failures.append(
                    f"{stage}: column from {lower} is recorded as exhausted but did "
                    "not select its whole pool."
                )
        elif selected + 1e-9 < support:
            failures.append(
                f"{stage}: column from {lower} selected mass {selected} falls short "
                f"of its support mass {support} without recording exhaustion."
            )
        if (
            clone_count * heaviest_selected <= maximum_copy_weight
            and counts["copies_created"]
        ):
            failures.append(
                f"{stage}: column from {lower} created {counts['copies_created']} "
                "copies although no selected household exceeds the maximum weight"
                f"{over_clones}."
            )
        sums["support_mass"] += support
        sums["selected_mass"] += selected
        sums["households_selected"] += counts["households_selected"]
        sums["copies_created"] += counts["copies_created"]
        heaviest_copy = max(heaviest_copy, row_heaviest_copy)

    totals = _mapping(evidence.get("totals"), label=f"{stage}.totals")
    for key in ("households_selected", "copies_created"):
        value = totals.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value != sums[key]:
            failures.append(
                f"{stage}: totals.{key} {value!r} differs from the column sum "
                f"{sums[key]}."
            )
    for key in ("support_mass", "selected_mass"):
        value = _finite_number(totals.get(key), label=f"{stage}.totals.{key}")
        if not np.isclose(value, sums[key], rtol=1e-12, atol=1e-6):
            failures.append(
                f"{stage}: totals.{key} {value} differs from the column sum "
                f"{sums[key]}."
            )

    details = {
        "columns_checked": len(rows),
        "exhausted_columns": exhausted,
        "households_selected": sums["households_selected"],
        "copies_created": sums["copies_created"],
        "heaviest_copy_weight": heaviest_copy,
        "relative_mass_deviation": deviation,
        "effective_relative_tolerance": effective_tolerance,
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


#: The two forms the band donor receipt records its seating scale in.
_BAND_DONOR_SEATINGS = SPI_INCOME_BAND_SEATINGS
#: The band donor stage's columns, read from ``support_channel_names`` so
#: the gate imports no stage module (microcosm#1815): its donor flag and
#: band on the household, its carrier flag on the person, and the geographic
#: clone index every household of a clone-first spine carries.
_BAND_DONOR_FLAG_COLUMN = HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR
_BAND_DONOR_BAND_COLUMN = SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN
_BAND_CARRIER_FLAG_COLUMN = PERSON_IS_SPI_INCOME_BAND_CARRIER
_BAND_DONOR_CLONE_INDEX_COLUMN = ladder_clone_index_column("household")
#: The copy-id field the band donors take, and the fields minted after it.
#: Every later layer keeps each row it copies at its own id and mints the
#: copies at ordinals from one, so a band donor's seat is its row whose id
#: holds no ordinal in any later field (microcosm#931).
_BAND_DONOR_COPY_ID_FIELD = SPI_SUPPORT_COPY_ID_FIELD
_COPY_ID_FIELDS_AFTER_BAND_DONORS = tuple(
    field.name
    for field in copy_id_table.UK_COPY_ID_FIELDS
    if field.radix > copy_id_table.radix(_BAND_DONOR_COPY_ID_FIELD)
)
#: The funding the receipt states in two booleans, each with what it says.
_BAND_DONOR_FUNDING_BOOLEANS = (
    (
        "funding_within_share",
        "every funding stratum keeps at least one less the declared reallocation share",
    ),
    (
        "funding_matches_bands",
        "the bands and the funding strata each carry the reallocated mass",
    ),
)


def _spi_income_band_donor_support_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
    *,
    frame: object | None = None,
) -> GateResult:
    """Every reserved band carries its donors, and their mass was reallocated.

    The donors are a mass-conserving support channel (microcosm#1063): total
    household mass is unchanged, no incumbent stratum gives up more than the
    declared share, and no donor starts above the declared weight. On a full
    frame (full seating and a mass scale of one) each band seats its planned
    count, never fewer than the minimum, and carries its published taxpayers;
    a build declaring the full survey sample must be at full scale.

    On a frame of ``K`` geographic clones (the receipt's ``clone_count``,
    microcosm#931) every clone seats each band's seats at the band's weight
    over ``K``: a donor's weight times ``K`` must stay within the maximum, a
    band's donors split evenly across the clones, and at full seating the
    plan and the minimum are ``K`` times one clone's. The band's published
    mass is checked as on one clone. Each clone funds its donors at its own
    mass scale (microcosm#1815): the receipt's ``mass_scale`` is the least any
    clone takes, a band row's ``donor_weight`` is clone 0's, and at full
    seating the bands' mass is read from each band's ``weighted_taxpayers``,
    which at a mass scale of one must be its donors at its donor weight.

    The receipt states the funding in two booleans at every seating
    (microcosm#931): ``funding_within_share``, every funding stratum keeping
    at least one less the stage's declared reallocation share, and
    ``funding_matches_bands``, the bands and the funding strata each carrying
    the reallocated mass. Both must be true, and one less that share must
    reach the gate's minimum funding factor. A full seating seats each band's
    plan, and the gate reads its counts from the receipt. A capped seating's
    receipt gives no exact count, so the gate recomputes its seats from
    ``frame``, the transferred phase's frame
    (:func:`_band_donor_seat_failures`), and its details carry only ``K``,
    the seating, the mass scale, the booleans and the count of bands. On a
    capped seating the bands' mass is the stage's ``funding_matches_bands``:
    later copy layers reweight the seats, so the frame cannot restate it. No
    failure text gives a count.
    """

    check = "spi_income_band_donor_support"
    minimum_donors = int(parameters["minimum_donors_per_band"])
    maximum_donor_weight = _finite_number(
        parameters["maximum_donor_weight"], label=f"{stage}.maximum_donor_weight"
    )
    minimum_funding_factor = _finite_number(
        parameters["minimum_funding_factor"], label=f"{stage}.minimum_funding_factor"
    )
    taxpayer_tolerance = _finite_number(
        parameters["maximum_band_taxpayer_deviation"],
        label=f"{stage}.maximum_band_taxpayer_deviation",
    )
    tolerance = _finite_number(
        parameters["maximum_relative_mass_deviation"],
        label=f"{stage}.maximum_relative_mass_deviation",
    )
    expected_bands = [int(value) for value in parameters["band_lower_bounds"]]
    failures: list[str] = []

    for key, expected in (
        ("minimum_donors_per_band", float(minimum_donors)),
        ("maximum_donor_weight", maximum_donor_weight),
    ):
        value = _finite_number(evidence.get(key), label=f"{stage}.{key}")
        if value != expected:
            failures.append(
                f"{stage}: receipt {key} differs from the gate's declared value."
            )
    clone_count = evidence.get("clone_count")
    if (
        not isinstance(clone_count, int)
        or isinstance(clone_count, bool)
        or clone_count < 1
    ):
        raise ValueError(f"{stage}.clone_count must be a positive integer.")
    over_clones = "" if clone_count == 1 else " divided by the geographic clone count"
    per_clone_minimum = "" if clone_count == 1 else " in each geographic clone"
    # The receipt records the seating scale as full or capped: an exact scale
    # below one gives back the eligible household count, so the gate names
    # any other value by its type alone.
    seating = evidence.get("seating_scale")
    if seating not in _BAND_DONOR_SEATINGS:
        seating = "missing" if seating is None else f"a {type(seating).__name__}"
        failures.append(
            f"{stage}: seating_scale is {seating}, neither 'full' nor 'capped'."
        )
    mass_scale = _finite_number(evidence.get("mass_scale"), label=f"{stage}.mass_scale")
    if not 0.0 < mass_scale <= 1.0:
        failures.append(
            f"{stage}: mass_scale is not a share above zero and at most one."
        )
    full_seating = seating == SPI_INCOME_BAND_FULL_SEATING
    full_scale = full_seating and mass_scale == 1.0
    sample_fraction = _finite_number(
        evidence.get("sample_fraction"), label=f"{stage}.sample_fraction"
    )
    if sample_fraction == 1.0 and not full_scale:
        failures.append(
            f"{stage}: a full-sample build must seat and fund the donors at full "
            f"scale, got seating_scale {seating} and a mass_scale "
            f"{'of one' if mass_scale == 1.0 else 'other than one'}."
        )

    mass = _mapping(evidence.get("mass"), label=f"{stage}.mass")
    old_total = _finite_number(mass.get("old_total"), label=f"{stage}.mass.old_total")
    new_total = _finite_number(mass.get("new_total"), label=f"{stage}.mass.new_total")
    if old_total <= 0.0 or new_total <= 0.0:
        failures.append(f"{stage}: household mass must be positive before and after.")
    deviation = abs(new_total - old_total) / max(abs(old_total), 1.0)
    effective_tolerance = max(tolerance, _FLOAT_RELATIVE_TOLERANCE)
    if deviation > effective_tolerance:
        failures.append(
            f"{stage}: household mass moved by more than the declared deviation; "
            "the donors must be funded from the incumbent households, not added."
        )

    bands = evidence.get("bands")
    if not isinstance(bands, list | tuple):
        raise ValueError(f"{stage}.bands must be a list.")
    seen: list[int] = []
    donor_total = 0
    donor_mass = 0.0
    heaviest_donor = 0.0
    for row in bands:
        if not isinstance(row, Mapping):
            failures.append(f"{stage}: band row is not an object.")
            continue
        lower = int(
            _finite_number(row.get("lower_bound"), label=f"{stage}.lower_bound")
        )
        seen.append(lower)
        weight = _finite_number(row.get("donor_weight"), label=f"{stage}.donor_weight")
        heaviest_donor = max(heaviest_donor, weight)
        # A full seating's counts are the plan's, read from the receipt; a
        # capped seating's are recomputed from the frame below.
        donors = carriers = expected_donors = 0
        published = 0.0
        if full_seating:
            donors = int(
                _finite_number(
                    row.get("donor_households"), label=f"{stage}.donor_households"
                )
            )
            expected_donors = int(
                _finite_number(
                    row.get("expected_donor_households"),
                    label=f"{stage}.expected_donor_households",
                )
            )
            carriers = int(
                _finite_number(row.get("carriers"), label=f"{stage}.carriers")
            )
            published = _finite_number(
                row.get("published_taxpayers"), label=f"{stage}.published_taxpayers"
            )
            donor_total += donors
            # The band's own donors' mass. Its donor_weight is clone 0's, and
            # each clone funds its donors at its own mass scale, so weight x
            # donors is the band's mass only where every clone takes one
            # scale, as at a mass scale of one (microcosm#1815).
            banded = _finite_number(
                row.get("weighted_taxpayers"), label=f"{stage}.weighted_taxpayers"
            )
            donor_mass += banded
            if mass_scale == 1.0 and abs(weight * donors - banded) > (
                effective_tolerance * max(abs(banded), 1.0)
            ):
                failures.append(
                    f"{stage}: band from {lower} carries other mass than its "
                    "donors at its donor weight."
                )
            if donors <= 0:
                failures.append(f"{stage}: band from {lower} seats no donor.")
            if donors != carriers:
                failures.append(
                    f"{stage}: band from {lower}'s seats do not each hold one carrier."
                )
        if weight <= 0.0:
            failures.append(f"{stage}: band from {lower} donor weight is not positive.")
        if clone_count * weight > maximum_donor_weight * (
            1.0 + _FLOAT_RELATIVE_TOLERANCE
        ):
            failures.append(
                f"{stage}: band from {lower} donor weight exceeds the maximum"
                f"{over_clones}."
            )
        if not full_seating:
            continue
        if donors % clone_count:
            failures.append(
                f"{stage}: band from {lower}'s donors do not split evenly across "
                "the geographic clones."
            )
        if donors != expected_donors or donors < minimum_donors * clone_count:
            failures.append(
                f"{stage}: band from {lower} seats other than its plan at full "
                f"scale, or fewer than the minimum{per_clone_minimum}."
            )
        # A scaled frame seats fewer donors or lighter ones, so its bands fall
        # short of the published mass by construction; the receipt shows it.
        if full_scale and abs(weight * donors - published) > taxpayer_tolerance:
            failures.append(
                f"{stage}: band from {lower} weighted taxpayers differ from the "
                "published count."
            )
    if sorted(seen) != sorted(expected_bands):
        failures.append(
            f"{stage}: bands {sorted(seen)} differ from the declared {sorted(expected_bands)}."
        )
    full_details: dict[str, object] = {}
    if full_seating:
        donor_count = int(
            _finite_number(evidence.get("donor_count"), label=f"{stage}.donor_count")
        )
        if donor_count != donor_total:
            failures.append(f"{stage}: receipt donor_count differs from the bands'.")
        reallocated = _finite_number(
            evidence.get("reallocated_mass"), label=f"{stage}.reallocated_mass"
        )
        if abs(donor_mass - reallocated) > effective_tolerance * max(
            abs(reallocated), 1.0
        ):
            failures.append(
                f"{stage}: the bands carry other donor mass than the receipt "
                "reallocated."
            )
        full_details = {
            "donor_count": donor_count,
            "reallocated_mass": reallocated,
            "relative_mass_deviation": deviation,
            "heaviest_donor_weight": heaviest_donor,
        }
    else:
        failures.extend(
            _band_donor_seat_failures(
                stage, frame, bands=expected_bands, clone_count=clone_count
            )
        )

    # The funding rows carry each stratum and its rounded donors; the receipt
    # states the funding in its two booleans, and the gate holds the stage's
    # declared share to its minimum funding factor (microcosm#931).
    funding = evidence.get("funding")
    if not isinstance(funding, list | tuple) or not funding:
        raise ValueError(f"{stage}.funding must be a non-empty list.")
    if any(not isinstance(row, Mapping) for row in funding):
        failures.append(f"{stage}: funding row is not an object.")
    booleans: dict[str, object] = {}
    for key, meaning in _BAND_DONOR_FUNDING_BOOLEANS:
        value = evidence.get(key)
        booleans[key] = value if isinstance(value, bool) else None
        if value is None:
            failures.append(f"{stage}: the receipt carries no {key}: {meaning}.")
        elif value is not True:
            failures.append(f"{stage}: the receipt's {key} is not true: {meaning}.")
    share = _finite_number(
        evidence.get("maximum_reallocation_share"),
        label=f"{stage}.maximum_reallocation_share",
    )
    if not 0.0 < share < 1.0:
        failures.append(
            f"{stage}: the receipt's maximum_reallocation_share is not a share "
            "strictly between zero and one."
        )
    elif 1.0 - share < minimum_funding_factor * (1.0 - _FLOAT_RELATIVE_TOLERANCE):
        failures.append(
            f"{stage}: the receipt's maximum_reallocation_share lets a funding "
            "stratum keep less than the gate's minimum funding factor."
        )
    details = {
        "bands_checked": len(bands),
        "clone_count": clone_count,
        "seating_scale": seating,
        "mass_scale": mass_scale,
        **booleans,
        **full_details,
    }
    if full_seating:
        details["funding_strata"] = len(funding)
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _band_donor_seat_failures(
    stage: str,
    frame: object | None,
    *,
    bands: list[int],
    clone_count: int,
) -> list[str]:
    """What a capped seating's seats, recomputed from ``frame``, fail.

    The seats are the band donor rows that are originals in every copy-id
    field minted after the band donors (:data:`_COPY_ID_FIELDS_AFTER_BAND_DONORS`),
    so a later layer's copy of a donor is not read as a seat. Every declared
    band must seat a donor, every seat must sit in a declared band and hold
    exactly one carrier (``person_is_spi_income_band_carrier`` on the seat's
    own people), and each band's seats must split evenly across the
    receipt's ``clone_count`` geographic clones, read from
    ``household_clone_index`` (a frame without it is one clone). Each failure
    names a band or a column, never a count (microcosm#931).
    """

    if frame is None:
        return [
            f"{stage}: a capped seating's seats are recomputed from the phase's "
            "frame, and the gate was given none."
        ]
    household = frame.table("household")
    person = frame.table("person")
    missing = [
        f"{entity}.{column}"
        for entity, table, column in (
            ("household", household, "household_id"),
            ("household", household, _BAND_DONOR_FLAG_COLUMN),
            ("household", household, _BAND_DONOR_BAND_COLUMN),
            ("person", person, "person_household_id"),
            ("person", person, _BAND_CARRIER_FLAG_COLUMN),
        )
        if column not in table.columns
    ]
    if missing:
        return [
            f"{stage}: the frame carries no {', '.join(missing)}, so the capped "
            "seating's seats cannot be recomputed."
        ]
    ids = np.asarray(household["household_id"])
    clones = (
        np.asarray(household[_BAND_DONOR_CLONE_INDEX_COLUMN])
        if _BAND_DONOR_CLONE_INDEX_COLUMN in household.columns
        else np.zeros(len(household), dtype=np.int64)
    )
    for label, values in (("household ids", ids), ("geographic clone indices", clones)):
        if values.dtype.kind not in "iu" or bool((values < 0).any()):
            return [
                f"{stage}: the frame's {label} are not non-negative integers, so "
                "the capped seating's seats cannot be recomputed."
            ]
    clones = clones.astype(np.int64, copy=False)
    seat = np.array(household[_BAND_DONOR_FLAG_COLUMN], dtype=bool)
    for field in _COPY_ID_FIELDS_AFTER_BAND_DONORS:
        seat &= copy_id_table.ordinal(ids, field) == 0
    seat_ids = ids[seat]
    seat_bands = np.array(household[_BAND_DONOR_BAND_COLUMN], dtype=float)[seat]
    seat_clones = clones[seat]
    # Each seat's carriers: the flagged people whose household is the seat.
    carried = np.array(person[_BAND_CARRIER_FLAG_COLUMN], dtype=bool)
    carrier_households = np.asarray(person["person_household_id"])[carried]
    order = np.argsort(seat_ids, kind="stable")
    sorted_ids = seat_ids[order]
    position = np.searchsorted(sorted_ids, carrier_households)
    on_seat = position < sorted_ids.size
    on_seat[on_seat] = sorted_ids[position[on_seat]] == carrier_households[on_seat]
    carriers_per_seat = np.empty(sorted_ids.size, dtype=np.int64)
    carriers_per_seat[order] = np.bincount(position[on_seat], minlength=sorted_ids.size)

    failures: list[str] = []
    if not bool(np.isin(seat_bands, np.asarray(bands, dtype=float)).all()):
        failures.append(f"{stage}: a seat holds a band the gate does not declare.")
    for band in bands:
        in_band = seat_bands == float(band)
        if not in_band.any():
            failures.append(f"{stage}: band from {band} seats no donor.")
            continue
        if bool((carriers_per_seat[in_band] != 1).any()):
            failures.append(
                f"{stage}: band from {band}'s seats do not each hold one carrier."
            )
        per_clone = np.bincount(seat_clones[in_band], minlength=clone_count)
        if per_clone.size != clone_count or bool((per_clone != per_clone[0]).any()):
            failures.append(
                f"{stage}: band from {band}'s donors do not split evenly across "
                "the geographic clones."
            )
    return failures


def _cgt_imputation_summary_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    check = "cgt_imputation_summary"
    rows = evidence.get("rows")
    if not isinstance(rows, list | tuple):
        raise ValueError(f"{stage}.rows must be a list.")
    failures: list[str] = []
    min_rows = int(parameters["minimum_band_rows"])
    if len(rows) < min_rows:
        failures.append(f"{stage}: summary row count {len(rows)} below {min_rows}.")
    for key in ("taxpayer_mass", "published_taxpayer_mass", "remainder_mass"):
        value = _finite_number(evidence.get(key), label=f"{stage}.{key}")
        if value < 0.0:
            failures.append(f"{stage}: {key} is negative.")
    details = {"band_rows": len(rows), "taxpayer_mass": evidence.get("taxpayer_mass")}
    # The conditioned redraw (microcosm#725) reports its rake and fallback;
    # a receipt that carries them must carry them finite and non-negative.
    # No threshold is held yet: the first measured builds set it.
    allocation = evidence.get("allocation")
    if allocation is not None:
        if not isinstance(allocation, Mapping):
            raise ValueError(f"{stage}.allocation must be a mapping.")
        rake = allocation.get("rake")
        if not isinstance(rake, Mapping):
            raise ValueError(f"{stage}.allocation.rake must be a mapping.")
        for key in (
            "ipf_max_abs_margin_error",
            "gains_margin_max_abs_error",
            "ipf_zero_seed_cells",
        ):
            value = _finite_number(
                rake.get(key), label=f"{stage}.allocation.rake.{key}"
            )
            if value < 0.0:
                failures.append(f"{stage}: allocation.rake.{key} is negative.")
        released = _finite_number(
            allocation.get("fallback_released_mass"),
            label=f"{stage}.allocation.fallback_released_mass",
        )
        if released < 0.0:
            failures.append(f"{stage}: allocation.fallback_released_mass is negative.")
        details["ipf_max_abs_margin_error"] = rake.get("ipf_max_abs_margin_error")
        details["gains_margin_max_abs_error"] = rake.get("gains_margin_max_abs_error")
        details["fallback_released_mass"] = released
        # The sub-AEA remainder receipt (microcosm#970): every remainder
        # amount must sit strictly above zero and at or below the exempt
        # amount, or the projection fence downstream measures the wrong
        # population. Optional so receipts predating the mapping still read.
        remainder = allocation.get("remainder")
        if remainder is not None:
            if not isinstance(remainder, Mapping):
                raise ValueError(f"{stage}.allocation.remainder must be a mapping.")
            persons = _finite_number(
                remainder.get("persons"), label=f"{stage}.allocation.remainder.persons"
            )
            remainder_mass = _finite_number(
                remainder.get("mass"), label=f"{stage}.allocation.remainder.mass"
            )
            if persons < 0.0 or remainder_mass < 0.0:
                failures.append(
                    f"{stage}: allocation.remainder count or mass is negative."
                )
            if persons > 0.0:
                exempt = _finite_number(
                    remainder.get("annual_exempt_amount"),
                    label=f"{stage}.allocation.remainder.annual_exempt_amount",
                )
                low = _finite_number(
                    remainder.get("min_amount"),
                    label=f"{stage}.allocation.remainder.min_amount",
                )
                high = _finite_number(
                    remainder.get("max_amount"),
                    label=f"{stage}.allocation.remainder.max_amount",
                )
                if not low > 0.0:
                    failures.append(
                        f"{stage}: allocation.remainder.min_amount is not positive."
                    )
                if high > exempt:
                    failures.append(
                        f"{stage}: allocation.remainder.max_amount exceeds the "
                        "annual exempt amount."
                    )
            details["remainder_mass"] = remainder_mass
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _cgt_residential_split_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The residential split conserved mass and left Table 8a as identities.

    The split carries the solved residential probability as weight
    (microcosm#1063): every household with liable gainers becomes arms whose
    weights are products of ``p`` and ``1 - p``, so the residential count and
    gains at design weights are the solved expectations in every gain band.
    The gate holds the total household mass to the declared deviation, the
    solve to its targets, the realised masses to the expectations (an
    arithmetic identity), the arm weights to their products, and the number
    of liable gainers per household to the declared ceiling.
    """

    check = "cgt_residential_split"
    tolerance = _finite_number(
        parameters["maximum_relative_mass_deviation"],
        label=f"{stage}.maximum_relative_mass_deviation",
    )
    max_solve_error = _finite_number(
        parameters["maximum_solve_relative_error"],
        label=f"{stage}.maximum_solve_relative_error",
    )
    max_identity_error = _finite_number(
        parameters["maximum_identity_relative_error"],
        label=f"{stage}.maximum_identity_relative_error",
    )
    maximum_gainers = int(parameters["maximum_liable_gainers_per_household"])
    effective_tolerance = max(tolerance, _FLOAT_RELATIVE_TOLERANCE)
    failures: list[str] = []
    details: dict[str, object] = {}

    mass = _mapping(evidence.get("mass"), label=f"{stage}.mass")
    old_total = _finite_number(mass.get("old_total"), label=f"{stage}.mass.old_total")
    new_total = _finite_number(mass.get("new_total"), label=f"{stage}.mass.new_total")
    if old_total <= 0.0 or new_total <= 0.0:
        failures.append(f"{stage}: household mass must be positive before and after.")
    deviation = abs(new_total - old_total) / max(abs(old_total), 1.0)
    details["relative_mass_deviation"] = deviation
    if deviation > effective_tolerance:
        failures.append(
            f"{stage}: household mass deviation {deviation} exceeds the effective "
            f"tolerance {effective_tolerance}."
        )
    if evidence.get("arm_weights_exact") is not True:
        failures.append(f"{stage}: the arm weights are not the declared products.")
    by_k = _mapping(
        evidence.get("households_by_liable_gainers"),
        label=f"{stage}.households_by_liable_gainers",
    )
    arms_expected = 0
    for key, count in by_k.items():
        k = int(key)
        households = int(count)
        if k < 1 or households < 0:
            failures.append(
                f"{stage}: households_by_liable_gainers[{key!r}] is invalid."
            )
            continue
        if k > maximum_gainers:
            failures.append(
                f"{stage}: {households} household(s) carry {k} liable gainers, "
                f"above the declared maximum {maximum_gainers}."
            )
        arms_expected += households * (2**k - 1)
    arms_created = int(evidence.get("arms_created", -1))
    details["arms_created"] = arms_created
    if arms_created != arms_expected:
        failures.append(
            f"{stage}: {arms_created} arms created, the households by liable "
            f"gainers imply {arms_expected}."
        )
    identities = _mapping(evidence.get("identities"), label=f"{stage}.identities")

    def number(key: str) -> float:
        return _finite_number(identities.get(key), label=f"{stage}.identities.{key}")

    for measure in ("count", "gains"):
        target = number(f"{measure}_target_individuals_basis")
        if target <= 0.0:
            failures.append(f"{stage}: residential {measure} target is not positive.")
            continue
        solve_error = number(f"{measure}_solve_relative_error")
        identity_error = number(f"{measure}_identity_relative_error")
        details[f"residential_{measure}_solve_relative_error"] = solve_error
        details[f"residential_{measure}_identity_relative_error"] = identity_error
        if solve_error > max_solve_error:
            failures.append(
                f"{stage}: residential {measure} solve error {solve_error} "
                f"exceeds {max_solve_error}."
            )
        if identity_error > max_identity_error:
            failures.append(
                f"{stage}: residential {measure} at design weights departs from "
                f"its expectation by {identity_error}, above {max_identity_error}."
            )
    bands = evidence.get("bands")
    if not isinstance(bands, list) or not bands:
        failures.append(f"{stage}: the receipt carries no gain bands.")
        bands = []
    for position, band in enumerate(bands):
        label = f"{stage}.bands[{position}]"
        row = _mapping(band, label=label)
        for measure in ("count", "gains"):
            expected = _finite_number(
                row.get(f"expected_{measure}"), label=f"{label}.expected_{measure}"
            )
            achieved = _finite_number(
                row.get(f"achieved_{measure}"), label=f"{label}.achieved_{measure}"
            )
            if abs(achieved - expected) > max_identity_error * max(abs(expected), 1.0):
                failures.append(
                    f"{stage}: residential {measure} in the gain band from "
                    f"{row.get('gain_lower_bound')} is {achieved} against the "
                    f"expectation {expected}."
                )
    details["gain_bands"] = len(bands)
    arm_weights = _mapping(evidence.get("arm_weights"), label=f"{stage}.arm_weights")
    for key in ("residential_arms", "below_one_household", "minimum"):
        details[f"arm_{key}"] = arm_weights.get(key)
    concentration = _mapping(
        evidence.get("concentration"), label=f"{stage}.concentration"
    )
    for key in (
        "top_arms_share_of_achieved_gains",
        "largest_liable_stake_share_of_gains_target",
    ):
        details[key] = concentration.get(key)
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _cgt_asset_type_summary_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The residential arms carry Table 8a and the BADR claims their bands.

    The residential flag is no longer drawn here: ``cgt_residential_split``
    carries it as weight (microcosm#1063), so this gate holds the residential
    count and gains the arms carry at design weights to the Table 8a targets
    on the individuals basis within the solve tolerance, and requires every
    gain band row of the receipt to be finite. Every liable gainer must carry
    an asset type and the composition receipt must be finite (microcosm#725).

    Each Table 4.1 BADR band is held to deterministic bounds only
    (microcosm#1014): the solve to the band's targets; the realised count to
    within the band pool's largest weight, the walk's own bound; below the
    lifetime limit the realised qualifying gains to that weight times
    (2 max gain - min gain) of the band pool, which bounds the gains the walk
    can drift along its ascending-gain order; in the open top band the gains
    to exactly the limit times the realised count. Every declared invariant
    must be zero and the restricted type fit must have converged.
    """

    check = "cgt_asset_type_summary"
    failures: list[str] = []
    residential = _mapping(evidence.get("residential"), label=f"{stage}.residential")
    max_solve_error = _finite_number(
        parameters["maximum_solve_relative_error"],
        label=f"{stage}.maximum_solve_relative_error",
    )
    details: dict[str, object] = {}

    def number(key: str) -> float:
        return _finite_number(residential.get(key), label=f"{stage}.residential.{key}")

    if residential.get("source_stage") != "cgt_residential_split":
        failures.append(
            f"{stage}: the residential receipt does not name cgt_residential_split "
            "as its source."
        )
    for measure in ("count", "gains"):
        target = number(f"{measure}_target_individuals_basis")
        achieved = number(f"achieved_{measure}")
        if target <= 0.0:
            failures.append(f"{stage}: residential {measure} target is not positive.")
            continue
        error = abs(achieved - target) / target
        details[f"residential_{measure}_relative_error"] = error
        if error > max_solve_error:
            failures.append(
                f"{stage}: residential {measure} on the arms is {achieved} against "
                f"the target {target} (relative error {error}, tolerance "
                f"{max_solve_error})."
            )
    bands = residential.get("bands")
    if not isinstance(bands, list) or not bands:
        failures.append(f"{stage}: residential receipt carries no gain bands.")
        bands = []
    band_totals = {"achieved_count": 0.0, "achieved_gains": 0.0}
    for position, band in enumerate(bands):
        label = f"{stage}.residential.bands[{position}]"
        row = _mapping(band, label=label)
        for measure in band_totals:
            band_totals[measure] += _finite_number(
                row.get(measure), label=f"{label}.{measure}"
            )
    for measure, total in band_totals.items():
        expected = number(measure)
        if bands and abs(total - expected) > max_solve_error * max(abs(expected), 1.0):
            failures.append(
                f"{stage}: the gain bands' {measure} sums to {total}, not the "
                f"residential receipt's {expected}."
            )
    details["residential_gain_bands"] = len(bands)
    counts = _mapping(evidence.get("value_counts"), label=f"{stage}.value_counts")
    for value, rows in counts.items():
        if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
            failures.append(f"{stage}: value_counts[{value!r}] is not a row count.")
    asset_type = _mapping(evidence.get("asset_type"), label=f"{stage}.asset_type")
    shares = _mapping(
        asset_type.get("achieved_gains_share"),
        label=f"{stage}.asset_type.achieved_gains_share",
    )
    for name, share in shares.items():
        value = _finite_number(share, label=f"{stage}.asset_type.{name}")
        if value < 0.0 or value > 1.0:
            failures.append(f"{stage}: {name} gains share {value} is not a share.")
    details["residential_rows"] = residential.get("achieved_rows")
    details["classified_values"] = sorted(counts)
    if asset_type.get("share_fit_converged") is not True:
        failures.append(f"{stage}: the main asset-type fit did not converge.")
    failures.extend(_cgt_badr_failures(stage, evidence, max_solve_error, details))
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _cgt_badr_failures(
    stage: str,
    evidence: Mapping[str, object],
    max_solve_error: float,
    details: dict[str, object],
) -> list[str]:
    """The BADR half of the asset-type gate (microcosm#1014)."""

    failures: list[str] = []
    badr = _mapping(evidence.get("badr"), label=f"{stage}.badr")
    invariants = _mapping(badr.get("invariants"), label=f"{stage}.badr.invariants")
    for name, rows in invariants.items():
        if rows != 0:
            failures.append(f"{stage}: BADR invariant {name} broken on {rows} rows.")
    limit = _finite_number(badr.get("lifetime_limit"), label=f"{stage}.badr.limit")
    bands = badr.get("bands")
    if not isinstance(bands, list) or not bands:
        return [*failures, f"{stage}: BADR receipt carries no bands."]
    checked = 0
    for index, raw in enumerate(bands):
        row = _mapping(raw, label=f"{stage}.badr.bands[{index}]")
        if row.get("skipped") is True:
            continue
        checked += 1
        name = f"BADR band from {row.get('lower_bound')}"

        def number(key: str, *, _row=row, _index=index) -> float:
            return _finite_number(
                _row.get(key), label=f"{stage}.badr.bands[{_index}].{key}"
            )

        for measure in ("count", "gains"):
            target = number(f"{measure}_target")
            if target <= 0.0:
                failures.append(f"{stage}: {name} {measure} target is not positive.")
                continue
            solve_error = abs(number(f"expected_{measure}") - target) / target
            if solve_error > max_solve_error:
                failures.append(
                    f"{stage}: {name} {measure} solve error {solve_error} exceeds "
                    f"{max_solve_error}."
                )
        max_weight = number("max_pool_weight")
        count_gap = abs(number("achieved_count") - number("expected_count"))
        if count_gap > max_weight * (1.0 + 1e-9):
            failures.append(
                f"{stage}: {name} count gap {count_gap} exceeds the band pool's "
                f"largest weight {max_weight}."
            )
        achieved_gains = number("achieved_gains")
        if row.get("qualifying_amount") == "lifetime_limit":
            exact = limit * number("achieved_count")
            if abs(achieved_gains - exact) > 1e-9 * max(abs(exact), 1.0):
                failures.append(
                    f"{stage}: {name} gains {achieved_gains} are not the lifetime "
                    f"limit times the realised count ({exact})."
                )
        else:
            gains_gap = abs(achieved_gains - number("expected_gains"))
            gains_bound = max_weight * (
                2.0 * number("pool_max_gain") - number("pool_min_gain")
            )
            if gains_gap > gains_bound * (1.0 + 1e-9):
                failures.append(
                    f"{stage}: {name} gains gap {gains_gap} exceeds the walk's "
                    f"bound {gains_bound}."
                )
    totals = _mapping(badr.get("totals"), label=f"{stage}.badr.totals")
    details["badr_bands_checked"] = checked
    details["badr_achieved_count"] = totals.get("achieved_count")
    details["badr_achieved_gains"] = totals.get("achieved_gains")
    details["badr_relief_rate_tax"] = totals.get("relief_rate_tax")
    return failures


def _cgt_incidence_anchor_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The anchor realised its reporter composition without touching anyone else.

    The stage derives a target for the sub-exempt and loss-making clone mass
    from the redrawn liable mass and the Advani-Summers composition, then
    moves the excess to the paired originals. This gate holds each group to
    its target when it was trimmed (never overshooting, never gaining mass,
    untouched when it was already at or below target), the liable clone mass
    to exactly its pre-anchor value, every pair's mass to rounding, and the
    clone side to no more than the original side; the pairing must cover at
    least ``minimum_pair_count`` households (microcosm#970).
    """

    check = "cgt_incidence_anchor"
    failures: list[str] = []
    max_relative = _finite_number(
        parameters["maximum_relative_composition_error"],
        label=f"{stage}.maximum_relative_composition_error",
    )
    max_pair_error = max(
        _finite_number(
            parameters["maximum_pair_relative_error"],
            label=f"{stage}.maximum_pair_relative_error",
        ),
        _FLOAT_RELATIVE_TOLERANCE,
    )
    minimum_pairs = parameters["minimum_pair_count"]
    if not isinstance(minimum_pairs, int) or isinstance(minimum_pairs, bool):
        raise ValueError(f"{stage}.minimum_pair_count must be an integer.")
    liable_mass = _finite_number(
        evidence.get("liable_mass"), label=f"{stage}.liable_mass"
    )
    transferred = _finite_number(
        evidence.get("transferred_mass"), label=f"{stage}.transferred_mass"
    )
    pair_error = _finite_number(
        evidence.get("max_pair_relative_error"),
        label=f"{stage}.max_pair_relative_error",
    )
    pair_count = evidence.get("pair_count")
    if not isinstance(pair_count, int) or isinstance(pair_count, bool):
        raise ValueError(f"{stage}.pair_count must be an integer.")
    targets = _mapping(evidence.get("targets"), label=f"{stage}.targets")
    before = _mapping(evidence.get("before"), label=f"{stage}.before")
    after = _mapping(evidence.get("after"), label=f"{stage}.after")
    mass = _mapping(
        evidence.get("mass_by_clone_flag"), label=f"{stage}.mass_by_clone_flag"
    )
    details: dict[str, object] = {
        "liable_mass": liable_mass,
        "transferred_mass": transferred,
        "pair_count": pair_count,
        "max_pair_relative_error": pair_error,
        "effective_pair_relative_tolerance": max_pair_error,
    }
    if liable_mass <= 0.0:
        failures.append(f"{stage}: liable mass must be positive.")
    if transferred < 0.0:
        failures.append(f"{stage}: transferred mass must be non-negative.")
    if pair_count < minimum_pairs:
        failures.append(
            f"{stage}: {pair_count} clone/original pairs is below the required "
            f"{minimum_pairs}."
        )
    if pair_error > max_pair_error:
        failures.append(
            f"{stage}: pair mass error {pair_error} exceeds {max_pair_error}."
        )
    removed = 0.0
    for group in ("sub_exempt", "loss"):
        target = _finite_number(targets.get(group), label=f"{stage}.targets.{group}")
        was = _finite_number(before.get(group), label=f"{stage}.before.{group}")
        now = _finite_number(after.get(group), label=f"{stage}.after.{group}")
        removed += was - now
        details[f"{group}_target"] = target
        details[f"{group}_before"] = was
        details[f"{group}_after"] = now
        if target <= 0.0:
            failures.append(f"{stage}: {group} target must be positive.")
            continue
        if now > was * (1.0 + _FLOAT_RELATIVE_TOLERANCE):
            failures.append(f"{stage}: {group} clone mass rose from {was} to {now}.")
        if was > target:
            error = abs(now - target) / target
            details[f"{group}_relative_error"] = error
            if error > max(max_relative, _FLOAT_RELATIVE_TOLERANCE):
                failures.append(
                    f"{stage}: {group} clone mass {now} misses its target {target} "
                    f"by {error} (allowed {max_relative})."
                )
        elif not np.isclose(now, was, rtol=_FLOAT_RELATIVE_TOLERANCE, atol=0.0):
            failures.append(
                f"{stage}: {group} clone mass {was} was already at or below its "
                f"target {target} but moved to {now}."
            )
    liable_before = _finite_number(before.get("liable"), label=f"{stage}.before.liable")
    liable_after = _finite_number(after.get("liable"), label=f"{stage}.after.liable")
    details["liable_clone_mass"] = liable_after
    if liable_after != liable_before:
        failures.append(
            f"{stage}: liable clone mass moved from {liable_before} to {liable_after}."
        )
    # Both masses are sums of the same weights; a build whose removed group is
    # empty can still carry float-epsilon residue, so the comparison allows
    # the absolute rounding tolerance the other mass identities use.
    if not np.isclose(removed, transferred, rtol=1e-9, atol=1e-6):
        failures.append(
            f"{stage}: removed group mass {removed} disagrees with the transferred "
            f"mass {transferred}."
        )
    original = _finite_number(mass.get("false"), label=f"{stage}.mass.false")
    clone = _finite_number(mass.get("true"), label=f"{stage}.mass.true")
    details["original_mass"] = original
    details["clone_mass"] = clone
    if clone > original * (1.0 + _FLOAT_RELATIVE_TOLERANCE):
        failures.append(
            f"{stage}: clone mass {clone} exceeds original mass {original}."
        )
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _latent_attribute_realization_gate(
    stage: str,
    evidence: Mapping[str, object],
) -> GateResult:
    """Check a latent-attribute stage's realization receipt.

    The receipt carries, per cell, the declared ``target`` share, the
    **unweighted** ``realized`` share over the ``rows`` behind it, and the
    producer's ``tolerance``. Identity-keyed draws give every unit the same
    probability regardless of its weight, so the unweighted share is the
    statistic that tests the mechanism; the weighted share (``realized_weighted``,
    informational) carries the frame's weight variance on top and is what the
    engine round-trip compares with the publisher. The gate owns the pass rule:
    it recomputes the binomial band from ``target`` and ``rows`` at
    :data:`LATENT_ATTRIBUTE_SIGMA` (floored at one row's worth, capped at one)
    and holds the cell to the tighter of the producer's figure and its own, so
    a widened producer tolerance cannot pass silently.
    """

    check = "latent_attribute_realization"
    failures: list[str] = []
    raw_coherence = evidence.get("coherence_violation_count")
    if not isinstance(raw_coherence, int) or isinstance(raw_coherence, bool):
        failures.append(f"{stage}: coherence_violation_count is missing.")
        coherence = None
    else:
        coherence = int(raw_coherence)
        if coherence != 0:
            failures.append(
                f"{stage}: coherence_violation_count is {coherence}, expected 0."
            )
    cells_checked = 0
    worst_ratio = 0.0
    for block_name in (
        "incidence_by_region",
        "latent_rate_bands",
        "combination_shares",
    ):
        block = _mapping(evidence.get(block_name), label=f"{stage}.{block_name}")
        if not block:
            failures.append(f"{stage}: {block_name} is empty.")
        for name, raw_row in block.items():
            if not isinstance(raw_row, Mapping):
                failures.append(f"{stage}: {block_name}.{name} is not an object.")
                continue
            label = f"{stage}.{block_name}.{name}"
            target = _finite_number(raw_row.get("target"), label=f"{label}.target")
            realized = _finite_number(
                raw_row.get("realized"), label=f"{label}.realized"
            )
            declared_tolerance = _finite_number(
                raw_row.get("tolerance"), label=f"{label}.tolerance"
            )
            rows = int(raw_row.get("rows", 0))
            cells_checked += 1
            if not 0.0 <= target <= 1.0 or not 0.0 <= realized <= 1.0:
                failures.append(f"{label}: target and realized must be shares.")
            if rows <= 0 or not 0.0 <= declared_tolerance <= 1.0:
                failures.append(f"{label}: has invalid rows/tolerance.")
                continue
            tolerance = min(
                declared_tolerance, _binomial_tolerance(target=target, rows=rows)
            )
            deviation = abs(realized - target)
            ratio = deviation / tolerance if tolerance > 0.0 else float("inf")
            worst_ratio = max(worst_ratio, ratio)
            if deviation > tolerance:
                failures.append(
                    f"{label}: deviation {deviation} exceeds {tolerance} "
                    f"(declared {declared_tolerance})."
                )
    details = {
        "cells_checked": cells_checked,
        "coherence_violation_count": coherence,
        "worst_tolerance_ratio": worst_ratio,
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


#: Sigma multiple for the per-cell binomial band. A latent-attribute receipt
#: holds ~30 cells (regions, bands, combinations) per build; three sigma would
#: false-alarm on roughly one build in twelve, four sigma on one in five hundred.
LATENT_ATTRIBUTE_SIGMA = 4.0


def latent_attribute_tolerance(*, target: float, rows: int) -> float:
    """Binomial band for a share realized over ``rows`` identity-keyed draws.

    The shared band (:func:`~microcosm.build.stochastic_assignment.
    binomial_share_tolerance`) at :data:`LATENT_ATTRIBUTE_SIGMA`.
    """

    return binomial_share_tolerance(
        target=target, rows=rows, sigma=LATENT_ATTRIBUTE_SIGMA
    )


def _binomial_tolerance(*, target: float, rows: int) -> float:
    return latent_attribute_tolerance(target=target, rows=rows)


#: Receipt counts the WAS wealth stage must report as zero (microcosm#1063):
#: the two tenure rules, and one count per accounting identity.
_WEALTH_TENURE_ZERO_KEYS = (
    "main_residence_mortgage_off_mortgaged_tenure_rows",
    "main_residence_value_off_owner_tenure_rows",
)
_WEALTH_IDENTITY_ZERO_KEYS = (
    "property_wealth_violation_rows",
    "corporate_wealth_violation_rows",
    "gross_financial_wealth_violation_rows",
    "net_financial_wealth_violation_rows",
    "mortgage_debt_violation_rows",
    # The share split and the secured debts (microcosm#1095).
    "share_split_violation_rows",
    "secured_debt_violation_rows",
    # The buy-to-let part of other residential property (microcosm#1521).
    "buy_to_let_violation_rows",
)


def _wealth_coherence_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The WAS wealth columns are coherent with tenure and with each other.

    The stage draws the main residence and the main-residence mortgage
    inside their tenure stratum and derives every total from drawn
    components (mortgage debt included: the main-residence mortgage plus the
    mortgages on other property, which any tenure may hold); this gate
    re-reads the receipt so the battery, not only the transform, holds that
    no household off a mortgaged tenure carries a main-residence mortgage,
    none off an owner tenure carries a main-residence value, every total
    equals its components, the share split and the ISA sum to corporate
    wealth, every secured debt sits on a held asset within the mortgages on
    other property, the buy-to-let part lies between zero and the other
    residential property it is part of, and owners without a main-residence
    value are no more common than on the donor beyond the reviewed excess.
    """

    check = "wealth_coherence"
    failures: list[str] = []
    details: dict[str, object] = {}
    blocks: dict[str, Mapping[str, object]] = {}
    for block in ("tenure_coherence", "identities"):
        value = evidence.get(block)
        if not isinstance(value, Mapping):
            failures.append(f"{stage}: receipt is missing {block}.")
            continue
        blocks[block] = value
    for block, keys in (
        ("tenure_coherence", _WEALTH_TENURE_ZERO_KEYS),
        ("identities", _WEALTH_IDENTITY_ZERO_KEYS),
    ):
        receipt = blocks.get(block)
        if receipt is None:
            continue
        for key in keys:
            value = receipt.get(key)
            if isinstance(value, bool) or not isinstance(value, int | float):
                failures.append(f"{stage}: {block} receipt is missing {key}.")
                continue
            details[key] = int(value)
            if int(value) != 0:
                failures.append(f"{stage}: {key} is {int(value)}, expected 0.")
    tenure = blocks.get("tenure_coherence")
    if tenure is not None:
        maximum_excess = _finite_number(
            parameters["maximum_owner_share_without_main_residence_excess"],
            label=f"{stage}.maximum_owner_share_without_main_residence_excess",
        )
        try:
            share = _finite_number(
                tenure.get("owner_share_without_main_residence_value"),
                label=f"{stage}.owner_share_without_main_residence_value",
            )
            donor_share = _finite_number(
                tenure.get("donor_owner_share_without_main_residence_value"),
                label=f"{stage}.donor_owner_share_without_main_residence_value",
            )
        except ValueError as error:
            failures.append(str(error))
        else:
            details["owner_share_without_main_residence_value"] = share
            details["donor_owner_share_without_main_residence_value"] = donor_share
            details["maximum_owner_share_without_main_residence_excess"] = (
                maximum_excess
            )
            if share - donor_share > maximum_excess:
                failures.append(
                    f"{stage}: {share:.6g} of owner households carry no "
                    f"main-residence value against {donor_share:.6g} on the "
                    f"donor, above the reviewed excess {maximum_excess:.6g}."
                )
    identities = blocks.get("identities")
    if identities is not None:
        # The WAS stage prints its donor-range cap's counts as
        # receipt_counts.extreme_count bands (C-40, microcosm#931); a band is
        # carried as printed, beside the counts that print as numbers.
        details["capped_rows"] = {
            str(key): value if isinstance(value, str) else int(value)
            for key, value in identities.items()
            if str(key).endswith("_rows")
            and "capped" in str(key)
            and isinstance(value, int | float | str)
            and not isinstance(value, bool)
        }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


def _household_composition_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The #791 relationship derivation left no tape defect unrefused.

    The stage refuses head, index, partner and domain defects itself; this
    gate re-reads the receipt so the battery, not only the transform, holds
    the invariants, and it pins the reviewed reciprocity tolerance and the
    partition closure (every household typed exactly once).
    """

    check = "household_composition"
    failures: list[str] = []
    zero_keys = (
        "head_invariant_violations",
        "hrpnum_mismatches",
        "person_index_gaps",
        "multi_partner_persons",
        "family_index_violations",
        "domain_violations",
    )
    details: dict[str, object] = {}
    for key in zero_keys:
        value = evidence.get(key)
        if not isinstance(value, int | float):
            failures.append(f"{stage}: receipt is missing {key}.")
            continue
        details[key] = int(value)
        if int(value) != 0:
            failures.append(f"{stage}: {key} is {int(value)}, expected 0.")
    tolerance = int(
        _finite_number(
            parameters["max_grid_reciprocity_mismatches"],
            label=f"{stage}.max_grid_reciprocity_mismatches",
        )
    )
    mismatches = evidence.get("grid_reciprocity_mismatches")
    if not isinstance(mismatches, int | float):
        failures.append(f"{stage}: receipt is missing grid_reciprocity_mismatches.")
    else:
        details["grid_reciprocity_mismatches"] = int(mismatches)
        details["max_grid_reciprocity_mismatches"] = tolerance
        if int(mismatches) > tolerance:
            failures.append(
                f"{stage}: grid_reciprocity_mismatches {int(mismatches)} exceeds "
                f"the reviewed tolerance {tolerance}."
            )
    unmapped = evidence.get("relhrp_unmapped_codes")
    if not isinstance(unmapped, Mapping):
        failures.append(f"{stage}: receipt is missing relhrp_unmapped_codes.")
    elif unmapped:
        failures.append(f"{stage}: unmapped relhrp codes {dict(unmapped)!r}.")
    details["relhrp_unmapped_codes"] = (
        dict(unmapped) if isinstance(unmapped, Mapping) else None
    )
    if bool(parameters.get("require_partition_closure", True)):
        counts = evidence.get("household_type_counts")
        households = evidence.get("households")
        if not isinstance(counts, Mapping) or not isinstance(households, int | float):
            failures.append(
                f"{stage}: receipt is missing household_type_counts or households."
            )
        else:
            total = int(sum(int(value) for value in counts.values()))
            details["household_type_counts"] = {
                str(key): int(value) for key, value in counts.items()
            }
            details["households"] = int(households)
            if total != int(households) or evidence.get("partition_closes") is not True:
                failures.append(
                    f"{stage}: household-type partition covers {total} of "
                    f"{int(households)} households."
                )
    weighted = evidence.get("household_type_weighted")
    if isinstance(weighted, Mapping):
        details["household_type_weighted"] = {
            str(key): float(value) for key, value in weighted.items()
        }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


def _bus_travel_facts_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The NTS bus-travel stage reproduces the published incidence and trip rates.

    Fact checks on the ``nts_bus_travel`` receipts, every published value
    recomputed here from the vendored rows the stage declares (never taken
    from the receipt): the frame's prior-weighted share of persons who use
    a local bus at least yearly must sit within ``maximum_user_share_deviation``
    (points) of the vendored NTS0313 all-ages share, and the frame's mean
    local-bus trips per person per series within ``maximum_trip_rate_deviation``
    (relative) of the vendored NTS0303 rate of the declared year. The receipt
    must name its frequency source; a missing block fails closed.
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.nts_bus_travel import (
        BAND_IDS,
        NON_USER_BAND,
        SERIES,
        published_band_shares,
        published_trip_rates,
    )

    check = "bus_travel_facts"
    incidence = _mapping(evidence.get("incidence"), label=f"{stage}.incidence")
    trip_rates = _mapping(evidence.get("trip_rates"), label=f"{stage}.trip_rates")
    share_tolerance = _finite_number(
        parameters.get("maximum_user_share_deviation"),
        label=f"{stage}.maximum_user_share_deviation",
    )
    rate_tolerance = _finite_number(
        parameters.get("maximum_trip_rate_deviation"),
        label=f"{stage}.maximum_trip_rate_deviation",
    )
    period_value = parameters.get("trip_rates_period_value")
    if not isinstance(period_value, int) or isinstance(period_value, bool):
        raise ValueError(
            f"{stage}: bus_travel_facts declares no trip_rates_period_value."
        )
    spec_stage = load_country_spec("uk").sources.stage_map()[stage]
    declared_band = next(
        (
            dict(op.parameters)
            for op in spec_stage.operations
            if op.kind == "impute_bus_use_band"
        ),
        None,
    )
    if declared_band is None:
        raise ValueError(f"{stage}: declares no impute_bus_use_band operation.")
    if int(declared_band.get("trip_rates_period_value", -1)) != period_value:
        raise ValueError(
            f"{stage}: the gate's trip_rates_period_value {period_value} differs from "
            f"the stage's declared {declared_band.get('trip_rates_period_value')!r}."
        )
    failures: list[str] = []
    details: dict[str, object] = {
        "trip_rates_period_value": period_value,
        "maximum_user_share_deviation": share_tolerance,
        "maximum_trip_rate_deviation": rate_tolerance,
        "frequency_source": incidence.get("frequency_source"),
    }
    if incidence.get("frequency_source") not in ("interview_band", "published_shares"):
        failures.append(f"{stage}: the incidence receipt names no frequency source.")
    all_ages, _older, _receipt = published_band_shares(spec_stage)
    published_user = 1.0 - float(all_ages[BAND_IDS[NON_USER_BAND]])
    achieved_user = incidence.get("person_user_share")
    if not isinstance(achieved_user, int | float):
        failures.append(f"{stage}: the incidence receipt carries no person_user_share.")
    else:
        details["user_share"] = {
            "published": published_user,
            "achieved": float(achieved_user),
        }
        if abs(float(achieved_user) - published_user) > share_tolerance:
            failures.append(
                f"{stage}: local-bus user share {float(achieved_user):.4f} is not the "
                f"published {published_user:.4f} (tolerance {share_tolerance} points)."
            )
    published_rates = published_trip_rates(declared_band)
    frame_rates = _mapping(
        trip_rates.get("frame_trips_per_person"),
        label=f"{stage}.frame_trips_per_person",
    )
    recorded = _mapping(
        trip_rates.get("published_trips_per_person"),
        label=f"{stage}.published_trips_per_person",
    )
    details["trip_rates"] = {}
    for series in SERIES:
        published = float(published_rates[series])
        if not isinstance(recorded.get(series), int | float) or abs(
            float(recorded[series]) - published
        ) > 1e-9 * max(1.0, published):
            failures.append(
                f"{stage}: the receipt's published {series} rate "
                f"{recorded.get(series)!r} is not the vendored {published}."
            )
        achieved = frame_rates.get(series)
        if not isinstance(achieved, int | float):
            failures.append(f"{stage}: the receipt carries no frame {series} rate.")
            continue
        deviation = float(achieved) / published - 1.0 if published > 0 else None
        details["trip_rates"][series] = {
            "published": published,
            "achieved": float(achieved),
            "relative_deviation": deviation,
        }
        if deviation is None or abs(deviation) > rate_tolerance:
            failures.append(
                f"{stage}: frame {series} trips per person {float(achieved):.3f} "
                f"deviate {deviation!r} from the published {published:.3f}, above "
                f"the tolerance {rate_tolerance}."
            )
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _bus_pricing_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The lcfs bus-fare pricing used the published yields and translations.

    Fact checks on the lcfs ``bus_pricing`` receipt, every published value
    recomputed here from the vendored rows the stage declares (never taken
    from the receipt): for every declared area the receipts, boardings,
    concessionary journeys, trips per person and population, and the
    boardings-per-trip and yield factors derived from them, must equal the
    receipt's to ``maximum_relative_deviation``, as must the fares-index factor
    that re-prices each fiscal-year yield to the declared calendar year
    (microcosm#1113); the unpriced regions must be the declared ones; and the
    receipt must state that the chain conditioned on the raw draw. The frame-implied boardings against the published ones
    are reported, not fenced: that ratio is the survey-versus-admin reading
    the calibration targets then act on (microcosm#930).
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.bus_fare_pricing import bus_fare_prices
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_VENDORED_RESOURCES,
        bus_pricing_operation,
    )

    check = "bus_pricing"
    receipt = _mapping(evidence.get("bus_pricing"), label=f"{stage}.bus_pricing")
    tolerance = _finite_number(
        parameters.get("maximum_relative_deviation"),
        label=f"{stage}.maximum_relative_deviation",
    )
    declared = bus_pricing_operation(load_country_spec("uk").sources.stage_map()[stage])
    if declared is None:
        raise ValueError(f"{stage}: declares no price_bus_journeys operation.")
    prices = bus_fare_prices(declared, allowed_resources=UK_LCFS_VENDORED_RESOURCES)
    failures: list[str] = []
    details: dict[str, object] = {
        "maximum_relative_deviation": tolerance,
        "areas_fact_checked": 0,
        "frame_implied_over_published_boardings": {},
    }
    if receipt.get("chain_conditioned_on") != "raw_draw":
        failures.append(f"{stage}: the chain did not condition on the raw draw.")
    if sorted(str(r) for r in receipt.get("unpriced_regions", ())) != sorted(
        prices.unpriced_regions
    ):
        failures.append(
            f"{stage}: unpriced regions {receipt.get('unpriced_regions')!r} are not "
            f"the declared {sorted(prices.unpriced_regions)}."
        )
    recorded = _mapping(receipt.get("prices"), label=f"{stage}.bus_pricing.prices")
    expected = {
        "london_series": prices.london,
        **{a.label: a for a in prices.other_by_region.values()},
    }

    def _close(observed: object, value: float) -> bool:
        return isinstance(observed, int | float) and abs(float(observed) - value) <= (
            tolerance * max(1.0, abs(value))
        )

    for label, area in expected.items():
        block = recorded.get(label)
        if not isinstance(block, Mapping):
            failures.append(f"{stage}: the receipt prices no area {label!r}.")
            continue
        for key, value in (
            ("boardings_per_trip", area.boardings_per_trip),
            ("yield_per_fare_paying_boarding", area.yield_per_fare_paying_boarding),
            ("calendar_price_factor", area.calendar_price_factor),
            ("fare_per_trip", area.fare_per_trip),
            ("concessionary_boarding_share", area.concessionary_boarding_share),
        ):
            if not _close(block.get(key), value):
                failures.append(
                    f"{stage}: {label} {key} {block.get(key)!r} is not the vendored "
                    f"{value}."
                )
        for key, value in (
            ("receipts", area.receipts),
            ("boardings", area.boardings),
            ("concessionary", area.concessionary_boardings),
            ("trips_per_person", area.trips_per_person),
        ):
            inner = block.get(key)
            observed = inner.get("value") if isinstance(inner, Mapping) else None
            if not _close(observed, value):
                failures.append(
                    f"{stage}: {label} {key} {observed!r} is not the vendored {value}."
                )
        population = block.get("population")
        observed = population.get("value") if isinstance(population, Mapping) else None
        if not _close(observed, area.population):
            failures.append(
                f"{stage}: {label} population {observed!r} is not the vendored "
                f"{area.population}."
            )
        details["areas_fact_checked"] = int(details["areas_fact_checked"]) + 1
    by_area = receipt.get("by_area")
    if isinstance(by_area, Mapping):
        for label, entry in by_area.items():
            if isinstance(entry, Mapping):
                details["frame_implied_over_published_boardings"][str(label)] = (
                    entry.get("frame_implied_over_published_boardings")
                )
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _consumption_basis_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Every LCFS spend column is on the declared base year's prices.

    Checks on the receipts of the steps that set the spend levels
    (microcosm#1113). The donor aging must end at the declared year and carry
    every diary spend column from the April-to-March diary year, placed on
    the calendar-year index at three quarters and one quarter, not by a full
    year's step, which would land a quarter past the calendar year; each
    column's recorded factor must be its destination level over its placed
    level. The energy prices' and the energy level's periods, the bus prices'
    re-pricing year and the road-fuel level's period must all be the declared
    calendar year. policyengine-uk can then project every column from the
    H5's year with no per-column bases. A step whose receipt is absent fails
    the check.
    """

    from microcosm.build.uk_runtime.donor_aging import UK_FISCAL_YEAR_CALENDAR_WEIGHTS
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_DIARY_PRICE_COLUMNS,
    )

    check = "consumption_basis"
    period_type = str(parameters.get("period_type") or "")
    if period_type != "calendar_year":
        raise ValueError(f"{stage}: the spend basis must be a calendar year.")
    period_value = parameters.get("period_value")
    if isinstance(period_value, bool) or not isinstance(period_value, int):
        raise ValueError(f"{stage}: period_value must be an integer year.")
    expected = (period_type, period_value)
    failures: list[str] = []
    found: dict[str, object] = {}

    def receipt(key: str) -> Mapping[str, object] | None:
        value = evidence.get(key)
        if not isinstance(value, Mapping):
            failures.append(f"{stage}: the stage recorded no {key} receipt.")
            return None
        return value

    def period_of(block: Mapping[str, object]) -> tuple[object, object]:
        return (block.get("period_type"), block.get("period_value"))

    def number(value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    aging = receipt("donor_aging")
    if aging is not None:
        if aging.get("to_period") != period_value:
            failures.append(
                f"{stage}: the donor aging moves the diary to "
                f"{aging.get('to_period')!r}, not {period_value}."
            )
        lineage = aging.get("lineage")
        lineage = lineage if isinstance(lineage, Mapping) else {}
        legs: dict[str, Mapping[str, object]] = {}
        groups = aging.get("groups")
        for group in groups if isinstance(groups, list) else []:
            if not isinstance(group, Mapping):
                continue
            group_lineage = lineage.get(group.get("group"))
            group_lineage = group_lineage if isinstance(group_lineage, Mapping) else {}
            if len(group_lineage) != 1:
                continue
            (leg,) = group_lineage.values()
            if not isinstance(leg, Mapping):
                continue
            for member in group.get("members") or ():
                legs[str(member)] = leg
        full_step: list[str] = []
        off_bridge_weights: list[str] = []
        off_destination: list[str] = []
        off_factor: list[str] = []
        for column in UK_LCFS_DIARY_PRICE_COLUMNS:
            leg = legs.get(column)
            placed = leg.get("from") if leg is not None else None
            if not isinstance(placed, Mapping) or "fiscal_years" not in placed:
                full_step.append(column)
                continue
            bridge = placed.get("fiscal_year_bridge")
            bridge = bridge if isinstance(bridge, Mapping) else {}
            weights = (bridge.get("start_year_weight"), bridge.get("next_year_weight"))
            if weights != UK_FISCAL_YEAR_CALENDAR_WEIGHTS:
                off_bridge_weights.append(column)
            destination = leg.get("to")
            destination = destination if isinstance(destination, Mapping) else {}
            if destination.get("calendar_year") != period_value:
                off_destination.append(column)
            before = number(placed.get("level"))
            after = number(destination.get("level"))
            factor = number(leg.get("factor"))
            if (
                before is None
                or after is None
                or factor is None
                or before <= 0
                or abs(factor - after / before) > 1e-9 * max(1.0, abs(factor))
            ):
                off_factor.append(column)
        bridged = not (full_step or off_bridge_weights or off_destination)
        found["donor_aging"] = (
            "calendar_year" if bridged else "fiscal_year",
            aging.get("to_period"),
        )
        if full_step:
            failures.append(
                f"{stage}: the donor aging does not carry {full_step} from "
                "the April-to-March diary year, so a full year's step leaves "
                f"them a quarter past calendar {period_value}."
            )
        if off_bridge_weights:
            failures.append(
                f"{stage}: the donor aging places the diary year of "
                f"{off_bridge_weights} on the calendar-year index at other "
                f"weights than {UK_FISCAL_YEAR_CALENDAR_WEIGHTS}."
            )
        if off_destination:
            failures.append(
                f"{stage}: the donor aging moves {off_destination} to another "
                f"year than calendar {period_value}."
            )
        if off_factor:
            failures.append(
                f"{stage}: the donor aging's recorded factor is not after / base "
                f"for {off_factor}."
            )
    energy = receipt("energy_pricing")
    if energy is not None:
        level = energy.get("level")
        level = level if isinstance(level, Mapping) else {}
        found["energy_prices"] = period_of(energy)
        found["energy_level"] = period_of(level)
        for label, observed in (
            ("energy prices", found["energy_prices"]),
            ("energy level", found["energy_level"]),
        ):
            if observed != expected:
                failures.append(
                    f"{stage}: the {label} are for {observed}, not {expected}."
                )
    bus = receipt("bus_pricing")
    if bus is not None:
        found["bus_prices"] = bus.get("price_year")
        if bus.get("price_year") != period_value:
            failures.append(
                f"{stage}: bus fares are priced for {bus.get('price_year')!r}, not "
                f"{period_value}."
            )
    fuel = receipt("road_fuel_level")
    if fuel is not None:
        found["road_fuel_level"] = period_of(fuel)
        if period_of(fuel) != expected:
            failures.append(
                f"{stage}: the road-fuel level is for {period_of(fuel)}, not {expected}."
            )
    details = {"period": list(expected), "steps": found}
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _division_levelling_factors(
    stage: str,
    levelling: object,
    declared: Mapping[str, object],
    failures: list[str],
) -> dict[str, float]:
    """Check the receipt's division levelling against the declaration.

    Returns each division's factor (none where the stage declares no
    levelling), appending a failure for a missing or undeclared levelling, a
    rule or division list other than the declared one, a factor outside
    [0, 1], or a division that moves though it is not above the shared ratio.
    """

    expected = declared.get("level_division_excess")
    if expected is None:
        if levelling is not None:
            failures.append(
                f"{stage}: records a division levelling the stage does not declare."
            )
        return {}
    if not isinstance(levelling, Mapping):
        failures.append(
            f"{stage}: records no division levelling; the stage declares "
            f"{expected['rule']!r}."
        )
        return {}
    if (levelling.get("rule"), levelling.get("basis")) != (
        expected["rule"],
        expected["basis"],
    ):
        failures.append(
            f"{stage}: levels the divisions by {levelling.get('rule')!r} on "
            f"{levelling.get('basis')!r}, not the declared levelling."
        )
    shared = _finite_number(
        levelling.get("shared_ratio"), label=f"{stage}.division_levelling.shared_ratio"
    )
    if not shared > 0:
        failures.append(
            f"{stage}: the divisions' shared ratio {shared} is not positive."
        )
    divisions = _mapping(
        levelling.get("divisions"), label=f"{stage}.division_levelling.divisions"
    )
    if sorted(divisions) != sorted(expected["divisions"]):
        failures.append(
            f"{stage}: levels {sorted(divisions)}, not the declared "
            f"{sorted(expected['divisions'])}."
        )
    factors: dict[str, float] = {}
    for division, entry in divisions.items():
        entry = _mapping(entry, label=f"{stage}.division_levelling.{division}")
        factor = _finite_number(
            entry.get("factor"), label=f"{stage}.division_levelling.{division}.factor"
        )
        ratio = entry.get("ratio")
        if not 0.0 <= factor <= 1.0:
            failures.append(
                f"{stage}: {division} levelling factor {factor} is not in [0, 1]."
            )
        if factor != 1.0 and (
            ratio is None
            or _finite_number(
                ratio, label=f"{stage}.division_levelling.{division}.ratio"
            )
            <= shared
        ):
            failures.append(
                f"{stage}: {division} moves by {factor} though its ratio {ratio!r} "
                f"is not above the shared {shared}."
            )
        factors[str(division)] = factor
    return factors


#: The donors the decile_fit gate may hold the frame's shape to, each with the
#: receipt field that carries the shape against it and its name in a failure.
_DECILE_FIT_SHAPE_REFERENCES: Mapping[str, tuple[str, str]] = {
    "reweighted_donor": ("reweighted_shape", "reweighted donor's"),
    "donor": ("shape", "donor's"),
}


def _decile_fit_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Each income decile's spending keeps the donor's shape (microcosm#1717).

    Reads the lcfs ``decile_fit`` receipt: the frame's total spending per
    household over the donor's, in each decile, over the same ratio pooled
    over the reference deciles. ``shape_reference`` names the donor the frame
    is held to: ``reweighted_donor``, the donor reweighted within each decile
    to the frame's household mix, so that the two surveys' mixes move no
    shape, or ``donor``, the donor as surveyed. A decile among ``deciles``
    whose shape leaves 1 by more than ``maximum_shape_deviation``, or that is
    withheld or missing, fails. Decile 10 rests on incomes beyond the donor's
    and is reported, not checked. The battery declares the gate diagnostic:
    it warns and blocks no release.
    """

    check = "decile_fit"
    receipt = _mapping(evidence.get("decile_fit"), label=f"{stage}.decile_fit")
    reference = parameters.get("shape_reference")
    if reference not in _DECILE_FIT_SHAPE_REFERENCES:
        raise ValueError(
            f"{stage}.shape_reference must be one of "
            f"{sorted(_DECILE_FIT_SHAPE_REFERENCES)}, not {reference!r}."
        )
    field, named = _DECILE_FIT_SHAPE_REFERENCES[str(reference)]
    maximum = _finite_number(
        parameters.get("maximum_shape_deviation"),
        label=f"{stage}.maximum_shape_deviation",
    )
    checked = [int(decile) for decile in parameters.get("deciles", range(1, 10))]
    rows = {
        int(row["decile"]): row
        for row in receipt.get("deciles", ())
        if isinstance(row, Mapping) and isinstance(row.get("decile"), int)
    }
    failures: list[str] = []
    shapes: dict[str, float] = {}
    for decile in checked:
        row = rows.get(decile)
        total = None if row is None else row.get("total")
        shape = total.get(field) if isinstance(total, Mapping) else None
        if not isinstance(shape, int | float) or not np.isfinite(float(shape)):
            failures.append(f"{stage}: decile {decile} has no spending shape.")
            continue
        shapes[str(decile)] = float(shape)
        if abs(float(shape) - 1.0) > maximum:
            failures.append(
                f"{stage}: decile {decile}'s spending is {float(shape):.3f} of the "
                f"{named} shape, outside 1 +/- {maximum}."
            )
    return GateResult(
        name="stage_health",
        passed=not failures,
        failures=tuple(failures),
        details={
            "stage": stage,
            "check": check,
            "shape_reference": reference,
            "shapes": shapes,
            "maximum_shape_deviation": maximum,
        },
    )


def _recomposed_totals_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Every recomposed COICOP total contains its levelled components.

    Checks on the ``recomposed_totals`` receipt (microcosm#1113): each total
    the stage declares keeps its own draw less the declared drawn parts and
    adds the declared levelled parts back, held to the declared
    ``maximum_total`` (microcosm#1164); no remainder is negative and no
    household's total is below its components; to
    ``maximum_relative_deviation``, the weighted remainder equals the drawn
    total less the drawn parts plus the floored mass, and the weighted total
    the remainder plus the components less the mass held at the maximum; and
    the published ONS heating-fuel spend is recomputed from the vendored rows
    through the stage's own declaration. Where the stage declares
    ``level_division_excess`` (microcosm#1278), the receipt carries the
    declared rule over the declared divisions, every factor is in [0, 1], no
    division at or below the shared ratio moves, and each recomposed total's
    remainder moves by its division's factor.
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        published_fuel_spend,
        recompose_from_remainder_operation,
    )

    check = "recomposed_totals"
    receipt = _mapping(
        evidence.get("recomposed_totals"), label=f"{stage}.recomposed_totals"
    )
    tolerance = _finite_number(
        parameters.get("maximum_relative_deviation"),
        label=f"{stage}.maximum_relative_deviation",
    )
    declared = recompose_from_remainder_operation(
        load_country_spec("uk").sources.stage_map()[stage]
    )
    if declared is None:
        raise ValueError(f"{stage}: declares no recompose_from_remainder operation.")
    parents = _mapping(
        receipt.get("parents"), label=f"{stage}.recomposed_totals.parents"
    )
    declared_parents = declared["parents"]
    failures: list[str] = []
    division_factors = _division_levelling_factors(
        stage, receipt.get("division_levelling"), declared, failures
    )
    if set(parents) != set(declared_parents):
        failures.append(
            f"{stage}: recomposed {sorted(parents)}, not the declared "
            f"{sorted(declared_parents)}."
        )
    for parent in sorted(set(parents) & set(declared_parents)):
        entry = _mapping(parents[parent], label=f"{stage}.recomposed_totals.{parent}")
        spec = declared_parents[parent]
        for key in ("drawn_subtracts", "components"):
            observed = entry.get(key)
            expected = spec[key]
            if (list(observed) if isinstance(observed, list | tuple) else observed) != (
                list(expected) if isinstance(expected, list | tuple) else expected
            ):
                failures.append(
                    f"{stage}: {parent} {key} {observed!r} is not the declared "
                    f"{expected!r}."
                )
        minimum = _finite_number(
            entry.get("minimum_remainder"), label=f"{stage}.{parent}.minimum_remainder"
        )
        if minimum < 0:
            failures.append(f"{stage}: {parent} has a negative remainder ({minimum}).")
        below = entry.get("rows_below_components")
        if isinstance(below, bool) or not isinstance(below, int) or below != 0:
            failures.append(
                f"{stage}: {below!r} households have {parent} below its components."
            )
        if entry.get("maximum_total") != declared.get("maximum_total"):
            failures.append(
                f"{stage}: {parent} is held to {entry.get('maximum_total')!r}, not "
                f"the declared maximum_total {declared.get('maximum_total')!r}."
            )
        held = entry.get("rows_held_at_maximum")
        if isinstance(held, bool) or not isinstance(held, int) or held < 0:
            failures.append(
                f"{stage}: {parent} records {held!r} rows held at the maximum."
            )

        def number(key: str, parent: str = parent, entry=entry) -> float:
            return _finite_number(entry.get(key), label=f"{stage}.{parent}.{key}")

        # The declared levelling of the divisions' excess (microcosm#1278)
        # scales a recomposed total's remainder by a factor in [0, 1].
        factor = (
            1.0 if entry.get("levelling_factor") is None else number("levelling_factor")
        )
        if not 0.0 <= factor <= 1.0:
            failures.append(
                f"{stage}: {parent} levelling factor {factor} is not in [0, 1]."
            )
        if factor != division_factors.get(parent, 1.0):
            failures.append(
                f"{stage}: {parent} levelling factor {factor} is not its "
                f"division's {division_factors.get(parent, 1.0)}."
            )
        remainder = number("weighted_remainder")
        split = factor * (
            number("weighted_drawn_total")
            - number("weighted_drawn_subtracts")
            + number("weighted_floored_mass")
        )
        if abs(remainder - split) > tolerance * max(1.0, abs(remainder)):
            failures.append(
                f"{stage}: {parent} remainder {remainder} is not its draw less the "
                f"drawn parts plus the floored mass, at its levelling factor ({split})."
            )
        total = number("weighted_total")
        held_mass = number("weighted_held_mass")
        if held_mass < 0:
            failures.append(
                f"{stage}: {parent} records a negative held mass ({held_mass})."
            )
        parts = remainder + number("weighted_components") - held_mass
        if abs(total - parts) > tolerance * max(1.0, abs(total)):
            failures.append(
                f"{stage}: {parent} weighted total {total} is not its remainder plus "
                f"components less the mass held at the maximum ({parts})."
            )
    published = published_fuel_spend(declared)
    observed = _mapping(
        receipt.get("published_fuels"), label=f"{stage}.published_fuels"
    )
    observed_classes = observed.get("classes")
    published_keys = ("coicop", "concept", "column", "source_record_id", "value")
    if (
        not isinstance(observed_classes, list)
        or [
            {key: entry.get(key) for key in published_keys}
            for entry in observed_classes
            if isinstance(entry, Mapping)
        ]
        != published["classes"]
        or observed.get("total") != published["total"]
    ):
        failures.append(
            f"{stage}: the published fuel spend {observed.get('total')!r} is not the "
            f"vendored {published['total']}."
        )
    details = {
        "maximum_relative_deviation": tolerance,
        "parents": sorted(parents),
        "published_fuels_total": published["total"],
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _road_fuel_incidence_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Every household the fuel flag marks carries road fuel after the redraw.

    Checks on the ``road_fuel_incidence`` receipt (microcosm#1113): the redraw
    ran with the stage's declared rule, seed, salt and trees; no flagged
    household is left at zero and no unflagged household carries fuel; the
    total model fitted the positive-only regime; and the chain's zero share
    among flagged households, the diary artefact the step corrects, is at most
    ``maximum_flagged_zero_share`` (a larger share would mean the chain, not
    the two-week diary, is at fault).
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_ROAD_FUEL_TOTAL,
        road_fuel_incidence_operation,
    )

    check = "road_fuel_incidence"
    receipt = _mapping(
        evidence.get("road_fuel_incidence"), label=f"{stage}.road_fuel_incidence"
    )
    maximum_zero_share = _finite_number(
        parameters.get("maximum_flagged_zero_share"),
        label=f"{stage}.maximum_flagged_zero_share",
    )
    declared = road_fuel_incidence_operation(
        load_country_spec("uk").sources.stage_map()[stage]
    )
    if declared is None:
        raise ValueError(f"{stage}: declares no redraw_zero_road_fuel operation.")
    failures: list[str] = []
    for key in ("rule", "seed", "salt", "n_estimators"):
        if receipt.get(key) != declared.get(key):
            failures.append(
                f"{stage}: the redraw ran with {key} {receipt.get(key)!r}, not the "
                f"declared {declared.get(key)!r}."
            )
    for key in ("flagged_zero_after", "unflagged_with_fuel"):
        value = receipt.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value != 0:
            failures.append(f"{stage}: {key} is {value!r}, not 0.")
    zero_before = receipt.get("flagged_zero_before")
    if isinstance(zero_before, bool) or not isinstance(zero_before, int):
        failures.append(f"{stage}: flagged_zero_before {zero_before!r} is not a count.")
    elif zero_before > 0:
        regimes = receipt.get("regimes")
        regime = (
            regimes.get(UK_LCFS_ROAD_FUEL_TOTAL)
            if isinstance(regimes, Mapping)
            else None
        )
        if regime != "positive_only":
            failures.append(
                f"{stage}: the road-fuel total fitted regime {regime!r}, not "
                "'positive_only'."
            )
    share = _finite_number(
        receipt.get("flagged_zero_share_before"),
        label=f"{stage}.flagged_zero_share_before",
    )
    if not 0.0 <= share <= maximum_zero_share:
        failures.append(
            f"{stage}: the chain left {share:.4f} of flagged households at zero road "
            f"fuel, outside [0, {maximum_zero_share}]."
        )
    details = {
        "maximum_flagged_zero_share": maximum_zero_share,
        "flagged_households": receipt.get("flagged_households"),
        "flagged_zero_before": zero_before,
        "flagged_zero_share_before": share,
        "mean_positive_before": receipt.get("mean_positive_before"),
        "mean_redrawn": receipt.get("mean_redrawn"),
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _road_fuel_level_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The road-fuel step levelled petrol plus diesel to the published ONS spend.

    Fact checks on the ``road_fuel_level`` receipt (microcosm#1113): the ONS
    COICOP 07.2.2 level is recomputed here from the vendored row through the
    stage's own declaration (never taken from the receipt) and must equal the
    receipt's; the levelled prior-weighted total must equal the published
    spend less the donor's other-fuels share, and the factor must reproduce it
    from the drawn total, to ``maximum_relative_deviation``. The other-fuels
    share comes from the licensed LCFS donor, so it is bounded, not recomputed:
    it must lie in [0, ``maximum_other_fuels_share``].

    A declared ``mix_rule`` (microcosm#1095 B3, K) levels each fuel to the
    level times its household-paid share: each fuel's levelled total must be
    the level times the share recomputed here from the vendored litres,
    cars shares and pump prices, with the receipt's household-paid shares of
    car miles, which come from the licensed NTS and so are bounded to (0, 1],
    not recomputed; the receipt's own mix must match it.
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_ROAD_FUEL_COLUMNS,
        road_fuel_household_mix,
        road_fuel_level,
        road_fuel_level_operation,
    )

    check = "road_fuel_level"
    receipt = _mapping(
        evidence.get("road_fuel_level"), label=f"{stage}.road_fuel_level"
    )
    tolerance = _finite_number(
        parameters.get("maximum_relative_deviation"),
        label=f"{stage}.maximum_relative_deviation",
    )
    maximum_other = _finite_number(
        parameters.get("maximum_other_fuels_share"),
        label=f"{stage}.maximum_other_fuels_share",
    )
    spec_stage = load_country_spec("uk").sources.stage_map()[stage]
    declared = road_fuel_level_operation(spec_stage)
    if declared is None:
        raise ValueError(f"{stage}: declares no level_road_fuel operation.")
    share = _finite_number(
        receipt.get("other_fuels_share"), label=f"{stage}.other_fuels_share"
    )
    failures: list[str] = []
    if not 0.0 <= share <= maximum_other:
        failures.append(
            f"{stage}: other-fuels share {share} is outside [0, {maximum_other}]."
        )
        share = min(max(share, 0.0), maximum_other)
    level = road_fuel_level(declared, other_fuels_share=share)

    def _close(observed: object, value: float) -> bool:
        return isinstance(observed, int | float) and abs(float(observed) - value) <= (
            tolerance * max(1.0, abs(value))
        )

    for key, value in (("published", level.published), ("level", level.level)):
        if not _close(receipt.get(key), value):
            failures.append(
                f"{stage}: road-fuel {key} {receipt.get(key)!r} is not the vendored "
                f"{value}."
            )
    if receipt.get("source_record_id") != level.receipt["source_record_id"]:
        failures.append(
            f"{stage}: the receipt names {receipt.get('source_record_id')!r}, not the "
            f"declared row {level.receipt['source_record_id']!r}."
        )
    if not _close(receipt.get("frame_after"), level.level):
        failures.append(
            f"{stage}: the levelled road-fuel total {receipt.get('frame_after')!r} is "
            f"not the level {level.level}."
        )
    before = receipt.get("frame_before")
    factor = receipt.get("factor")
    if not (
        isinstance(before, int | float)
        and isinstance(factor, int | float)
        and _close(float(before) * float(factor), level.level)
    ):
        failures.append(
            f"{stage}: factor {factor!r} times the drawn total {before!r} does not "
            f"reproduce the level {level.level}."
        )
    details = {
        "maximum_relative_deviation": tolerance,
        "published": level.published,
        "other_fuels_share": share,
        "level": level.level,
        "factor": factor,
        "petrol_share_of_level": receipt.get("petrol_share_of_level"),
    }
    if declared.get("mix_rule") is not None:
        mix = _mapping(receipt.get("mix"), label=f"{stage}.road_fuel_level.mix")
        nts = _mapping(
            _mapping(mix.get("nts"), label=f"{stage}.road_fuel_level.mix.nts").get(
                "fuels"
            ),
            label=f"{stage}.road_fuel_level.mix.nts.fuels",
        )
        paid: dict[str, float] = {}
        for column in UK_LCFS_ROAD_FUEL_COLUMNS:
            value = _finite_number(
                _mapping(nts.get(column), label=f"{stage}.{column}").get(
                    "household_paid_share"
                ),
                label=f"{stage}.{column}.household_paid_share",
            )
            if not 0.0 < value <= 1.0:
                failures.append(
                    f"{stage}: the household-paid {column} share {value} is outside "
                    "(0, 1]."
                )
                value = min(max(value, 1e-12), 1.0)
            paid[column] = value
        expected, _ = road_fuel_household_mix(spec_stage, paid)
        fuels = _mapping(mix.get("fuels"), label=f"{stage}.road_fuel_level.mix.fuels")
        after = _mapping(
            mix.get("frame_after"), label=f"{stage}.road_fuel_level.mix.frame_after"
        )
        for column in UK_LCFS_ROAD_FUEL_COLUMNS:
            observed = _mapping(fuels.get(column), label=f"{stage}.{column}").get("mix")
            if not _close(observed, expected[column]):
                failures.append(
                    f"{stage}: the receipt's {column} mix {observed!r} is not the "
                    f"recomputed {expected[column]}."
                )
            if not _close(after.get(column), level.level * expected[column]):
                failures.append(
                    f"{stage}: the levelled {column} total {after.get(column)!r} is not "
                    f"the level times its household-paid share, "
                    f"{level.level * expected[column]}."
                )
        details["household_paid_share"] = paid
        details["household_mix"] = expected
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _excise_quantities_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The excise step gave the frame the published quantities (microcosm#1359).

    Fact checks on the ``excise_quantities`` and ``excise_shares`` receipts:
    each engine input's published quantity (alcohol and tobacco clearances,
    gambling bases) is recomputed here from the vendored rows through the
    stage's own declaration (never taken from the receipt) and must equal the
    receipt's, its frame total at prior weights must equal it and the factor
    must reproduce it from the household spending, to
    ``maximum_relative_deviation``; an input is positive exactly where its
    spending is; each draught share written is the published ratio; the basis
    is the declared fiscal year over the engine's 52 weeks. The shares the
    spending comes from must have stayed in [0, 1] on the frame, each must
    rest on ``required_support_band`` donors, and the donor share whose
    published total sits beside its diary lines must be at most
    ``maximum_parent_residual_share``. A share the receipt withholds for
    resting on one or two donors is flagged unchecked, never failed (María's
    ruling of 2026-10-26).
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_EXCISE_SHARES,
        UK_PE_UK_WEEKS_IN_YEAR,
        excise_levels,
        excise_quantities_operation,
    )

    check = "excise_quantities"
    receipt = _mapping(
        evidence.get("excise_quantities"), label=f"{stage}.excise_quantities"
    )
    shares = _mapping(evidence.get("excise_shares"), label=f"{stage}.excise_shares")
    tolerance = _finite_number(
        parameters.get("maximum_relative_deviation"),
        label=f"{stage}.maximum_relative_deviation",
    )
    maximum_residual = _finite_number(
        parameters.get("maximum_parent_residual_share"),
        label=f"{stage}.maximum_parent_residual_share",
    )
    required_support = parameters.get("required_support_band")
    declared = excise_quantities_operation(
        load_country_spec("uk").sources.stage_map()[stage]
    )
    if declared is None:
        raise ValueError(f"{stage}: declares no level_excise_quantities operation.")
    resolved = excise_levels(declared)
    levels, volume = resolved.quantities, resolved.volume

    def _close(observed: object, value: float) -> bool:
        return isinstance(observed, int | float) and abs(float(observed) - value) <= (
            tolerance * max(1.0, abs(value))
        )

    failures: list[str] = []
    for key, value in (
        ("period_type", "fiscal_year"),
        ("period_value", int(declared["period_value"])),
        ("weeks_per_year", UK_PE_UK_WEEKS_IN_YEAR),
    ):
        if receipt.get(key) != value:
            failures.append(
                f"{stage}: the excise receipt's {key} {receipt.get(key)!r} is not "
                f"{value!r}."
            )
    if receipt.get("alcohol_volume_weights") != dict(volume.receipt):
        failures.append(
            f"{stage}: the alcohol volume weights {receipt.get('alcohol_volume_weights')!r} "
            f"are not the declared {dict(volume.receipt)!r}."
        )
    outputs = _mapping(
        receipt.get("outputs"), label=f"{stage}.excise_quantities.outputs"
    )
    if set(outputs) != set(levels):
        failures.append(
            f"{stage}: the excise receipt levels {sorted(outputs)}, not the declared "
            f"{sorted(levels)}."
        )
    keys = _mapping(receipt.get("keys"), label=f"{stage}.excise_quantities.keys")
    for column, level in levels.items():
        entry = outputs.get(column)
        if not isinstance(entry, Mapping):
            continue
        for key, value in (
            ("published", float(level.receipt["published"])),
            ("annual_level", level.annual),
        ):
            if not _close(entry.get(key), value):
                failures.append(
                    f"{stage}: {column} {key} {entry.get(key)!r} is not the vendored "
                    f"{value}."
                )
        if entry.get("source_record_id") != level.receipt["source_record_id"]:
            failures.append(
                f"{stage}: {column} names {entry.get('source_record_id')!r}, not the "
                f"declared row {level.receipt['source_record_id']!r}."
            )
        if not _close(entry.get("frame_annual_total"), level.annual):
            failures.append(
                f"{stage}: the frame's {column} {entry.get('frame_annual_total')!r} is "
                f"not the level {level.annual}."
            )
        before, factor = entry.get("key_total"), entry.get("factor")
        if not (
            isinstance(before, int | float)
            and isinstance(factor, int | float)
            and _close(float(before) * float(factor), level.annual)
        ):
            failures.append(
                f"{stage}: {column}'s factor {factor!r} times its spending {before!r} "
                f"does not reproduce the level {level.annual}."
            )
        spenders = keys.get(str(entry.get("key")))
        if not (
            isinstance(spenders, Mapping)
            and entry.get("positive_share") == spenders.get("positive_share")
        ):
            failures.append(
                f"{stage}: {column} is positive on a share {entry.get('positive_share')!r} "
                "of households, not exactly where its spending is."
            )
    draught = receipt.get("draught_shares")
    if not isinstance(draught, Mapping) or set(draught) != set(resolved.draught):
        failures.append(
            f"{stage}: the excise receipt writes draught shares "
            f"{sorted(draught) if isinstance(draught, Mapping) else draught!r}, not "
            f"the declared {sorted(resolved.draught)}."
        )
    else:
        for column, published in resolved.draught.items():
            written = (
                draught[column].get("share")
                if isinstance(draught[column], Mapping)
                else None
            )
            if not _close(written, float(published["share"])):
                failures.append(
                    f"{stage}: {column} {written!r} is not the vendored "
                    f"{published['share']}."
                )
    if set(shares) != set(UK_LCFS_EXCISE_SHARES):
        failures.append(
            f"{stage}: the excise_shares receipt names {sorted(shares)}, not "
            f"{sorted(UK_LCFS_EXCISE_SHARES)}."
        )
    unchecked_residuals: list[str] = []
    for name in UK_LCFS_EXCISE_SHARES:
        entry = shares.get(name)
        if not isinstance(entry, Mapping):
            continue
        frame = entry.get("frame") or {}
        donor = entry.get("donor") or {}
        if frame.get("draws_outside_unit_interval") != 0:
            failures.append(f"{stage}: some {name} draws left [0, 1].")
        if donor.get("positive_support") != required_support:
            failures.append(
                f"{stage}: {name} rests on {donor.get('positive_support')!r} donors, "
                f"not {required_support!r}."
            )
        residual = donor.get("total_beside_lines")
        if residual == UK_WITHHELD:
            unchecked_residuals.append(name)
        elif isinstance(residual, int | float) and residual > maximum_residual:
            failures.append(
                f"{stage}: a weighted {residual} of donors carry a published total "
                f"beside {name}'s lines, above {maximum_residual}."
            )
    details = {
        "maximum_relative_deviation": tolerance,
        "levels": {column: level.annual for column, level in levels.items()},
        "alcohol_volume_weights": dict(volume.receipt),
        "residuals_unchecked_small_cells": unchecked_residuals,
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _gambling_participation_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The gambling keys reached published participation (microcosm#1359).

    Fact checks on the ``gambling_participation`` receipt: each key's adult
    rates are recomputed here from the vendored rows through the stage's own
    declaration (never taken from the receipt) and must equal the receipt's
    to ``maximum_relative_deviation``, and the receipt's settings (theta, the
    occasional stake share, the strata, the propensity, the seed and the
    salt) must be the declared ones. Per key, each stratum the receipt gives
    must sit within ``maximum_stratum_shortfall`` of its four-week target, and
    from there of its twelve-month target, or add nothing where the diary
    already passed a target; the national shares must reach the targets less
    that shortfall; no added household may lack a stake; the three classes'
    stake shares must sum to one; the scale that brings the added regular
    players' mean stake to the seen households' must lie inside
    ``amount_scale_bounds``, so a broken stake draw that the anchoring would
    otherwise hide fails; the propensity must rest on
    ``required_support_band`` donors; and the excise levelling must have
    shared the bases by the topped-up keys, so each key is positive on the
    twelve-month share. The receipt withholds a stratum with a cell on one or
    two source households, which the gate counts, and a key with such a cell
    nationally, which the gate names as unchecked: a small-cell rule flags and
    never stops a build (María's ruling of 2026-10-26).
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.gambling_participation import (
        UK_GAMBLING_PARTICIPATION_KEYS,
        gambling_participation_operation,
        participation_rates,
        participation_settings,
    )

    check = "gambling_participation"
    receipt = _mapping(
        evidence.get("gambling_participation"),
        label=f"{stage}.gambling_participation",
    )
    excise = _mapping(
        evidence.get("excise_quantities"), label=f"{stage}.excise_quantities"
    )
    tolerance = _finite_number(
        parameters.get("maximum_relative_deviation"),
        label=f"{stage}.maximum_relative_deviation",
    )
    shortfall = _finite_number(
        parameters.get("maximum_stratum_shortfall"),
        label=f"{stage}.maximum_stratum_shortfall",
    )
    required_support = parameters.get("required_support_band")
    scale_bounds = parameters.get("amount_scale_bounds")
    if not (
        isinstance(scale_bounds, list | tuple)
        and len(scale_bounds) == 2
        and all(
            isinstance(bound, int | float) and not isinstance(bound, bool)
            for bound in scale_bounds
        )
        and 0.0 < float(scale_bounds[0]) <= float(scale_bounds[1])
    ):
        raise ValueError(
            f"{stage}.amount_scale_bounds must be [low, high] with 0 < low <= high, "
            f"got {scale_bounds!r}."
        )
    low_scale, high_scale = (float(bound) for bound in scale_bounds)
    declared = gambling_participation_operation(
        load_country_spec("uk").sources.stage_map()[stage]
    )
    if declared is None:
        raise ValueError(
            f"{stage}: declares no top_up_gambling_participation operation."
        )
    settings = participation_settings(declared)
    facts = participation_rates(declared).receipt

    def _number(value: object) -> bool:
        return isinstance(value, int | float) and not isinstance(value, bool)

    def _close(observed: object, value: float) -> bool:
        return _number(observed) and abs(float(observed) - value) <= (
            tolerance * max(1.0, abs(value))
        )

    failures: list[str] = []
    if receipt.get("settings") != settings:
        failures.append(
            f"{stage}: the participation receipt's settings "
            f"{receipt.get('settings')!r} are not the declared {settings!r}."
        )
    recorded = _mapping(
        receipt.get("facts"), label=f"{stage}.gambling_participation.facts"
    )
    for name in (
        "resource",
        "concept",
        "period_type",
        "period_value",
        "geography_id",
        "rows_read",
    ):
        if recorded.get(name) != facts[name]:
            failures.append(
                f"{stage}: the participation facts' {name} {recorded.get(name)!r} "
                f"is not {facts[name]!r}."
            )
    recorded_rates = recorded.get("rates")
    for key, by_window in facts["rates"].items():
        for window, cells in by_window.items():
            for cell, value in cells.items():
                observed = (
                    ((recorded_rates or {}).get(key) or {}).get(window) or {}
                ).get(cell)
                if not _close(observed, value):
                    failures.append(
                        f"{stage}: {key}'s {window} rate for {cell} {observed!r} is "
                        f"not the vendored {value}."
                    )

    def _stratum(key: str, label: str, entry: Mapping[str, object]) -> list[str]:
        names = (
            "before",
            "regular_target",
            "after_regular",
            "annual_target",
            "after_annual",
        )
        if not all(_number(entry.get(name)) for name in names):
            return [f"{stage}: {key} stratum {label} gives no shares to check."]
        values = {name: float(entry[name]) for name in names}
        problems: list[str] = []
        for start, target, after in (
            ("before", "regular_target", "after_regular"),
            ("after_regular", "annual_target", "after_annual"),
        ):
            if values[start] >= values[target]:
                if not _close(values[after], values[start]):
                    problems.append(
                        f"{stage}: {key} stratum {label} was at {values[start]} past "
                        f"its {target} {values[target]} but moved to {values[after]}."
                    )
            elif abs(values[after] - values[target]) > shortfall:
                problems.append(
                    f"{stage}: {key} stratum {label}'s {after} {values[after]} is "
                    f"more than {shortfall} from its {target} {values[target]}."
                )
        return problems

    keys = _mapping(receipt.get("keys"), label=f"{stage}.gambling_participation.keys")
    levelled = _mapping(excise.get("keys"), label=f"{stage}.excise_quantities.keys")
    withheld_strata = 0
    withheld_keys: list[str] = []
    national: dict[str, object] = {}
    for key in UK_GAMBLING_PARTICIPATION_KEYS:
        entry = keys.get(key)
        if not isinstance(entry, Mapping):
            failures.append(f"{stage}: the participation receipt tops up no {key}.")
            continue
        if entry.get("added_without_stake") != 0:
            failures.append(
                f"{stage}: households of {entry.get('added_without_stake')!r} "
                f"source household(s) added to {key} carry no stake."
            )
        propensity = entry.get("propensity")
        support = (
            propensity.get("positive_support")
            if isinstance(propensity, Mapping)
            else None
        )
        if support != required_support:
            failures.append(
                f"{stage}: {key}'s fits rest on {support!r} donors, not "
                f"{required_support!r}."
            )
        strata = entry.get("strata")
        for label, stratum in strata.items() if isinstance(strata, Mapping) else ():
            if isinstance(stratum, Mapping) and stratum.get("withheld") is True:
                withheld_strata += 1
            elif isinstance(stratum, Mapping):
                failures.extend(_stratum(key, str(label), stratum))
            else:
                failures.append(f"{stage}: {key} stratum {label} is not an object.")
        if entry.get("withheld") is True:
            withheld_keys.append(key)
            continue
        for target, after in (
            ("regular_target", "after_regular"),
            ("annual_target", "after_annual"),
        ):
            if not (
                _number(entry.get(target))
                and _number(entry.get(after))
                and float(entry[after]) >= float(entry[target]) - shortfall
            ):
                failures.append(
                    f"{stage}: {key}'s {after} {entry.get(after)!r} falls short of its "
                    f"{target} {entry.get(target)!r}."
                )
        shares = entry.get("stake_shares")
        if not (
            isinstance(shares, Mapping)
            and set(shares) == {"seen", "added_regular", "added_occasional"}
            and all(_number(value) for value in shares.values())
            and _close(sum(float(value) for value in shares.values()), 1.0)
        ):
            failures.append(
                f"{stage}: {key}'s stake shares {shares!r} do not split its stakes."
            )
        scale = entry.get("amount_scale")
        if not (_number(scale) and low_scale <= float(scale) <= high_scale):
            failures.append(
                f"{stage}: {key}'s amount scale {scale!r} is outside "
                f"[{low_scale}, {high_scale}]: the donor's stake draws missed the "
                "seen households' mean by more than the bounds allow."
            )
        excise_key = levelled.get(key)
        positive = (
            excise_key.get("positive_share")
            if isinstance(excise_key, Mapping)
            else None
        )
        if not (
            _number(entry.get("after_annual"))
            and _close(positive, float(entry["after_annual"]))
        ):
            failures.append(
                f"{stage}: the excise levelling's {key} key is positive on {positive!r} "
                f"of households, not the topped-up {entry.get('after_annual')!r}."
            )
        national[key] = {
            name: entry.get(name)
            for name in (
                "regular_target",
                "after_regular",
                "annual_target",
                "after_annual",
            )
        }
    details = {
        "maximum_relative_deviation": tolerance,
        "maximum_stratum_shortfall": shortfall,
        "strata_withheld": withheld_strata,
        "keys_unchecked_small_cells": withheld_keys,
        "national": national,
    }
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _bus_support_pricing_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The ETB bus-support pricing used the published components per boarding.

    Fact checks on the ``bus_support_pricing`` receipt (microcosm#930): every
    declared support area's reimbursement, net support, boardings and
    concessionary boardings, and the per-boarding rates derived from them,
    are recomputed here from the vendored rows through the stage's own
    declaration (never taken from the receipt) and must equal the receipt's
    to ``maximum_relative_deviation``; the raw-draw regions must be the
    declared ones and the receipt must state that the pricing was applied on
    the chain's raw draw. The priced support against the published net
    support is reported, not fenced: the calibration targets act on it.
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.bus_support_pricing import (
        bus_support_factors,
        bus_support_pricing_operation,
    )
    from microcosm.build.uk_runtime.etb_services import (
        UK_ETB_SERVICES_VENDORED_RESOURCES,
    )

    check = "bus_support_pricing"
    receipt = _mapping(
        evidence.get("bus_support_pricing"), label=f"{stage}.bus_support_pricing"
    )
    tolerance = _finite_number(
        parameters.get("maximum_relative_deviation"),
        label=f"{stage}.maximum_relative_deviation",
    )
    declared = bus_support_pricing_operation(
        load_country_spec("uk").sources.stage_map()[stage]
    )
    if declared is None:
        raise ValueError(f"{stage}: declares no price_bus_support operation.")
    factors = bus_support_factors(
        declared, allowed_resources=UK_ETB_SERVICES_VENDORED_RESOURCES
    )
    failures: list[str] = []
    details: dict[str, object] = {
        "maximum_relative_deviation": tolerance,
        "areas_fact_checked": 0,
        "priced_over_published": {},
    }
    if receipt.get("applied") is not True or receipt.get("chain_conditioned_on") != (
        "raw_draw"
    ):
        failures.append(
            f"{stage}: the receipt does not state an applied pricing on the raw draw."
        )
    declared_raw = sorted(str(r) for r in declared.get("raw_draw_regions", ()))
    if sorted(str(r) for r in receipt.get("raw_draw_regions", ())) != declared_raw:
        failures.append(
            f"{stage}: raw-draw regions {receipt.get('raw_draw_regions')!r} are not "
            f"the declared {declared_raw}."
        )
    recorded = _mapping(
        receipt.get("by_area"), label=f"{stage}.bus_support_pricing.by_area"
    )

    def _close(observed: object, value: float) -> bool:
        return isinstance(observed, int | float) and abs(float(observed) - value) <= (
            tolerance * max(1.0, abs(value))
        )

    for label, block in factors.items():
        entry = recorded.get(label)
        if not isinstance(entry, Mapping):
            failures.append(f"{stage}: the receipt prices no support area {label!r}.")
            continue
        for key in (
            "reimbursement_per_concessionary_boarding",
            "other_support_per_boarding",
            "published_concessionary_boarding_share",
        ):
            if not _close(entry.get(key), float(block[key])):
                failures.append(
                    f"{stage}: {label} {key} {entry.get(key)!r} is not the vendored "
                    f"{block[key]}."
                )
        for key in ("reimbursement", "net_support", "boardings", "concessionary"):
            inner = entry.get(key)
            observed = inner.get("value") if isinstance(inner, Mapping) else None
            if not _close(observed, float(block[key]["value"])):
                failures.append(
                    f"{stage}: {label} {key} {observed!r} is not the vendored "
                    f"{block[key]['value']}."
                )
        ratio = entry.get("priced_over_published")
        details["priced_over_published"][label] = (
            float(ratio) if isinstance(ratio, int | float) else None
        )
        details["areas_fact_checked"] = int(details["areas_fact_checked"]) + 1
    missing = sorted(set(recorded) - set(factors))
    if missing:
        failures.append(f"{stage}: the receipt prices undeclared areas {missing}.")
    return (
        _fail(stage, check, failures, details)
        if failures
        else _pass(stage, check, details)
    )


def _property_components_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Landlords' receipts keep their invariants (microcosm#1106).

    No receipts below profit (the engine would read them as unknown), and no
    landlord placed in a band below their own profit. The walk fills every
    Table 13 band above the lowest to its share of the spine's landlords up to
    whole-person rounding: a band's mass sits within the declared multiple of
    its recorded rounding allowance, the weight of the person straddling each
    of its two boundaries (one straddler for an empty band), capped at twice
    the largest landlord weight. The open top band's profit multiplier stays below
    its declared cap; a multiplier at its floor of 1 is reported, not failed.
    The two row maxima are declared for one geographic clone; on ``K`` clones
    they are multiplied by the receipt's ``clone_count`` (microcosm#931).

    On ``K`` clones each clone's landlords are walked on their own
    (microcosm#1815), and the receipt's bands are clone 0's walk at one-clone
    weights. Its ``clones`` block gives what the other walks need held: the
    largest band error over its rounding allowance among every clone's
    bands, which must stay within the declared multiple; the bands with an
    error and no allowance, which must be none; and the largest top-band
    multiplier, which must stay below the cap. A receipt of more than one
    clone without the block is refused.
    """

    check = "property_components"
    receipts = _mapping(evidence.get("receipts"), label=f"{stage}.receipts")
    clone_count = _receipt_clone_count(evidence, label=stage)
    failures: list[str] = []
    maximum_below = int(parameters["maximum_rows_receipts_below_profit"])
    below = int(
        _finite_number(
            receipts.get("rows_receipts_below_profit"),
            label=f"{stage}.receipts.rows_receipts_below_profit",
        )
    )
    if below > maximum_below * clone_count:
        failures.append(
            f"{stage}: {below} rows carry receipts below profit "
            f"(allowed {_rows_allowed(maximum_below, clone_count)})."
        )
    maximum_above = int(parameters["maximum_rows_with_profit_above_band"])
    above = int(
        _finite_number(
            receipts.get("rows_with_profit_above_their_band"),
            label=f"{stage}.receipts.rows_with_profit_above_their_band",
        )
    )
    if above > maximum_above * clone_count:
        failures.append(
            f"{stage}: {above} landlords sit in a receipts band below their "
            f"profit (allowed {_rows_allowed(maximum_above, clone_count)})."
        )
    factor = _finite_number(
        parameters["maximum_band_error_in_boundary_weights"],
        label=f"{stage}.maximum_band_error_in_boundary_weights",
    )
    largest = _finite_number(
        receipts.get("largest_landlord_weight"),
        label=f"{stage}.receipts.largest_landlord_weight",
    )
    bands = receipts.get("bands_top_down")
    if not isinstance(bands, list) or not bands:
        raise ValueError(f"{stage}.receipts.bands_top_down must be a non-empty list.")
    errors = []
    for band in bands[:-1]:
        band = _mapping(band, label=f"{stage}.receipts.bands_top_down[]")
        target = _finite_number(
            band.get("target_landlords"), label=f"{stage} band target"
        )
        walked = _finite_number(
            band.get("walk_landlords_weight"), label=f"{stage} band mass"
        )
        # The stage's allowance is two straddlers' weights at most; a larger
        # reported allowance is capped rather than trusted.
        allowance = min(
            _finite_number(
                band.get("boundary_allowance_weight"),
                label=f"{stage} band rounding allowance",
            ),
            2.0 * largest,
        )
        error = abs(walked - target)
        errors.append(
            {
                "lower_bound": band.get("lower_bound"),
                "error_weight": error,
                "allowance_weight": allowance,
            }
        )
        if error > factor * allowance:
            failures.append(
                f"{stage}: the band from {band.get('lower_bound')} holds "
                f"{walked:.1f} landlords against {target:.1f}, beyond "
                f"{factor} x its rounding allowance {allowance:.1f}."
            )
    top = _mapping(bands[0], label=f"{stage}.receipts.bands_top_down[0]")
    multiplier = _finite_number(
        top.get("profit_multiplier"), label=f"{stage} top-band multiplier"
    )
    bounds = receipts.get("top_band_multiplier_bounds")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError(f"{stage}.receipts.top_band_multiplier_bounds must be a pair.")
    cap = _finite_number(bounds[1], label=f"{stage} top-band multiplier cap")
    if multiplier >= cap:
        failures.append(
            f"{stage}: the top band's profit multiplier {multiplier} reached its "
            f"cap {cap}; the receipts total is out of reach."
        )
    details: dict[str, object] = {
        "rows_receipts_below_profit": below,
        "rows_with_profit_above_their_band": above,
        "largest_landlord_weight": largest,
        "band_errors": errors,
        "top_band_multiplier": multiplier,
        "top_band_multiplier_cap": cap,
        "top_band_multiplier_at_floor": bool(top.get("multiplier_at_floor", False)),
    }
    if clone_count > 1:
        details["clone_count"] = clone_count
        clones = _mapping(receipts.get("clones"), label=f"{stage}.receipts.clones")
        ratio = _finite_number(
            clones.get("largest_band_error_in_boundary_weights"),
            label=f"{stage}.receipts.clones.largest_band_error_in_boundary_weights",
        )
        unallowed = int(
            _finite_number(
                clones.get("bands_with_an_error_and_no_allowance"),
                label=f"{stage}.receipts.clones.bands_with_an_error_and_no_allowance",
            )
        )
        most = _finite_number(
            clones.get("largest_top_band_profit_multiplier"),
            label=f"{stage}.receipts.clones.largest_top_band_profit_multiplier",
        )
        if ratio > factor or unallowed:
            failures.append(
                f"{stage}: a geographic clone's walk leaves a band beyond "
                f"{factor} x its rounding allowance."
            )
        if most >= cap:
            failures.append(
                f"{stage}: a geographic clone's top-band profit multiplier "
                f"reached its cap {cap}; the receipts total is out of reach."
            )
        details["clones"] = {
            "largest_band_error_in_boundary_weights": ratio,
            "bands_with_an_error_and_no_allowance": unallowed,
            "largest_top_band_profit_multiplier": most,
        }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


def _high_value_home_support_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The high-value home support split conserved mass and met its rule.

    microcosm#1240 fix 1: every region's owner households at or above the
    declared rank are copied the declared number of times at equal weight;
    the total household mass is conserved to the declared deviation. The
    split moves no value, so nothing distributional is held here; a copy
    placed in another constituency reads its home there
    (microcosm#1815), which the copies' area gate holds.

    The receipt prints its counts as every receipt after the clones does:
    distinct source households among geographic clone 0's rows, rounded
    (``receipt_counts.ReceiptCells``). A printed count still says whether a
    cell is empty, so the gate holds that every region with owner
    households selected some. The copies' count is held by the stage's own
    measure of the split frame, the copy rows off the declared rule, which
    must be zero.
    """

    check = "high_value_home_support"
    stratum_lower = _finite_number(
        parameters["stratum_lower"], label=f"{stage}.stratum_lower"
    )
    copies = _finite_number(parameters["copies"], label=f"{stage}.copies")
    tolerance = _finite_number(
        parameters["maximum_relative_mass_deviation"],
        label=f"{stage}.maximum_relative_mass_deviation",
    )
    effective_tolerance = max(tolerance, _FLOAT_RELATIVE_TOLERANCE)
    failures: list[str] = []
    declared = _mapping(evidence.get("parameters"), label=f"{stage}.parameters")
    for key, expected in (("stratum_lower", stratum_lower), ("copies", copies)):
        value = _finite_number(declared.get(key), label=f"{stage}.parameters.{key}")
        if value != expected:
            failures.append(
                f"{stage}: receipt {key} {value} differs from the gate's {expected}."
            )
    mass = _mapping(evidence.get("mass"), label=f"{stage}.mass")
    old_total = _finite_number(mass.get("old_total"), label=f"{stage}.mass.old_total")
    new_total = _finite_number(mass.get("new_total"), label=f"{stage}.mass.new_total")
    if old_total <= 0.0 or new_total <= 0.0:
        failures.append(f"{stage}: household mass must be positive before and after.")
    deviation = abs(new_total - old_total) / max(abs(old_total), 1.0)
    if deviation > effective_tolerance:
        failures.append(
            f"{stage}: household mass deviation {deviation} exceeds the effective "
            f"tolerance {effective_tolerance}."
        )
    if evidence.get("counted_among") != UK_COUNTED_AMONG_CLONE_ZERO:
        failures.append(
            f"{stage}: the receipt does not say that it counts distinct source "
            f"households among {UK_COUNTED_AMONG_CLONE_ZERO}."
        )
    totals = _mapping(evidence.get("totals"), label=f"{stage}.totals")
    selected = totals.get("households_selected")
    _printed_count_bounds(selected, label=f"{stage}.totals.households_selected")
    off = totals.get("copy_rows_off_declared")
    _printed_count_bounds(off, label=f"{stage}.totals.copy_rows_off_declared")
    if off != 0:
        failures.append(
            f"{stage}: the split frame's copy rows are off the declared "
            f"{int(copies)} copies of each selected household."
        )
    rows = evidence.get("regions")
    if not isinstance(rows, list | tuple):
        raise ValueError(f"{stage}.regions must be a list.")
    regions_with_owners = 0
    for row in rows:
        if not isinstance(row, Mapping):
            failures.append(f"{stage}: region row is not an object.")
            continue
        lowest_owners, _ = _printed_count_bounds(
            row.get("owner_households"), label=f"{stage}: region owner_households"
        )
        _, highest_chosen = _printed_count_bounds(
            row.get("households_selected"),
            label=f"{stage}: region households_selected",
        )
        if lowest_owners > 0:
            regions_with_owners += 1
            if highest_chosen < 1:
                failures.append(
                    f"{stage}: region {row.get('region')!r} has owner households but "
                    "selected none into the stratum."
                )
    if regions_with_owners == 0:
        failures.append(f"{stage}: no region carries owner households.")
    # The shipped details repeat the receipt's printed count, which is
    # already rounded by the receipts' one rule.
    details = {
        "households_selected": selected,
        "mass_deviation": deviation,
        "regions_with_owners": regions_with_owners,
    }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


def _property_purchases_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Each purchase kind meets HMRC's Stamp Tax totals as the stage contracts (#1308).

    Every declared kind is drawn once. Its transactions meet HMRC's count
    within the declared deviation (the events are drawn, so the count is near,
    not exact); its value is HMRC's less the recorded shortfall, which the
    stage refuses past one fifth, so the gate refuses past the declared share;
    and the individuals' shares that carry the all-buyers totals onto
    households are proper shares. A kind whose buyers rest on fewer than three
    sources, which the receipt prints "<3", is flagged unchecked, never
    failed (María's ruling of 2026-10-26). On more than one geographic clone
    each clone's purchases are fitted on their own and the kind's figures are
    clone 0's; its ``clones`` block gives the largest deviation and shortfall
    of any clone, held to the same limits (microcosm#1815).
    """

    check = "property_purchases"
    expected = sorted(str(kind) for kind in parameters["kinds"])
    deviation = _finite_number(
        parameters["maximum_transactions_relative_deviation"],
        label=f"{stage}.maximum_transactions_relative_deviation",
    )
    maximum_shortfall = _finite_number(
        parameters["maximum_value_shortfall_share"],
        label=f"{stage}.maximum_value_shortfall_share",
    )
    failures: list[str] = []
    details: dict[str, object] = {}
    kinds = evidence.get("kinds")
    if not isinstance(kinds, list):
        kinds = []
    drawn = sorted(
        str(_mapping(kind, label=f"{stage}.kinds[]").get("property_type"))
        for kind in kinds
    )
    if drawn != expected:
        failures.append(f"{stage}: the receipt draws kinds {drawn}, not {expected}.")
    unchecked: list[str] = []
    for kind in kinds:
        name = str(kind.get("property_type"))
        if any(
            kind.get(field) == UK_WITHHELD
            for field in (
                "fitted_transactions",
                "value_shortfall_share",
                "fitted_value",
            )
        ):
            unchecked.append(name)
            continue
        target = _finite_number(
            kind.get("target_transactions"), label=f"{stage}.{name}.target_transactions"
        )
        fitted = _finite_number(
            kind.get("fitted_transactions"), label=f"{stage}.{name}.fitted_transactions"
        )
        shortfall = _finite_number(
            kind.get("value_shortfall_share"),
            label=f"{stage}.{name}.value_shortfall_share",
        )
        target_value = _finite_number(
            kind.get("target_value"), label=f"{stage}.{name}.target_value"
        )
        fitted_value = _finite_number(
            kind.get("fitted_value"), label=f"{stage}.{name}.fitted_value"
        )
        relative = fitted / target - 1.0 if target > 0 else math.inf
        details[name] = {
            "transactions_relative_deviation": relative,
            "value_shortfall_share": shortfall,
        }
        if abs(relative) > deviation:
            failures.append(
                f"{stage}: {name} draws {relative:+.4f} of HMRC's transactions "
                f"(limit {deviation})."
            )
        if not 0.0 <= shortfall <= maximum_shortfall:
            failures.append(
                f"{stage}: {name} falls {shortfall:.4f} short of HMRC's value "
                f"(limit {maximum_shortfall})."
            )
        expected_value = target_value * (1.0 - shortfall)
        if not math.isclose(fitted_value, expected_value, rel_tol=1e-9, abs_tol=1e-6):
            failures.append(
                f"{stage}: {name} fits value {fitted_value:.6g}, not HMRC's less "
                f"the recorded shortfall ({expected_value:.6g})."
            )
        # On more than one geographic clone each clone's purchases are fitted
        # on their own and the figures above are clone 0's; the receipt gives
        # the largest deviation and shortfall of any clone (microcosm#1815).
        if kind.get("clones") is not None:
            block = _mapping(kind.get("clones"), label=f"{stage}.{name}.clones")
            worst = _finite_number(
                block.get("largest_transactions_relative_deviation"),
                label=f"{stage}.{name}.clones.largest_transactions_relative_deviation",
            )
            worst_shortfall = _finite_number(
                block.get("largest_value_shortfall_share"),
                label=f"{stage}.{name}.clones.largest_value_shortfall_share",
            )
            details[name]["clones"] = {
                "largest_transactions_relative_deviation": worst,
                "largest_value_shortfall_share": worst_shortfall,
            }
            if worst > deviation:
                failures.append(
                    f"{stage}: {name} draws {worst:.4f} from HMRC's transactions "
                    f"in a geographic clone (limit {deviation})."
                )
            if not 0.0 <= worst_shortfall <= maximum_shortfall:
                failures.append(
                    f"{stage}: {name} falls {worst_shortfall:.4f} short of HMRC's "
                    f"value in a geographic clone (limit {maximum_shortfall})."
                )
    derivation = evidence.get("derivation")
    shares = {}
    if isinstance(derivation, Mapping):
        shares = {
            key: value for key, value in derivation.items() if key.endswith("_share")
        }
    if not shares:
        failures.append(f"{stage}: the receipt carries no individuals' shares.")
    for key, value in shares.items():
        share = _finite_number(value, label=f"{stage}.derivation.{key}")
        if not 0.0 < share <= 1.0:
            failures.append(f"{stage}: derivation {key} is {share}, not a share.")
    details["kinds_unchecked_small_cells"] = unchecked
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256_HEX.fullmatch(value) is not None


def _declared_names(value: object) -> tuple[str, ...] | None:
    """A gate's declared list of names, or ``None`` where it declares no list.

    A bare string is no list: read name by name it would be its characters.
    """

    if isinstance(value, str) or not isinstance(value, list | tuple):
        return None
    return tuple(str(item) for item in value)


#: The evidence artifacts the area mapping check reads beside its receipt and
#: the phase's frame (microcosm#931): the spine's geography block, as the
#: spine build's sidecar records it
#: (``country_adapter.uk_spine_geography_binding``), and the bytes of the
#: conditioned supports that block pins, by system. The spine gate kernel
#: hands both to the gates of a node that carries the block
#: (``graph_evidence.uk_spine_geography_artifacts``).
SPINE_GEOGRAPHY_ARTIFACT = "spine_geography"
ATOMIC_AREA_SUPPORTS_ARTIFACT = "atomic_area_supports"


def _atomic_mapping_integrity_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
    *,
    frame: object | None,
    geography: object | None,
    supports: object | None,
) -> GateResult:
    """An area stage's record agrees with the spine's geography binding, and
    the phase's frame holds the areas and ladders that binding gives
    (microcosm#931).

    The spine's area draw (``atomic_area_assign``), its SPI-copy area stage
    (``spi_copy_areas``) and its high-value support stage
    (``high_value_home_support``, whose copies take their own areas) validate
    every ladder they draw through the shared operator and refuse to finish
    unless it passes, recording the outcome, its scope, the definition's
    SHA-256 and each support's. The first two keep the record at the top of
    their receipt; the high-value stage keeps it under one key of its receipt,
    beside the split's, which the gate names as ``evidence_record``. The record
    shows only what the stage wrote, so this check holds three things:

    - the record: the outcome is one the gate accepts (``accepted_outcomes``,
      by default ``pass``; the copy stages record ``not_run`` on a frame
      without a copy, which the check accepts only where the phase's frame
      holds none of the copies that stage places), and the scope is the
      declared ``validation_scope``;
    - the binding: the record's ``definition_sha256`` is the one
      ``geography``, the spine's geography block, gives, and its
      ``support_sha256`` gives each declared support system, and no other,
      the SHA-256 the block's ``support_pins`` give it;
    - the frame: ``supports`` hold, for each declared system, the bytes whose
      SHA-256 and size the block pins, and the area draw's definition on
      them (``uk_conditioned_assignment_definition`` at the spine's seed) is
      the one the block names. On that definition every household of the
      phase's frame is checked as the area draw checks the rows it places:
      its level is re-derived from its stored draw inputs (``uk_draw_inputs``,
      ``uk_draw_levels``, ``uk_draw_frame``), and the shared validation
      (``atomic_geography.validate_geography``) runs on its stored
      assignment and ladder columns. So each ladder column must be the one
      the support maps the stored area to, and each area must lie in its
      household's region, and in its IMD decile where the household's level
      keeps the decile. At the assembled boundary those are the rows the
      area draw placed; at the transferred boundary every row, the copies'
      among them. Then the draw itself is run again, once for each distinct
      geography key on that key's draw inputs at its level, and must give
      every household its stored area, system and basis: the draw is keyed,
      so the comparison is exact. So a draw that dropped the band weights
      (L0 drawn as L1, L2 as L3) fails, and so does a copy left at its
      parent's area under a key of its own. Where the frame carries them,
      each Great Britain household's BRMA must be the area-to-BRMA layer's
      for its stored area, and each household's rural fuel duty relief flag
      the fuel-relief layer's (microcosm#1815).

    What it does not hold: Northern Ireland's BRMAs, which are drawn from
    census counts on an engine read; council tax, which
    ``copy_area_agreement`` holds for the copies placed again; and the
    choice of a household's draw inputs, which it reads as stored. The
    whole-frame pass runs once for a frame: the gates of one boundary share
    its verdict (``_stored_areas_failure``).

    Run without the block, the supports or a frame the check fails; in a
    battery, whose stage-health binding declares the frame and both
    artifacts for it, such a gate is evidence_absent first.
    Its details are names and booleans, and its texts name the field or give
    the shared operator's own refusal, which names columns and declared
    constants only, never a value or a count.
    """

    check = "atomic_mapping_integrity"
    failures: list[str] = []
    accepted = _declared_names(parameters.get("accepted_outcomes", ("pass",)))
    if accepted is None:
        failures.append(f"{stage}: {check}: accepted_outcomes is not a list.")
        accepted = ()
    scope = str(parameters["validation_scope"])
    declared_systems = _declared_names(parameters["support_systems"])
    if declared_systems is None:
        failures.append(f"{stage}: {check}: support_systems is not a list.")
        declared_systems = ()
    systems = sorted(declared_systems)
    record: Mapping[str, object] = evidence
    record_key = parameters.get("evidence_record")
    if record_key is not None:
        nested = evidence.get(str(record_key))
        if isinstance(nested, Mapping):
            record = nested
        else:
            failures.append(
                f"{stage}: {check}: the receipt carries no {record_key} record."
            )
            record = {}
    validation = record.get("validation")
    outcome = validation.get("outcome") if isinstance(validation, Mapping) else None
    if not isinstance(validation, Mapping):
        failures.append(f"{stage}: {check}: the receipt carries no validation.")
    else:
        if outcome not in accepted:
            failures.append(
                f"{stage}: {check}: the validation's outcome is not one the gate "
                "accepts."
            )
        elif outcome == _NOT_RUN and _frame_holds_copies_of(
            frame, _COPY_AREA_STAGE_BRANCHES.get(stage)
        ):
            failures.append(
                f"{stage}: {check}: the validation's outcome is not_run, but the "
                "phase's frame holds copies the stage places."
            )
        if validation.get("scope") != scope:
            failures.append(
                f"{stage}: {check}: the validation's scope is not the declared scope."
            )
    definition = record.get("definition_sha256")
    if not _is_sha256(definition):
        failures.append(f"{stage}: {check}: definition_sha256 is not a SHA-256 digest.")
    recorded = record.get("support_sha256")
    if (
        not isinstance(recorded, Mapping)
        or sorted(str(system) for system in recorded) != systems
        or not all(_is_sha256(digest) for digest in recorded.values())
    ):
        failures.append(
            f"{stage}: {check}: support_sha256 is not one SHA-256 digest per "
            "declared support system."
        )
        recorded = {}
    pins = _binding_pins(geography, systems)
    agrees: bool | None = None
    frame_failure: str | None = None
    if pins is None:
        failures.append(
            f"{stage}: {check}: the spine's geography binding is absent, or gives "
            "no definition_sha256 and one support pin for each declared support "
            "system."
        )
    else:
        bound_definition, bound_pins = pins
        same_definition = definition == bound_definition
        same_supports = all(
            recorded.get(system) == bound_pins[system]["sha256"] for system in systems
        )
        if not same_definition:
            failures.append(
                f"{stage}: {check}: definition_sha256 is not the spine's geography "
                "binding's."
            )
        if not same_supports:
            failures.append(
                f"{stage}: {check}: support_sha256 is not, for each declared "
                "support system, the SHA-256 the spine's geography binding pins."
            )
        agrees = same_definition and same_supports
        frame_failure = _stored_areas_failure(
            frame, supports, bound_definition, bound_pins
        )
        if frame_failure is not None:
            failures.append(f"{stage}: {check}: {frame_failure}")
    details = {
        "outcome": outcome if outcome in accepted else None,
        "accepted_outcomes": list(accepted),
        "validation_scope": scope,
        "support_systems": systems,
        "agrees_with_binding": agrees,
        "frame_holds": None if pins is None else frame_failure is None,
    }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


#: The outcome a copy-area stage records on a frame without one of its copies.
_NOT_RUN = "not_run"
#: The copy branch each copy-area stage places (``UK_COPY_LINEAGE``'s branch
#: names): the mapping check accepts the stage's ``not_run`` only on a frame
#: that marks no row a copy of it (microcosm#931).
_COPY_AREA_STAGE_BRANCHES = {
    "spi_copy_areas": "spi_support_channel",
    "high_value_home_support": "high_value_support",
}


def _frame_holds_copies_of(frame: object | None, branch_name: str | None) -> bool:
    """Whether the phase's household table marks a row a copy of the copy
    lineage's branch ``branch_name``, read off the branch's marker column
    alone. No branch, no frame, or a table without the marker holds none."""

    from microcosm.build.uk_runtime.household_lineage import UK_COPY_LINEAGE

    if branch_name is None or frame is None or not hasattr(frame, "table"):
        return False
    try:
        household = frame.table("household")
    except (KeyError, ValueError):
        return False
    branch = next(
        (item for item in UK_COPY_LINEAGE.branches if item.name == branch_name), None
    )
    if branch is None or branch.marker is None:
        return False
    if branch.marker not in household.columns:
        return False
    return bool(household[branch.marker].eq(branch.copy).any())


def _binding_pins(
    geography: object, systems: list[str]
) -> tuple[str, dict[str, Mapping[str, object]]] | None:
    """The definition's SHA-256 and each declared system's support pin the
    spine's geography block gives, or ``None`` where it is no block that
    gives a SHA-256 for the definition and a pin (a SHA-256 and an integer
    size) for each declared system and no other."""

    if not isinstance(geography, Mapping):
        return None
    definition = geography.get("definition_sha256")
    pins = geography.get("support_pins")
    if (
        not _is_sha256(definition)
        or not isinstance(pins, Mapping)
        or sorted(str(system) for system in pins) != systems
    ):
        return None
    if not all(
        isinstance(pins[system], Mapping)
        and _is_sha256(pins[system].get("sha256"))
        and type(pins[system].get("size_bytes")) is int
        for system in systems
    ):
        return None
    return str(definition), {system: pins[system] for system in systems}


def _stored_areas_failure(
    frame: object | None,
    supports: object | None,
    definition_sha256: str,
    pins: Mapping[str, Mapping[str, object]],
) -> str | None:
    """Why the phase's frame does not hold the areas and ladders the spine's
    geography binding gives, or ``None`` where it does.

    ``supports`` must hold, for each system ``pins`` names, the bytes whose
    SHA-256 and size it pins, and the area draw's definition on them the
    one ``definition_sha256`` names. Then the whole-frame pass runs
    (:func:`_stored_areas_pass`): every household's level is re-derived
    from its stored draw inputs, the shared validation runs on its stored
    assignment and ladder columns, the draw is run again for each distinct
    geography key and compared, and the stored BRMA and fuel-relief flag
    are held to their lookups. The pass's verdict is kept by a digest of
    what it reads, so a second gate on the same frame does not run it again
    (microcosm#1815). A refusal is the draw inputs' or the shared
    operator's own, or the pass's, which name columns and declared
    constants only (microcosm#931).
    """

    from microcosm.build.atomic_geography import (
        decode_atomic_support,
    )
    from microcosm.build.uk_runtime.atomic_area_conditioning import (
        UK_SPINE_AREA_COLUMNS,
        UK_SPINE_ATOMIC_AREA_SEED,
        uk_conditioned_assignment_definition,
        uk_draw_inputs,
    )
    from microcosm.graph.canonical import canonical_json

    if not (
        isinstance(supports, Mapping)
        and sorted(str(system) for system in supports) == sorted(pins)
        and all(
            type(supports[system]) is bytes
            and hashlib.sha256(supports[system]).hexdigest() == pins[system]["sha256"]
            and len(supports[system]) == pins[system]["size_bytes"]
            for system in pins
        )
    ):
        return (
            "the supports the check reads are not those the spine's geography "
            "binding pins."
        )
    if frame is None or not hasattr(frame, "table"):
        return "the check reads the phase's frame, which is absent."
    payloads = {system: supports[system] for system in pins}
    try:
        definition = uk_conditioned_assignment_definition(
            payloads, seed=UK_SPINE_ATOMIC_AREA_SEED
        )
    except ValueError as error:
        return f"the pinned supports give no area draw definition: {error}"
    if hashlib.sha256(canonical_json(definition)).hexdigest() != definition_sha256:
        return (
            "the area draw's definition on the pinned supports is not the one the "
            "spine's geography binding names."
        )
    decoded = {system: decode_atomic_support(payloads[system]) for system in pins}
    try:
        household = frame.table("household")
    except (KeyError, ValueError):
        return "the phase's frame lacks a household table."
    missing = [
        column for column in UK_SPINE_AREA_COLUMNS if column not in household.columns
    ]
    if missing:
        return f"the phase's household table lacks {missing}."
    try:
        inputs = uk_draw_inputs(household)
    except ValueError as error:
        return f"the phase's frame fails the shared mapping-integrity check: {error}"
    # Two gates read one frame at the transferred boundary, so the pass runs
    # once for each frame it reads (microcosm#1815): its verdict is kept by a
    # digest of everything it reads.
    read = household[
        [
            column
            for column in dict.fromkeys(
                (*UK_SPINE_AREA_COLUMNS, *_AREA_LOOKUP_COLUMNS, *_AREA_LOOKUP_INPUTS)
            )
            if column in household.columns
        ]
    ]
    digest = hashlib.sha256(
        b"\x00".join(
            (
                definition_sha256.encode(),
                *(str(pins[system]["sha256"]).encode() for system in sorted(pins)),
                ",".join((*inputs.columns, *read.columns)).encode(),
                pd.util.hash_pandas_object(inputs, index=False).to_numpy().tobytes(),
                pd.util.hash_pandas_object(read, index=False).to_numpy().tobytes(),
            )
        )
    ).hexdigest()
    if digest not in _STORED_AREA_VERDICTS:
        while len(_STORED_AREA_VERDICTS) >= _STORED_AREA_VERDICT_LIMIT:
            _STORED_AREA_VERDICTS.pop(next(iter(_STORED_AREA_VERDICTS)))
        _STORED_AREA_VERDICTS[digest] = _stored_areas_pass(
            household, inputs, definition, decoded
        )
    return _STORED_AREA_VERDICTS[digest]


#: The whole-frame area pass's verdicts, by a digest of the definition, the
#: pinned supports and every household column the pass reads: the last few
#: frames checked, so that the gates of one boundary share one pass.
_STORED_AREA_VERDICTS: dict[str, str | None] = {}
_STORED_AREA_VERDICT_LIMIT = 4
#: The columns the area stages look up from a household's stored area, which
#: the pass holds to their lookups where the frame carries them: the BRMA
#: (Great Britain's, off the area-to-BRMA layer) and the fuel-relief flag.
_AREA_LOOKUP_COLUMNS = ("brma", "in_rural_fuel_duty_relief_area")
#: What those lookups read beside the area columns.
_AREA_LOOKUP_INPUTS = ("region",)


def _stored_areas_pass(
    household: pd.DataFrame,
    inputs: pd.DataFrame,
    definition: Mapping[str, object],
    decoded: Mapping[str, object],
) -> str | None:
    """The whole-frame area pass on one household table (microcosm#1815).

    Three things, in order, each a refusal that names columns and declared
    constants only:

    - the shared validation on every row's stored assignment and ladder
      columns, at the level its stored draw inputs give it;
    - the draw itself: the area draw, run again once for each distinct
      geography key on that key's draw inputs at its level, gives every
      household its stored area, system and basis. Each draw is keyed on its
      key, system, level, definition and support, so the comparison is exact.
      It fails a draw that dropped the band weights, a copy left at its
      parent's area under a key of its own, and households of one key that
      hold different draw inputs;
    - where the frame carries them, the columns the area stages look up from
      the stored area: each Great Britain household's BRMA is the
      area-to-BRMA layer's for its area, and each household's fuel-relief
      flag the fuel-relief layer's. A copy placed again that kept its
      parent's BRMA or flag fails here.
    """

    from microcosm.build.atomic_geography import assign_atomic, validate_geography
    from microcosm.build.uk_runtime.atomic_area_conditioning import (
        ASSIGNMENT_COLUMNS,
        IDENTITY_COLUMN,
        UK_SPINE_AREA_COLUMNS,
        uk_draw_frame,
        uk_draw_levels,
    )

    try:
        drawn = uk_draw_frame(inputs, uk_draw_levels(inputs, definition, decoded))
        validate_geography(
            pd.concat([drawn, household[list(UK_SPINE_AREA_COLUMNS)]], axis=1),
            definition,
            decoded,
        )
    except ValueError as error:
        return f"the phase's frame fails the shared mapping-integrity check: {error}"
    distinct = drawn.drop_duplicates()
    if distinct[IDENTITY_COLUMN].duplicated().any():
        return (
            f"households of one {IDENTITY_COLUMN} hold different draw inputs, so "
            "the area draw cannot be run again for them."
        )
    try:
        again = assign_atomic(distinct, definition, decoded)
    except ValueError as error:
        return f"the area draw cannot be run again on the phase's frame: {error}"
    again.index = pd.Index(distinct[IDENTITY_COLUMN].to_numpy(dtype=object))
    keys = drawn[IDENTITY_COLUMN].to_numpy(dtype=object)
    for column in ASSIGNMENT_COLUMNS:
        stored = household[column].astype("string").to_numpy(dtype=object)
        redrawn = again[column].reindex(keys).to_numpy(dtype=object)
        if not all(
            isinstance(held, str) and held == given
            for held, given in zip(stored, redrawn, strict=True)
        ):
            return (
                f"the area draw, run again on each household's {IDENTITY_COLUMN} "
                f"and draw inputs, does not give every household its stored "
                f"{column}: a draw input, the key or the area changed after the "
                "draw, or the stage did not draw as declared."
            )
    return _area_lookups_failure(household, decoded)


def _area_lookups_failure(
    household: pd.DataFrame, decoded: Mapping[str, object]
) -> str | None:
    """Why a stored BRMA or fuel-relief flag is not its area's lookup, or
    ``None``; a column the frame does not carry is not read."""

    from microcosm.build.uk_runtime import spine_geography as areas

    if "brma" in household.columns:
        try:
            systems = areas._brma_systems(household, "The area mapping check")
            layer, _ = areas.load_committed_brma_layer()
            stored = household["brma"].to_numpy(dtype=object)
            looked_up = areas._layer_brmas(
                household,
                systems,
                stored.copy(),
                layer=layer,
                what="The area mapping check",
            )
        except ValueError as error:
            return f"the phase's frame gives no BRMA lookup: {error}"
        if not all(
            (held is given)
            or (isinstance(held, str) and isinstance(given, str) and held == given)
            or (pd.isna(held) and pd.isna(given))
            for held, given in zip(stored, looked_up, strict=True)
        ):
            return (
                "a Great Britain household's brma is not the area-to-BRMA layer's "
                "for its stored area."
            )
    if "in_rural_fuel_duty_relief_area" in household.columns:
        try:
            layer, _ = areas.load_committed_rfdr_layer()
            flags = areas.uk_rfdr_flags(household, layer=layer, supports=decoded)
        except ValueError as error:
            return f"the phase's frame gives no fuel-relief lookup: {error}"
        stored_flags = household["in_rural_fuel_duty_relief_area"]
        if not (
            pd.api.types.is_bool_dtype(stored_flags.dtype)
            and not stored_flags.isna().any()
            and np.array_equal(
                stored_flags.to_numpy(dtype=bool), np.asarray(flags, dtype=bool)
            )
        ):
            return (
                "a household's in_rural_fuel_duty_relief_area is not the "
                "fuel-relief layer's flag for its stored area."
            )
    return None


#: The WAS stage evidence's block the area home values check reads
#: (``was_wealth.AREA_HOME_VALUES_EVIDENCE``).
_AREA_HOME_VALUES_BLOCK = "area_home_values"


def _area_home_values_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The WAS chain read its home values off each owner's (MSOA, council tax
    band) cell, else its constituency (microcosm#931, microcosm#1521).

    The home-value ranking check (microcosm#1308), for the area home values
    the WAS stage records in its ``area_home_values`` block, in place of the
    retired ``regional_home_values`` stage's: every declared region has
    rewritten sources; some sources read their cell; no more sources sit at
    their knots' cap than the declared count, which the stage counts in
    geographic clone 0's rows, so the count holds at any clone count; the
    knots are the declared basis year, the cells and the fallback knots the
    declared levels, and the ranking the declared basis. A count the receipt bands
    for resting on fewer than three sources is flagged rather than failed
    where the band cannot tell (María's ruling of 2026-10-26). The block
    carries no value, sum or factor (C-16), so neither does this check, and
    its texts name the field, never a count or a value.
    """

    check = "area_home_values"
    declared_regions = _declared_names(parameters["regions"])
    if declared_regions is None:
        return _fail(stage, check, [f"{stage}: {check}: regions is not a list."], {})
    regions = sorted(declared_regions)
    block = evidence.get(_AREA_HOME_VALUES_BLOCK)
    if not isinstance(block, Mapping):
        return _fail(
            stage,
            check,
            [f"{stage}: {check}: the receipt carries no area home values block."],
            {"regions": regions},
        )
    failures: list[str] = []
    rewritten = block.get("sources_rewritten_by_region")
    if not isinstance(rewritten, Mapping):
        rewritten = {}
    if sorted(str(region) for region in rewritten) != regions:
        failures.append(
            f"{stage}: {check}: the regions rewritten are not the declared regions."
        )
    banded = sorted(
        str(region) for region, count in rewritten.items() if count == UK_WITHHELD
    )
    lowest: dict[str, float] = {}
    for region, count in rewritten.items():
        try:
            if isinstance(count, bool):
                raise TypeError
            lowest[str(region)] = _count_bounds(count)[0]
        except (TypeError, ValueError):
            failures.append(
                f"{stage}: {check}: a region's rewritten sources are not a "
                "printed count."
            )
    if any(count <= 0 for count in lowest.values()):
        failures.append(f"{stage}: {check}: a declared region has no rewritten source.")
    at_cap = block.get("sources_at_cap")
    maximum_at_cap = int(parameters["maximum_sources_at_cap"])
    cap_unchecked = False
    banded_at_cap = isinstance(at_cap, str) and at_cap in _SUPPORT_BAND_BOUNDS
    counted_at_cap = (
        isinstance(at_cap, int | np.integer)
        and not isinstance(at_cap, bool)
        and at_cap >= 0
    )
    if banded_at_cap:
        # The receipt bands the count: it fails only when the whole band is
        # past the limit, and a band straddling the limit is flagged.
        lowest_at_cap, highest_at_cap = _SUPPORT_BAND_BOUNDS[at_cap]
        if lowest_at_cap > maximum_at_cap:
            failures.append(
                f"{stage}: {check}: more sources sit at the knots' cap than the "
                "declared maximum."
            )
        elif highest_at_cap > maximum_at_cap:
            cap_unchecked = True
    elif not counted_at_cap:
        failures.append(
            f"{stage}: {check}: sources_at_cap is not a printed count or band."
        )
    elif at_cap > maximum_at_cap:
        failures.append(
            f"{stage}: {check}: more sources sit at the knots' cap than the "
            "declared maximum."
        )
    if block.get("knots_basis_year") != parameters["knots_basis_year"]:
        failures.append(
            f"{stage}: {check}: the knots' basis year is not the declared one."
        )
    if block.get("knots_level") != parameters["knots_level"]:
        failures.append(f"{stage}: {check}: the knots' level is not the declared one.")
    if block.get("cells_level") != parameters["cells_level"]:
        failures.append(f"{stage}: {check}: the cells' level is not the declared one.")
    by_source = block.get("sources_by_home_value_source")
    read_cells = (
        by_source.get("msoa_band_cell") if isinstance(by_source, Mapping) else None
    )
    try:
        if _printed_count_bounds(read_cells, label="msoa_band_cell")[0] <= 0:
            failures.append(f"{stage}: {check}: no source read its cell's knots.")
    except (TypeError, ValueError):
        failures.append(
            f"{stage}: {check}: the sources read off their cells are not a "
            "printed count."
        )
    ranking = block.get("ranking")
    basis = ranking.get("rank_basis") if isinstance(ranking, Mapping) else None
    if basis != parameters["rank_basis"]:
        failures.append(f"{stage}: {check}: the ranking basis is not the declared one.")
    if block.get("counted_among") != UK_COUNTED_AMONG_CLONE_ZERO:
        failures.append(
            f"{stage}: {check}: the receipt does not count its sources among "
            "geographic clone 0's rows."
        )
    details = {
        "regions": regions,
        "sources_at_cap": (
            at_cap if banded_at_cap else int(at_cap) if counted_at_cap else None
        ),
        "regions_rewritten_under_floor": banded,
        "sources_at_cap_unchecked": cap_unchecked,
        "knots_level": str(parameters["knots_level"]),
        "cells_level": str(parameters["cells_level"]),
    }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


#: The copy-id fields that are no copy layer of the check: the vintages and
#: the geographic clones, whose rows draw areas of their own.
_NOT_COPY_LAYERS = frozenset({"vintage", "geographic_support"})


def _copy_layer_of_rows(ids: np.ndarray) -> np.ndarray:
    """Each id's copy layer: the most significant copy-id field it carries.

    A copy minted in a field carries no digit in any later field, since every
    field sits above the fields filled before it, so its id's most significant
    field is the field it was minted in, and its immediate parent is its id
    with that field's digits cleared. An id with no field set reads "".
    """

    layer = np.full(len(ids), "", dtype=object)
    for field in copy_id_table.UK_COPY_ID_FIELDS:
        layer[copy_id_table.ordinal(ids, field.name) != 0] = field.name
    return layer


def _copy_area_agreement_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
    *,
    frame: object | None,
) -> GateResult:
    """Every copy of a declared layer carries its parent's area (microcosm#931).

    The spine's copy layers copy whole households. The SPI-copy area stage
    gives the support channel's copies and band donors areas of their own,
    and the high-value home support stage its own copies (María's ruling of
    2026-11-25), so a copy made after that inherits its parent's area,
    ladder, local authority, BRMA, fuel-relief flag and geography key (C-11).
    This check reads the phase's frame: for each layer
    ``columns_by_copy_layer`` names (a copy-id field), every household minted
    in it must equal its immediate parent, the household whose id is its id
    with that field's digits cleared (``copy_id_table.parent``), on that
    layer's columns (``copy_agreement.rows_agree_with_parents``). The support
    channel's and the high-value support copies are held on their region and
    clone index only, since they draw the rest.

    Two more holds, each where the gate declares it (microcosm#1815):

    - ``rescaled_by_copy_layer``: for a layer whose stage places its copies
      again (the high-value support copies), each named council tax column of
      a copy is its immediate parent's, carried to the copy's local authority
      as the stage carries it
      (``spine_council_tax.relocalise_uk_council_tax`` at the committed Band
      D): the parent's times its new authority's Band D over the parent's in
      Great Britain, the parent's own in Northern Ireland. The comparison is
      bit for bit. A copy placed in another authority that kept its parent's
      bill fails.
    - ``home_values``: every England and Wales owner household with a
      positive kept draw holds, as its main residence, its stored key's
      knots at the point ``was_wealth`` kept for it, to one rounding, and a
      home read at its knots' cap the cap or up to four roundings below it,
      never above. Its key is its (MSOA, council tax band) cell where the
      area home values read one, else its constituency (microcosm#1521).
      That is what the area home values and the regional uprating leave an
      owner, and what ``high_value_home_support`` gives a copy it places at
      another key, so a moved copy that kept its parent's value fails. The
      check reads no factor: a home's knot bounds what the two stages give it.

    Its details are booleans per layer and column, and its texts name the
    layer and column, never an id, a value or a count.
    """

    check = "copy_area_agreement"
    layers = parameters.get("columns_by_copy_layer")
    if frame is None or not hasattr(frame, "table"):
        return _fail(
            stage,
            check,
            [f"{stage}: {check}: the check reads the phase's frame, which is absent."],
            {},
        )
    if not isinstance(layers, Mapping) or not layers:
        return _fail(
            stage,
            check,
            [f"{stage}: {check}: the gate declares no copy layer."],
            {},
        )
    household = frame.table("household")
    try:
        ids = household["household_id"].to_numpy()
        layer_of_row = _copy_layer_of_rows(ids)
    except (KeyError, TypeError, ValueError):
        # The copy-id table refuses negative ids by their count; this check
        # names the column alone.
        return _fail(
            stage,
            check,
            [
                f"{stage}: {check}: household_id is not a column of non-negative "
                "integer ids."
            ],
            {},
        )
    failures: list[str] = []
    by_layer: dict[str, object] = {}
    fields = {field.name for field in copy_id_table.UK_COPY_ID_FIELDS}
    for layer, columns in sorted(layers.items()):
        layer = str(layer)
        if layer not in fields or layer in _NOT_COPY_LAYERS:
            failures.append(f"{stage}: {check}: {layer!r} is not a copy layer.")
            continue
        if isinstance(columns, str) or not isinstance(columns, list | tuple):
            failures.append(
                f"{stage}: {check}: {layer}: the gate declares no column list."
            )
            continue
        agreement = rows_agree_with_parents(
            household,
            id_column="household_id",
            parent_ids=copy_id_table.parent(ids, layer),
            rows=layer_of_row == layer,
            columns=[str(column) for column in columns],
        )
        by_layer[layer] = {
            "copies_checked": agreement.copies_checked,
            "parents_present": agreement.parents_present,
            "columns": dict(agreement.columns),
        }
        failures.extend(
            f"{stage}: {check}: {layer}: {failure}" for failure in agreement.failures
        )
    details: dict[str, object] = {"layers": by_layer}
    rescaled = parameters.get("rescaled_by_copy_layer")
    if rescaled is not None:
        held: dict[str, object] = {}
        if not isinstance(rescaled, Mapping) or not rescaled:
            failures.append(
                f"{stage}: {check}: rescaled_by_copy_layer declares no copy layer."
            )
            rescaled = {}
        for layer, columns in sorted(rescaled.items()):
            layer = str(layer)
            names = _declared_names(columns)
            if layer not in fields or layer in _NOT_COPY_LAYERS or not names:
                failures.append(
                    f"{stage}: {check}: {layer!r} is not a copy layer with a list "
                    "of rescaled columns."
                )
                continue
            failure = _rescaled_copies_failure(
                household,
                rows=layer_of_row == layer,
                parent_ids=copy_id_table.parent(ids, layer),
                columns=names,
            )
            held[layer] = failure is None
            if failure is not None:
                failures.append(f"{stage}: {check}: {layer}: {failure}")
        details["rescaled"] = held
    if parameters.get("home_values") is not None:
        localised = _frame_holds_localised_homes(household)
        if localised:
            failure = _home_values_on_knots_failure(
                household, parameters["home_values"]
            )
            if failure is not None:
                failures.append(f"{stage}: {check}: {failure}")
        # None on a frame whose WAS stage localised no home: it carries
        # neither the kept draw nor the kept point, so no home is read off a
        # constituency's knots and the hold has nothing to read.
        details["home_values_on_knots"] = (failure is None) if localised else None
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


def _frame_holds_localised_homes(household: pd.DataFrame) -> bool:
    """Whether the household table carries the area home values' kept draw
    or kept point: the WAS stage writes both where it localises homes, and
    neither where its declaration does not ask for them. A table with one
    alone is read as localised, so the hold then fails it by name."""

    from microcosm.build.uk_runtime.property_localisation import (
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
    )

    return (
        RANK_BASIS_COLUMN in household.columns
        or SLICE_POINT_COLUMN in household.columns
    )


def _rescaled_copies_failure(
    household: pd.DataFrame,
    *,
    rows: np.ndarray,
    parent_ids: np.ndarray,
    columns: tuple[str, ...],
) -> str | None:
    """Why a copy of ``rows`` does not hold its parent's council tax carried
    to its own local authority, or ``None`` (microcosm#1815).

    The copies' parents are the households ``parent_ids`` name. Each copy is
    given its parent's bill and rebate and its parent's authority as the one
    it held before, and the stage's own carrier
    (``relocalise_uk_council_tax``, at the committed Band D) rescales them to
    the authority the copy holds now; ``columns`` of the result must be the
    copy's stored ones, bit for bit. The carrier is handed no person, since
    the hold reads no person's reduction. A refusal is the carrier's own,
    which names columns only.
    """

    from microcosm.build.uk_runtime.council_tax_band_d import (
        load_uk_council_tax_band_d,
    )
    from microcosm.build.uk_runtime.local_authority_input import (
        UK_LOCAL_AUTHORITY_CODE_COLUMN,
    )
    from microcosm.build.uk_runtime.spine_council_tax import (
        UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES,
        UK_COUNCIL_TAX_LOCALISE_PERSON_REWRITES,
        relocalise_uk_council_tax,
    )

    unknown = [
        column
        for column in columns
        if column not in UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES
    ]
    if unknown:
        return f"{unknown} are not household columns the stage rescales."
    if not rows.any():
        return None
    needed = (
        "household_id",
        "region",
        UK_LOCAL_AUTHORITY_CODE_COLUMN,
        *UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES,
    )
    missing = [column for column in needed if column not in household.columns]
    if missing:
        return f"the phase's household table lacks {missing}."
    parents = pd.Index(household["household_id"]).get_indexer(parent_ids)
    if (parents[rows] < 0).any():
        return "a copy's parent is not in the phase's frame."
    try:
        carried = household.loc[:, list(needed)].copy()
        for column in UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES:
            values = carried[column].to_numpy(copy=True)
            values[rows] = values[parents[rows]]
            carried[column] = values
        before = household[UK_LOCAL_AUTHORITY_CODE_COLUMN].to_numpy(
            dtype=object, copy=True
        )
        before[rows] = before[parents[rows]]
        nobody = pd.DataFrame(
            {
                "person_household_id": household["household_id"].iloc[:0],
                **{
                    column: np.zeros(0, dtype=np.float64)
                    for column in UK_COUNCIL_TAX_LOCALISE_PERSON_REWRITES
                },
            }
        )
        rescaled = relocalise_uk_council_tax(
            carried,
            nobody,
            rows=rows,
            authorities_before=before,
            band_d=load_uk_council_tax_band_d(),
        )
    except (KeyError, TypeError, ValueError) as error:
        return f"the copies' council tax cannot be carried again: {error}"
    for column in columns:
        expected = np.asarray(getattr(rescaled, column), dtype=np.float64)[rows]
        stored = household[column].to_numpy(dtype=np.float64)[rows]
        if not np.array_equal(expected.view(np.int64), stored.view(np.int64)):
            return (
                f"a copy's {column} is not its parent's carried to the copy's "
                f"{UK_LOCAL_AUTHORITY_CODE_COLUMN}."
            )
    return None


#: How far below the knots' cap a home read at the cap may sit, in roundings
#: of the cap: the area home values take the largest quotient the uprating's
#: factor multiplies back to the cap or below.
_HOME_AT_CAP_ROUNDINGS = 4


def _home_values_on_knots_failure(
    household: pd.DataFrame, declared: object
) -> str | None:
    """Why an England and Wales owner's main residence is not its stored
    key's knots at its kept point, or ``None`` (microcosm#1815, microcosm#1521).

    ``declared`` names the two packaged resources the homes are read off: the
    stock table's value block (``cells``) and the constituency knots
    (``knots``); the gate declares the ones the area home values read, and a
    test holds the names equal. The rows are the owner households with a
    positive kept draw whose constituency is in England and Wales, each read
    as the area home values read it
    (:func:`~microcosm.build.uk_runtime.area_home_values.read_home_values`):
    off its (MSOA, band) cell, else off its constituency. Below the cap a
    home is within one rounding of its knot value; at the cap it is the cap
    or up to :data:`_HOME_AT_CAP_ROUNDINGS` roundings below, never above.
    """

    from importlib.resources import files

    from microcosm.build.uk_runtime.area_home_values import (
        BAND_COLUMN,
        BAND_OBSERVED_COLUMN,
        MSOA_COLUMN,
        home_value_band_available,
        load_home_value_cells,
        read_home_values,
    )
    from microcosm.build.uk_runtime.property_localisation import (
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
        _england_wales,
        load_value_knots,
        owner_mask,
    )
    from microcosm.build.uk_runtime.rowwise_geography import (
        AREA_TYPE_TO_CROSSWALK_COLUMN,
    )

    resources = {
        name: declared.get(name) if isinstance(declared, Mapping) else None
        for name in ("cells", "knots")
    }
    if not all(
        isinstance(resource, str) and resource.endswith(".json")
        for resource in resources.values()
    ):
        return "home_values declares no packaged cells and knots resources."
    constituency = AREA_TYPE_TO_CROSSWALK_COLUMN["constituency"]
    needed = (
        "tenure_type",
        "main_residence_value",
        constituency,
        MSOA_COLUMN,
        BAND_COLUMN,
        BAND_OBSERVED_COLUMN,
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
    )
    missing = [column for column in needed if column not in household.columns]
    if missing:
        return f"the phase's household table lacks {missing}."
    try:
        value = household["main_residence_value"].to_numpy(dtype=np.float64)
        drawn = household[RANK_BASIS_COLUMN].to_numpy(dtype=np.float64)
        point = household[SLICE_POINT_COLUMN].to_numpy(dtype=np.float64)
        codes = np.asarray(household[constituency].to_numpy(dtype=object)).astype(str)
        tenure = household["tenure_type"].to_numpy()
        rows = owner_mask(tenure) & (drawn > 0) & _england_wales(codes)
        if not rows.any():
            return None
        if (
            not np.isfinite(point[rows]).all()
            or (point[rows] < 0).any()
            or (point[rows] >= 1).any()
        ):
            return (
                f"an owner's {SLICE_POINT_COLUMN} is not a point of the unit interval."
            )
        # The committed cells and knots alone: the hold reads no regional
        # reference.
        package = files("microcosm.build.uk")
        knots = load_value_knots(package.joinpath(resources["knots"]).read_bytes())
        cells = load_home_value_cells(package.joinpath(resources["cells"]).read_bytes())
        read = read_home_values(
            point[rows],
            constituency_code=codes[rows],
            msoa_code=household[MSOA_COLUMN].to_numpy(dtype=object)[rows],
            council_tax_band=household[BAND_COLUMN].to_numpy(dtype=object)[rows],
            band_available=home_value_band_available(household)[rows],
            tenure_type=tenure[rows],
            value=drawn[rows],
            knots=knots,
            cells=cells,
        )
        knot = read.value
    except (OSError, TypeError, ValueError) as error:
        return f"the homes cannot be read off their knots: {error}"
    held = value[rows]
    spacing = np.spacing(knot)
    at_cap = knot >= read.cap
    on_knot = np.where(
        at_cap,
        (held <= knot) & (held >= knot - _HOME_AT_CAP_ROUNDINGS * spacing),
        np.abs(held - knot) <= spacing,
    )
    if not bool(np.all(on_knot)):
        return (
            "an England and Wales owner's main_residence_value is not its "
            f"key's knots at its {SLICE_POINT_COLUMN}: its ({MSOA_COLUMN}, "
            f"{BAND_COLUMN}) cell's, else its {constituency}'s."
        )
    return None


#: The council-tax check's parameters that each declare a list of names: the
#: reduction columns on households and on persons, and the regions whose
#: households the check leaves out.
_COUNCIL_TAX_NAME_LISTS = (
    "household_reduction_columns",
    "person_reduction_columns",
    "excluded_regions",
)


def _without_excluded_regions(
    household: pd.DataFrame,
    person: pd.DataFrame,
    regions: tuple[str, ...],
    *,
    household_columns: tuple[str, ...],
    person_columns: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The household and person tables without the households whose
    ``region`` is one of ``regions``, and without those households' persons,
    each holding only the columns its caller reads: ``household_columns`` and
    ``person_columns``.

    The household ids are read over the whole table first, so a household
    left in cannot share an id with one taken out. Only the named columns are
    copied, which on a frame of many columns is a small part of it
    (microcosm#931). A named column keeps every column of its name, and one a
    table lacks is left out, so a missing or repeated column reaches the
    caller's own refusal as it would on the whole table. Refusals name
    columns only.
    """

    for entity, table, column in (
        ("household", household, "household_id"),
        ("household", household, "region"),
        ("person", person, "person_household_id"),
    ):
        if list(table.columns).count(column) != 1:
            raise ValueError(f"the {entity} table must hold one {column} column")
    ids = household["household_id"]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("household_id must name each household once")
    excluded = household["region"].isin(list(regions)).to_numpy(dtype=bool)
    leaves = person["person_household_id"].isin(ids[excluded]).to_numpy(dtype=bool)
    return (
        household.loc[~excluded, _columns_present(household, household_columns)],
        person.loc[~leaves, _columns_present(person, person_columns)],
    )


def _columns_present(table: pd.DataFrame, columns: tuple[str, ...]) -> list[str]:
    """``columns``, each once and in order, that ``table`` holds."""

    return [column for column in dict.fromkeys(columns) if column in table.columns]


def _council_tax_reduction_within_bill_gate(
    stage: str,
    parameters: Mapping[str, object],
    *,
    frame: object | None,
) -> GateResult:
    """Each household's council-tax reductions stay within its bill
    (microcosm#931).

    The check reads the phase's frame, and no receipt key beyond the stage
    match every stage-health check makes first. The households whose
    ``region`` is one of ``excluded_regions`` leave first, with the persons
    whose ``person_household_id`` names them. Then, through the shared
    :func:`~microcosm.build.bounded_amounts.amounts_within_bound`, each of a
    household's ``household_reduction_columns``, and each of its
    ``person_reduction_columns`` summed over its persons, must be at most its
    ``bill_column`` plus ``absolute_tolerance``, and every value read of the
    bill and of those columns must be finite and non-negative. A frame with
    no household left to check passes, and ``households_checked`` says so.

    Its details are booleans: ``households_checked``, one per reduction
    column under ``columns``, and ``finite_nonnegative``. A refusal's
    details hold the stage and the check alone. Its texts name the stage,
    the check and columns or parameters, never an id, a value or a count.
    """

    check = "council_tax_reduction_within_bill"
    if frame is None or not hasattr(frame, "table"):
        return _fail(
            stage,
            check,
            [f"{stage}: {check}: the check reads the phase's frame, which is absent."],
            {},
        )
    bill = parameters.get("bill_column")
    if not isinstance(bill, str) or not bill:
        return _fail(
            stage, check, [f"{stage}: {check}: bill_column must name a column."], {}
        )
    names: dict[str, tuple[str, ...]] = {}
    for key in _COUNCIL_TAX_NAME_LISTS:
        value = parameters.get(key)
        # Nonempty strings only: a number would otherwise be read as its digits.
        if _declared_names(value) is None or not all(
            isinstance(item, str) and item for item in value
        ):
            return _fail(
                stage, check, [f"{stage}: {check}: {key} must list names."], {}
            )
        names[key] = tuple(value)
    household_columns = names["household_reduction_columns"]
    person_columns = names["person_reduction_columns"]
    try:
        household = frame.table("household")
        person = frame.table("person")
    except (KeyError, ValueError):
        return _fail(
            stage,
            check,
            [f"{stage}: {check}: the phase's frame lacks a household or person table."],
            {},
        )
    try:
        if names["excluded_regions"]:
            household, person = _without_excluded_regions(
                household,
                person,
                names["excluded_regions"],
                household_columns=("household_id", bill, *household_columns),
                person_columns=("person_household_id", *person_columns),
            )
        verdicts = amounts_within_bound(
            {"household": household, "person": person},
            entity="household",
            id_column="household_id",
            bound_column=bill,
            same_entity_columns=household_columns,
            member_columns={"person": person_columns},
            membership_columns={"person": "person_household_id"},
            absolute_tolerance=parameters.get("absolute_tolerance"),
        )
    except ValueError as error:
        # Both refuse by texts that name tables and columns only.
        return _fail(stage, check, [f"{stage}: {check}: {error}"], {})
    failures = [
        f"{stage}: {check}: a household's {column} is not within its {bill}."
        for column in household_columns
        if not verdicts[column]
    ]
    failures.extend(
        f"{stage}: {check}: a household's {column}, summed over its persons, is "
        f"not within its {bill}."
        for column in person_columns
        if not verdicts[column]
    )
    columns = (*household_columns, *person_columns)
    if not verdicts[FINITE_NONNEGATIVE]:
        failures.append(
            f"{stage}: {check}: a value read of {bill} or of a reduction column "
            f"({', '.join(columns)}) is NaN, infinite or negative."
        )
    details = {
        "households_checked": not household.empty,
        "columns": {column: verdicts[column] for column in columns},
        FINITE_NONNEGATIVE: verdicts[FINITE_NONNEGATIVE],
    }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


#: The support bands the take-up receipts print (receipt_counts).
_SUPPORT_BANDS = frozenset({UK_WITHHELD, UK_BELOW_TEN_BAND, "10-29", "30+"})
#: The counts each band stands for, lowest and highest.
_SUPPORT_BAND_BOUNDS = {
    UK_WITHHELD: (1, UK_DISCLOSURE_FLOOR - 1),
    UK_BELOW_TEN_BAND: (UK_DISCLOSURE_FLOOR, 9),
    "10-29": (10, 29),
    "30+": (30, math.inf),
}


def _printed_count_bounds(count: object, *, label: str) -> tuple[float, float]:
    """The bounds of a count a receipt printed, refused if it printed none.

    A printed count is a non-negative integer or one of the receipts' bands
    (:func:`_count_bounds`); a missing value, a boolean, a float or another
    text is refused by ``label``.
    """

    if (
        isinstance(count, bool)
        or not isinstance(count, int | str)
        or (isinstance(count, str) and count not in _SUPPORT_BAND_BOUNDS)
        or (isinstance(count, int) and count < 0)
    ):
        raise ValueError(f"{label} must be a printed count, not {count!r}.")
    return _count_bounds(count)


def _count_bounds(count: object) -> tuple[float, float]:
    """The lowest and highest counts a receipt's count stands for.

    A band stands for its bounds. ``receipt_counts.rounded_count`` prints a
    count of ten or more to the nearest ten below a thousand and to the
    nearest hundred from a thousand, halves up, so a printed count stands for
    the counts that round to it; a smaller count is exact.
    """

    if isinstance(count, str):
        if count not in _SUPPORT_BAND_BOUNDS:
            raise ValueError(f"unknown count band {count!r}.")
        return _SUPPORT_BAND_BOUNDS[count]
    value = int(count)
    # The lowest count that rounds to a printed one: a count under ten prints
    # a band, and 995 to 999 print 1,000 (the third review of microcosm#1422).
    if value >= 1000:
        return max(value - 50, 995), value + 49
    if value >= 10:
        return max(value - 5, 10), value + 4
    return value, value


def _legacy_closure_take_up_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The Move to UC draw records a rate and its basis for every combination (#1308).

    The receipt withholds what a thin combination realizes, so the gate holds
    the contract it can read: the share is measured on the declared basis,
    every combination's rate is a probability from a declared source, its
    support is a printed band, and its unreachable flag is a boolean, a
    withheld "<3" or absent; the share claiming at closure is a share.
    """

    check = "legacy_closure_take_up"
    sources = {str(source) for source in parameters["rate_sources"]}
    failures: list[str] = []
    if evidence.get("p_basis") != parameters["p_basis"]:
        failures.append(
            f"{stage}: the share is measured on {evidence.get('p_basis')!r}, not "
            f"{parameters['p_basis']!r}."
        )
    combinations = evidence.get("combinations")
    if not isinstance(combinations, Mapping) or not combinations:
        failures.append(f"{stage}: the receipt carries no combinations.")
        combinations = {}
    withheld_flags = 0
    for name, combination in combinations.items():
        combination = _mapping(combination, label=f"{stage}.combinations.{name}")
        rate = _finite_number(combination.get("rate"), label=f"{stage}.{name}.rate")
        if not 0.0 <= rate <= 1.0:
            failures.append(f"{stage}: {name} draws at rate {rate}.")
        if combination.get("rate_source") not in sources:
            failures.append(
                f"{stage}: {name} takes its rate from "
                f"{combination.get('rate_source')!r}."
            )
        if combination.get("support") not in _SUPPORT_BANDS:
            failures.append(f"{stage}: {name} prints no support band.")
        flag = combination.get("rate_unreachable")
        if flag == UK_WITHHELD:
            withheld_flags += 1
        elif not (flag is None or isinstance(flag, bool)):
            failures.append(f"{stage}: {name} flags {flag!r} as unreachable.")
    # A drawn cohort on fewer than three sources prints the share withheld.
    printed = evidence.get("great_britain_weighted_share_claiming_at_closure")
    if printed != UK_WITHHELD:
        share = _finite_number(
            printed, label=f"{stage}.great_britain_weighted_share_claiming_at_closure"
        )
        if not 0.0 <= share <= 1.0:
            failures.append(f"{stage}: the share claiming at closure is {share}.")
    details = {
        "combinations": len(combinations),
        "unreachable_flags_withheld": withheld_flags,
        "share_claiming_at_closure_withheld": printed == UK_WITHHELD,
    }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


def _apprentice_draw_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """``is_apprentice`` realizes the contract's per-head rate (microcosm#1373).

    The receipt must carry the contract's rate for its build year under the
    declared key, a target equal to that rate times the weighted population
    aged 21 to 24, and its support as printed bands. Unless the eligible
    employees weigh no more than the target (cap-bound: every one of them is
    flagged), the flagged weight lies within
    ``maximum_relative_realization_deviation`` of the target. The relief the
    flags imply at the engine's own Class 1 schedule must stay at or below
    ``maximum_implied_relief``, HMRC's apprentice relief for every apprentice
    under 25 (Vahid's review of microcosm#1373, S1). A figure resting on one or
    two source households, which the receipt prints "<3", is named
    unchecked, never failed: a small-cell rule never stops a build (María's
    ruling of 2026-10-26).
    """

    from microcosm.build.uk_runtime.take_up_contract import load_uk_take_up_contract

    check = "apprentice_draw"
    receipt = _mapping(
        evidence.get("apprentice_receipt"), label=f"{stage}.apprentice_receipt"
    )
    tolerance = _finite_number(
        parameters["maximum_relative_realization_deviation"],
        label=f"{stage}.maximum_relative_realization_deviation",
    )
    if tolerance < 0.0:
        raise ValueError(
            f"{stage}: maximum_relative_realization_deviation must be >= 0."
        )
    ceiling = _finite_number(
        parameters["maximum_implied_relief"], label=f"{stage}.maximum_implied_relief"
    )
    rate_key = str(parameters["rate_key"])
    failures: list[str] = []
    if receipt.get("rate_key") != rate_key:
        failures.append(
            f"{stage}: the draw reads {receipt.get('rate_key')!r}, not {rate_key!r}."
        )
    build_year = receipt.get("build_year")
    if isinstance(build_year, bool) or not isinstance(build_year, int):
        raise ValueError(f"{stage}.build_year must be an integer, got {build_year!r}.")
    declared = load_uk_take_up_contract().rate(rate_key, build_year)
    rate = _finite_number(receipt.get("rate"), label=f"{stage}.rate")
    if rate != declared:
        failures.append(
            f"{stage}: the draw's rate {rate} is not the contract's {declared} "
            f"for {build_year}."
        )
    unchecked = [
        key
        for key in (
            "population_mass",
            "eligible_mass",
            "target",
            "realized_mass",
            "realization_deviation",
            "implied_relief",
        )
        if receipt.get(key) == UK_WITHHELD
    ]

    def _figure(key: str) -> float | None:
        if key in unchecked:
            return None
        return _finite_number(receipt.get(key), label=f"{stage}.{key}")

    population = _figure("population_mass")
    eligible = _figure("eligible_mass")
    target = _figure("target")
    realized = _figure("realized_mass")
    printed = _figure("realization_deviation")
    if (
        target is not None
        and population is not None
        and not math.isclose(
            target, rate * population, rel_tol=_FLOAT_RELATIVE_TOLERANCE
        )
    ):
        failures.append(
            f"{stage}: target {target} is not the rate times the population aged "
            f"21 to 24 ({rate * population})."
        )
    for key in ("population_support", "eligible_support", "flagged_support"):
        band = receipt.get(key)
        if band != 0 and band not in _SUPPORT_BANDS:
            failures.append(f"{stage}: {key} {band!r} is not a printed band.")
    cap_bound = receipt.get("cap_bound")
    if not isinstance(cap_bound, bool):
        raise ValueError(f"{stage}.cap_bound must be a boolean, got {cap_bound!r}.")
    if target is not None and eligible is not None:
        shortfall = target > 0.0 and eligible <= target
        if cap_bound != shortfall:
            failures.append(
                f"{stage}: cap_bound is {cap_bound} with eligible weight {eligible} "
                f"against target {target}."
            )
    relative: float | None = None
    if realized is not None and target is not None:
        if printed is not None and not math.isclose(
            printed, realized - target, rel_tol=1e-9, abs_tol=1e-6 * max(target, 1.0)
        ):
            failures.append(
                f"{stage}: realization_deviation {printed} is not realized minus "
                f"target ({realized - target})."
            )
        if cap_bound:
            if eligible is not None and not math.isclose(
                realized, eligible, rel_tol=1e-9
            ):
                failures.append(
                    f"{stage}: a cap-bound draw flags every eligible employee, but "
                    f"{realized} of {eligible} is flagged."
                )
        else:
            relative = (
                abs(realized - target) / target if target > 0.0 else float(realized > 0)
            )
            if relative > tolerance:
                failures.append(
                    f"{stage}: the flagged weight is {relative:.4f} of the target "
                    f"away from it, above {tolerance}."
                )
    relief = receipt.get("implied_relief")
    implied: float | None = None
    if relief is None:
        failures.append(
            f"{stage}: the receipt records no implied relief, so the draw cannot be "
            "held below HMRC's apprentice relief."
        )
    elif relief != UK_WITHHELD:
        implied = _finite_number(relief, label=f"{stage}.implied_relief")
        if implied > ceiling:
            failures.append(
                f"{stage}: the flags imply {implied:,.0f} of relief, above the "
                f"{ceiling:,.0f} ceiling."
            )
    details = {
        "rate_key": rate_key,
        "rate": rate,
        "target": target,
        "cap_bound": cap_bound,
        "relative_realization_deviation": relative,
        "implied_relief": implied,
        "maximum_implied_relief": ceiling,
        "figures_unchecked_small_cells": unchecked,
    }
    if failures:
        return _fail(stage, check, failures, details)
    return _pass(stage, check, details)


def _isa_subscriptions_invariants_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """ISA subscriptions keep the rules any population must (microcosm#1415).

    Fails on any record the receipt counts against them (non-finite values, the
    overall and Lifetime ISA limits, ages, holding what is paid into, both parts of
    a both-type subscription, negative amounts) and on person balances that do not
    sum to the household draws within ``maximum_household_sum_error_gbp``. None of
    these depends on the population, so the entry is no population fact check and
    the synthetic smoke build blocks on it (review of microcosm#1421).
    """

    check = "isa_subscriptions_invariants"
    sum_tolerance = _finite_number(
        parameters["maximum_household_sum_error_gbp"],
        label=f"{stage}.maximum_household_sum_error_gbp",
    )
    failures: list[str] = []
    checks = _mapping(evidence.get("checks"), label=f"{stage}.checks")
    violations = _mapping(checks.get("violations"), label=f"{stage}.violations")
    for name, count in violations.items():
        if count != 0:
            failures.append(f"{stage}: {count} record(s) break {name}.")
    split = _mapping(evidence.get("balance_split"), label=f"{stage}.balance_split")
    error = _finite_number(
        split.get("max_abs_household_sum_error_gbp"),
        label=f"{stage}.max_abs_household_sum_error_gbp",
    )
    if error > sum_tolerance:
        failures.append(
            f"{stage}: person balances miss the household draws by up to {error} GBP."
        )
    return GateResult(
        name="stage_health",
        passed=not failures,
        failures=tuple(failures),
        details={"stage": stage, "check": check, "violations": dict(violations)},
    )


def _isa_subscriptions_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """ISA subscriptions meet HMRC's Table 9.4 totals (microcosm#1415).

    Fails on the 2024-25 cash and stocks-and-shares totals off Table 9.4's 2024-25
    amounts, the Lifetime ISA total off Table 9.4's Lifetime ISA amount or the
    both-type split's stocks-and-shares total off its residual by more than
    ``maximum_relative_total_deviation`` (a reported saturation is named, not
    failed). Cells short of eligible adults are named, never failed: the stage
    invents no holders, and how far the result sits from HMRC's tables after
    calibration is a measurement, not a gate (María's ruling of 28 October 2026).
    These are population facts, so a synthetic smoke build records them without
    blocking; the rules any population must keep are
    ``_isa_subscriptions_invariants_gate``.
    """

    check = "isa_subscriptions"
    tolerance = _finite_number(
        parameters["maximum_relative_total_deviation"],
        label=f"{stage}.maximum_relative_total_deviation",
    )
    failures: list[str] = []
    growth = _mapping(evidence.get("growth"), label=f"{stage}.growth")
    named: list[str] = []
    for kind in ("cash", "stocks_and_shares"):
        target = _finite_number(
            growth.get(f"{kind}_target_gbp"), label=f"{stage}.{kind}_target_gbp"
        )
        achieved = _finite_number(
            growth.get(f"{kind}_achieved_gbp"), label=f"{stage}.{kind}_achieved_gbp"
        )
        if target > 0 and abs(achieved - target) / target > tolerance:
            failures.append(
                f"{stage}: 2024-25 {kind} subscriptions miss Table 9.4's 2024-25 "
                "amount."
            )
    both = _mapping(evidence.get("both_type_split"), label=f"{stage}.both_type_split")
    if both.get("saturated"):
        named.append(f"both_type_split:{both['saturated']}")
    else:
        target = _finite_number(
            both.get("stocks_and_shares_target_gbp"), label=f"{stage}.both_target"
        )
        achieved = _finite_number(
            both.get("stocks_and_shares_achieved_gbp"), label=f"{stage}.both_achieved"
        )
        if target > 0 and abs(achieved - target) / target > tolerance:
            failures.append(f"{stage}: the both-type split misses its residual.")
    lifetime = _mapping(evidence.get("lifetime_isa"), label=f"{stage}.lifetime_isa")
    if lifetime.get("saturated"):
        named.append(f"lifetime_isa:{lifetime['saturated']}")
    else:
        target = _finite_number(
            lifetime.get("target_gbp"), label=f"{stage}.lisa_target"
        )
        achieved = _finite_number(
            lifetime.get("achieved_gbp"), label=f"{stage}.lisa_achieved"
        )
        if target > 0 and abs(achieved - target) / target > tolerance:
            failures.append(f"{stage}: Lifetime ISA payments miss Table 9.4's amount.")
    selection = _mapping(evidence.get("selection"), label=f"{stage}.selection")
    # Subscribers the eligible holders could not supply: the stage invents none.
    for isa_type, steps in selection.items():
        for step, receipt in _mapping(steps, label=f"{stage}.{isa_type}").items():
            if not isinstance(receipt, Mapping):
                continue
            unmet = float(receipt.get("shortfall_weight_unmet") or 0.0)
            if unmet > 0:
                named.append(f"selection:{isa_type}:{step}:shortfall_weight_unmet")
    return GateResult(
        name="stage_health",
        passed=not failures,
        failures=tuple(failures),
        details={
            "stage": stage,
            "check": check,
            "saturations_named": named,
            "selection": dict(selection),
            # People who pay in (a positive payment), not every eligible holder:
            # was_lisa already anchors the holders to HMRC's accounts.
            "lifetime_isa_paying_weight": lifetime.get("paying_weight"),
            "lifetime_isa_hmrc_accounts_subscribed": lifetime.get(
                "hmrc_accounts_subscribed"
            ),
        },
    )


def _was_lisa_anchor_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The anchored Lifetime ISA holders reach HMRC's payers (microcosm#1415).

    After the financial-wealth cap the weighted holders at the counted ages lie
    within ``maximum_relative_deviation`` of the anchor's target, or at or above it
    when the drawn holders already were (no shift), and a positive shift removes no
    holder (the same keyed uniforms decide ownership). A target above what the
    largest shift reaches is named, not failed, and so are unshifted holders above
    the target: the anchor only adds holders, so it cannot correct the base
    model's overshoot.
    """

    check = "was_lisa_anchor"
    tolerance = _finite_number(
        parameters["maximum_relative_deviation"],
        label=f"{stage}.maximum_relative_deviation",
    )
    model = _mapping(evidence.get("ownership_model"), label=f"{stage}.ownership_model")
    anchor = _mapping(model.get("anchor"), label=f"{stage}.anchor")
    target = _finite_number(
        anchor.get("target_holders"), label=f"{stage}.target_holders"
    )
    achieved = _finite_number(
        evidence.get("anchored_holders_after_cap"),
        label=f"{stage}.anchored_holders_after_cap",
    )
    shift = _finite_number(anchor.get("logit_shift"), label=f"{stage}.logit_shift")
    saturated = anchor.get("saturated")
    failures: list[str] = []
    named: list[str] = [] if saturated is None else [f"anchor:{saturated}"]
    if target <= 0:
        failures.append(f"{stage}: the anchor's target must be positive.")
    elif shift < 0:
        failures.append(f"{stage}: the anchor's shift must not be negative.")
    elif saturated is not None:
        pass
    elif shift == 0:
        if achieved < target * (1.0 - tolerance):
            failures.append(
                f"{stage}: unshifted holders after the cap fall below the target."
            )
        elif achieved > target * (1.0 + tolerance):
            # The anchor only adds holders, so it cannot bring an overshoot of the
            # base model down: named for the build report, not failed.
            named.append("anchor:unshifted_holders_above_target")
    elif abs(achieved - target) / target > tolerance:
        failures.append(
            f"{stage}: anchored holders after the cap miss the target by more than "
            f"{tolerance:.2%}."
        )
    if anchor.get("removed_holders") != 0:
        failures.append(f"{stage}: the anchor removed holders.")
    return GateResult(
        name="stage_health",
        passed=not failures,
        failures=tuple(failures),
        details={
            "stage": stage,
            "check": check,
            "anchor": dict(anchor),
            "saturations_named": named,
        },
    )


def _company_cars_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """Company cars keep their invariants (dashboard #316).

    Fails on any record the receipt counts against an invariant (a non-finite or
    negative value, a holder without a list price, an input written for someone
    without a car, an unknown fuel type, a CO2 figure missing for a car that emits
    it or set for an electric car, private fuel on an electric car, contributions
    above the list price, an electric range on a car outside 1 to 50 g/km, an SPI
    benefit above its EPB, a tape row's employee pension contribution above its
    carved pay, a tape row's PAY below zero or its PAY + EPB moved by the benefits
    a row without EPB moves between them). It also fails when, on any tape row,
    pay plus the car and fuel benefits the engine computes again on the stage's
    output misses the pay the row brought in by more than
    ``maximum_pay_identity_error_gbp``: the carve-out assumes how the engine
    prices a car, so an engine that prices it otherwise fails here. How far
    the calibrated holders, taxable value and fuels sit from HMRC's tables is
    the target-fit gate's, which binds them (María's ruling of 3 November
    2026); the CO2 bands and list prices are compared by hand.
    """

    check = "company_cars"
    tolerance = _finite_number(
        parameters["maximum_pay_identity_error_gbp"],
        label=f"{stage}.maximum_pay_identity_error_gbp",
    )
    failures: list[str] = []
    checks = _mapping(evidence.get("checks"), label=f"{stage}.checks")
    violations = _mapping(checks.get("violations"), label=f"{stage}.violations")
    if not violations:
        failures.append(f"{stage}: the receipt counts no invariant.")
    for name, count in violations.items():
        if count != 0:
            failures.append(
                f"{stage}: rows of {count} source household(s) break {name}."
            )
    carve = _mapping(evidence.get("spi_carve_out"), label=f"{stage}.spi_carve_out")
    error = _finite_number(
        carve.get("max_abs_pay_identity_error_gbp"),
        label=f"{stage}.max_abs_pay_identity_error_gbp",
    )
    if error > tolerance:
        failures.append(
            f"{stage}: tape-row pay plus the engine's company car benefits "
            f"misses the pay the stage received by up to {error} GBP."
        )
    holders = _mapping(evidence.get("holders"), label=f"{stage}.holders")
    return GateResult(
        name="stage_health",
        passed=not failures,
        failures=tuple(failures),
        details={"stage": stage, "check": check, "holders": dict(holders)},
    )


def _occupation_redraw_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The occupation redraw's held-out evidence (microcosm#1490).

    Fails when the evidence was not measured; when the model's out-of-fold log
    loss is not ``minimum_log_loss_gain`` below the constant's; when the blend
    loses more than ``maximum_blend_log_loss_excess`` to its better learner;
    when the calibration slope leaves ``calibration_slope_bounds`` or the Platt
    fit fell back to class rates; or when the occupation shares miss the
    observed ones by more than ``maximum_pay_band_share_gap`` (weighted mean
    over the pay bands) or ``maximum_status_group_share_gap`` (largest status
    group).
    """

    check = "occupation_redraw"
    minimum_gain = _finite_number(
        parameters["minimum_log_loss_gain"], label=f"{stage}.minimum_log_loss_gain"
    )
    low, high = (
        _finite_number(bound, label=f"{stage}.calibration_slope_bounds")
        for bound in parameters["calibration_slope_bounds"]
    )
    maximum_pay = _finite_number(
        parameters["maximum_pay_band_share_gap"],
        label=f"{stage}.maximum_pay_band_share_gap",
    )
    maximum_status = _finite_number(
        parameters["maximum_status_group_share_gap"],
        label=f"{stage}.maximum_status_group_share_gap",
    )
    maximum_excess = _finite_number(
        parameters["maximum_blend_log_loss_excess"],
        label=f"{stage}.maximum_blend_log_loss_excess",
    )
    held_out = _mapping(evidence.get("held_out"), label=f"{stage}.held_out")
    details: dict[str, object] = {"stage": stage, "check": check}
    if held_out.get("status") != "measured":
        return GateResult(
            name="stage_health",
            passed=False,
            failures=(
                f"{stage}: the held-out evidence was not measured "
                f"({held_out.get('reason')}).",
            ),
            details=details,
        )
    failures: list[str] = []
    losses = _mapping(held_out.get("log_loss"), label=f"{stage}.held_out.log_loss")
    model = _finite_number(losses.get("model"), label=f"{stage}.log_loss.model")
    constant = _finite_number(
        losses.get("marginal"), label=f"{stage}.log_loss.marginal"
    )
    if constant - model < minimum_gain:
        failures.append(
            f"{stage}: the model's log loss ({model:.4f}) is less than "
            f"{minimum_gain} below the constant's ({constant:.4f})."
        )
    learners = {
        name: _finite_number(losses[name], label=f"{stage}.log_loss.{name}")
        for name in ("boosted", "spline_logit")
        if name in losses
    }
    if len(learners) == 2 and model > min(learners.values()) + maximum_excess:
        failures.append(
            f"{stage}: the blend's log loss ({model:.4f}) exceeds its better "
            f"learner's ({min(learners.values()):.4f}) by more than {maximum_excess}."
        )
    slope = held_out.get("calibration_slope")
    if slope is None or held_out.get("calibration_outcome") != "cross_fitted":
        failures.append(f"{stage}: the calibration slope could not be fitted.")
    else:
        value = _finite_number(slope, label=f"{stage}.calibration_slope")
        if not low <= value <= high:
            failures.append(
                f"{stage}: the calibration slope {value:.3f} is outside [{low}, {high}]."
            )
    pay_gap = _finite_number(
        held_out.get("pay_band_share_gap_mean"),
        label=f"{stage}.pay_band_share_gap_mean",
    )
    if pay_gap > maximum_pay:
        failures.append(
            f"{stage}: occupation shares miss within the pay bands by {pay_gap:.4f} "
            f"on average, above {maximum_pay}."
        )
    status_gap = _finite_number(
        held_out.get("status_group_share_gap_max"),
        label=f"{stage}.status_group_share_gap_max",
    )
    if status_gap > maximum_status:
        failures.append(
            f"{stage}: occupation shares miss within a status group by {status_gap:.4f}, "
            f"above {maximum_status}."
        )
    details.update({"log_loss": dict(losses), "calibration_slope": slope})
    return GateResult(
        name="stage_health",
        passed=not failures,
        failures=tuple(failures),
        details=details,
    )


def _sub_major_draw_gate(
    stage: str,
    evidence: Mapping[str, object],
    parameters: Mapping[str, object],
) -> GateResult:
    """The APS sub-major draw's held-out and frame evidence (microcosm#1490).

    Fails when the evidence was not measured; when the model's out-of-fold log
    loss, pooled over the major groups, is not ``minimum_log_loss_gain`` below
    the constant's; when the blend loses more than
    ``maximum_blend_log_loss_excess`` to its better learner; when a major
    group's calibration slope leaves ``calibration_slope_bounds`` or its Platt
    fit fell back to class rates; when the pooled sub-major share gaps exceed
    ``maximum_pay_band_share_gap`` within pay bands or
    ``maximum_region_share_gap`` within regions; or when the FRS rows'
    expected shares miss the donors' in some major group by more than
    ``maximum_frame_share_gap``.
    """

    check = "sub_major_draw"
    minimum_gain = _finite_number(
        parameters["minimum_log_loss_gain"], label=f"{stage}.minimum_log_loss_gain"
    )
    low, high = (
        _finite_number(bound, label=f"{stage}.calibration_slope_bounds")
        for bound in parameters["calibration_slope_bounds"]
    )
    maximum_pay = _finite_number(
        parameters["maximum_pay_band_share_gap"],
        label=f"{stage}.maximum_pay_band_share_gap",
    )
    maximum_region = _finite_number(
        parameters["maximum_region_share_gap"],
        label=f"{stage}.maximum_region_share_gap",
    )
    maximum_excess = _finite_number(
        parameters["maximum_blend_log_loss_excess"],
        label=f"{stage}.maximum_blend_log_loss_excess",
    )
    maximum_frame = _finite_number(
        parameters["maximum_frame_share_gap"],
        label=f"{stage}.maximum_frame_share_gap",
    )
    held_out = _mapping(evidence.get("held_out"), label=f"{stage}.held_out")
    details: dict[str, object] = {"stage": stage, "check": check}
    if held_out.get("status") != "measured":
        return GateResult(
            name="stage_health",
            passed=False,
            failures=(
                f"{stage}: the held-out evidence was not measured "
                f"({held_out.get('reason')}).",
            ),
            details=details,
        )
    failures: list[str] = []
    losses = _mapping(held_out.get("log_loss"), label=f"{stage}.held_out.log_loss")
    model = _finite_number(losses.get("model"), label=f"{stage}.log_loss.model")
    constant = _finite_number(
        losses.get("marginal"), label=f"{stage}.log_loss.marginal"
    )
    if constant - model < minimum_gain:
        failures.append(
            f"{stage}: the model's pooled log loss ({model:.4f}) is less than "
            f"{minimum_gain} below the constant's ({constant:.4f})."
        )
    learners = {
        name: _finite_number(losses[name], label=f"{stage}.log_loss.{name}")
        for name in ("boosted", "spline_logit")
        if name in losses
    }
    if len(learners) == 2 and model > min(learners.values()) + maximum_excess:
        failures.append(
            f"{stage}: the blend's pooled log loss ({model:.4f}) exceeds its better "
            f"learner's ({min(learners.values()):.4f}) by more than {maximum_excess}."
        )
    groups = _mapping(held_out.get("major_groups"), label=f"{stage}.major_groups")
    slopes: dict[str, object] = {}
    for group, entry in groups.items():
        entry = _mapping(entry, label=f"{stage}.major_groups.{group}")
        slope = entry.get("calibration_slope")
        slopes[str(group)] = slope
        if slope is None or entry.get("calibration_outcome") != "cross_fitted":
            failures.append(
                f"{stage}: the calibration slope of {group} could not be fitted."
            )
            continue
        value = _finite_number(slope, label=f"{stage}.{group}.calibration_slope")
        if not low <= value <= high:
            failures.append(
                f"{stage}: the calibration slope of {group} ({value:.3f}) is "
                f"outside [{low}, {high}]."
            )
    for key, maximum, label in (
        ("pay_band_share_gap", maximum_pay, "pay bands"),
        ("region_share_gap", maximum_region, "regions"),
    ):
        gap = _finite_number(held_out.get(key), label=f"{stage}.{key}")
        if gap > maximum:
            failures.append(
                f"{stage}: sub-major shares miss within the {label} by {gap:.4f} "
                f"on average, above {maximum}."
            )
    frame = _mapping(
        evidence.get("frame_against_donors"), label=f"{stage}.frame_against_donors"
    )
    frame_gap = frame.get("share_gap_max")
    if frame_gap is None:
        failures.append(f"{stage}: no major group compares the FRS rows with donors.")
    else:
        value = _finite_number(frame_gap, label=f"{stage}.frame_share_gap_max")
        if value > maximum_frame:
            failures.append(
                f"{stage}: the FRS rows' expected sub-major shares miss the donors' "
                f"by {value:.4f} in a major group, above {maximum_frame}."
            )
    details.update(
        {
            "log_loss": dict(losses),
            "calibration_slopes": slopes,
            "frame_share_gap_max": frame_gap,
        }
    )
    return GateResult(
        name="stage_health",
        passed=not failures,
        failures=tuple(failures),
        details=details,
    )
