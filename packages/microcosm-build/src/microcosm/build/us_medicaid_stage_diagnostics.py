"""Opt-in Medicaid comparison before calibration (microcosm#2035).

Capture medicaid_pass(view, values) in the national eligibility_recorder or
in both ACS medicaid_eligibility calls (concatenate donor and ACS snapshots).
Both give the eligibility run's codes; values is the first array that
split_us_medicaid_eligibility_codes returns for them. For ACS, capture the
actual Medicaid view after SSI assignment. Keep all persons, including
children and stored false flags. Immediately after the stage, supply an
evaluator that runs both person outputs on a fresh engine and returns
medicaid_pass(view, eligibility, enrollment). Never reuse the pre-pass
cache. Nothing here runs an engine or identifies a cause.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.medicaid_take_up import (
    US_MEDICAID_ELIGIBILITY_COLUMN,
    US_MEDICAID_TAKE_UP_VARIABLE,
    MedicaidEnrollmentSubstitution,
    _normalize_state_fips,
    with_us_medicaid_state_population_weights,
)
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_POSTAL
from microcosm.frame import US_SCHEMA, Frame

Evaluator = Callable[[Frame], pd.DataFrame]
Record = dict[str, Any]


def _require(table: pd.DataFrame, *columns: str) -> None:
    if (
        not isinstance(table, pd.DataFrame)
        or not table.columns.is_unique
        or not set(columns) <= set(table.columns)
    ):
        raise ValueError(f"Expected unique columns including {columns}.")


def _states(values: pd.Series) -> np.ndarray:
    # National frames may also carry byte strings (_state_fips_text).
    if pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values):
        values = values.map(lambda v: v.decode() if isinstance(v, bytes) else v)
        values = values.astype("string").str.strip()
    codes = _normalize_state_fips(values.to_numpy())
    if not set(codes).issubset(US_STATE_FIPS_TO_POSTAL):
        raise ValueError("Invalid state_fips.")
    return codes


def _amounts(values: pd.Series) -> np.ndarray:
    amounts = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("Expected finite nonnegative weights or counts.")
    return amounts


def _flags(values: pd.Series) -> np.ndarray:
    if not values.isin([0, 1]).all():
        raise ValueError("Missing or invalid Medicaid boolean values.")
    return values.to_numpy(dtype=bool)


def _people(frame: Frame) -> pd.DataFrame:
    if frame.schema != US_SCHEMA:
        raise ValueError("Expected a US frame.")
    person = frame.table("person")
    _require(person, "person_id", "person_household_id")
    table = person[["person_id", "person_household_id"]].reset_index(drop=True).copy()
    table["state_fips"] = _states(frame.broadcast("state_fips"))
    table["person_weight"] = frame.resolve_weights("person").values
    return table


def medicaid_pass(
    view: Frame,
    is_medicaid_eligible: np.ndarray,
    medicaid_enrolled: np.ndarray | None = None,
) -> pd.DataFrame:
    """Bind raw, person-ordered engine vectors to this view before it changes.

    Keep this intermediate table private. Only the aggregate reports may leave
    the comparison. The original pass needs eligibility alone.
    """
    table = _people(view)
    outputs = {US_MEDICAID_ELIGIBILITY_COLUMN: is_medicaid_eligible}
    if medicaid_enrolled is not None:
        outputs["medicaid_enrolled"] = medicaid_enrolled
    for name, values in outputs.items():
        if not isinstance(values, np.ndarray) or values.shape != (len(table),):
            raise ValueError(f"Expected one {name} result per person in view order.")
        table[name] = _flags(pd.Series(values))
    return table


def _indexed(table: pd.DataFrame) -> pd.DataFrame:
    _require(table, "person_id", "person_household_id", "state_fips", "person_weight")
    for key in ("person_id", "person_household_id"):
        values = table[key]
        kind = pd.api.types.infer_dtype(values)
        if values.isna().any() or kind not in {"integer", "string"}:
            raise ValueError(f"Missing or ambiguous {key}.")
        if kind == "string" and values.str.strip().eq("").any():
            raise ValueError(f"Blank {key}.")
    if table["person_id"].duplicated().any():
        raise ValueError("Duplicate person_id.")
    return table.set_index("person_id")


def _align(stage: pd.DataFrame, snapshot: pd.DataFrame) -> pd.DataFrame:
    keyed = _indexed(snapshot)
    if len(keyed) != len(stage) or not stage.index.isin(keyed.index).all():
        raise ValueError("Medicaid pass must cover the same people as assignment.")
    aligned = keyed.reindex(stage.index)
    if (
        not np.array_equal(aligned["person_household_id"], stage["person_household_id"])
        or not np.array_equal(_states(aligned["state_fips"]), stage["state_fips"])
        or not np.array_equal(
            _amounts(aligned["person_weight"]), stage["person_weight"]
        )
    ):
        raise ValueError("Household, state or weight changed between passes.")
    return aligned


def _by_state(table: pd.DataFrame, *columns: str) -> pd.DataFrame:
    _require(table, "state_fips", *columns)
    keyed = table.set_index(_states(table["state_fips"]))
    if not keyed.index.is_unique:
        raise ValueError("Expected a single record per state.")
    for column in columns:
        keyed[column] = _amounts(keyed[column])
    return keyed


def _flows(group: pd.DataFrame, target: float | None) -> Record:
    weights = group["person_weight"].to_numpy()
    before = group["eligible_before"].to_numpy()
    after = group["eligible_after"].to_numpy()
    flag = group[US_MEDICAID_TAKE_UP_VARIABLE].to_numpy()
    assigned = before & flag
    delivered = group["medicaid_enrolled"].to_numpy()
    assigned_weight = math.fsum(weights[assigned])
    delivered_weight = math.fsum(weights[delivered])
    difference = assigned_weight - delivered_weight
    loss = math.fsum(weights[assigned & ~delivered])
    gain = math.fsum(weights[delivered & ~assigned])
    # Four rounded fsum totals and two subtractions. Allow one ULP each
    # at the largest total's scale, including cancellation near zero.
    tolerance = 6 * math.ulp(max(assigned_weight, delivered_weight))
    if abs((loss - gain) - difference) > tolerance:
        raise ArithmeticError("Medicaid enrollment flows do not reconcile.")
    coverage = "missing_target" if target is None else "complete"
    if group.empty:
        coverage = "no_people"
    comparable = not group.empty and target is not None
    return {
        "coverage": coverage,
        "people": len(group),
        "target": target,
        "eligible_before": None if group.empty else math.fsum(weights[before]),
        "eligible_after": None if group.empty else math.fsum(weights[after]),
        "assigned": None if group.empty else assigned_weight,
        "delivered": None if group.empty else delivered_weight,
        # Overlapping consistency checks, independent of eligibility in the
        # original pass. Retain the evaluator's answers for diagnosis.
        "delivered_without_flag": None
        if group.empty
        else math.fsum(weights[delivered & ~flag]),
        "delivered_while_ineligible": None
        if group.empty
        else math.fsum(weights[delivered & ~after]),
        "loss": None if group.empty else loss,
        "gain": None if group.empty else gain,
        "assigned_minus_delivered": None if group.empty else difference,
        "assigned_minus_target": assigned_weight - target if comparable else None,
        "delivered_minus_target": delivered_weight - target if comparable else None,
    }


def _local(
    group: pd.DataFrame, target: float | None, receipt: pd.Series | None
) -> Record:
    donor = group.loc[~group["acs"]]
    donor_flows = _flows(donor, None)
    fixed = donor_flows["assigned"] or 0.0
    if receipt is not None:
        # The stage sums with pandas. Reconcile that total against the
        # independently summed donor view, then retain the stage's rounding.
        if not math.isclose(
            receipt["donor_enrolled_weight"], fixed, rel_tol=1e-12, abs_tol=1e-9
        ):
            raise ValueError("ACS receipt disagrees with donor enrollment.")
        fixed = float(receipt["donor_enrolled_weight"])
    residual = None if target is None else max(0.0, target - fixed)
    acs = _flows(group.loc[group["acs"]], residual)
    pooled = _flows(group, target)
    if receipt is not None:
        for key, expected in (
            ("cms_count", target),
            ("residual_target", residual),
            ("acs_enrolled_weight", acs["assigned"] or 0.0),
            ("pooled_enrolled_weight", pooled["assigned"] or 0.0),
        ):
            if not math.isclose(receipt[key], expected, rel_tol=1e-12, abs_tol=1e-9):
                raise ValueError(f"ACS receipt disagrees with the stage at {key}.")
    return {
        **acs,
        "donor_people": len(donor),
        "donor_coverage": "no_people" if donor.empty else "complete",
        "donor_assigned": fixed,
        "donor_delivered": donor_flows["delivered"],
        "donor_delivered_without_flag": donor_flows["delivered_without_flag"],
        "donor_delivered_while_ineligible": donor_flows["delivered_while_ineligible"],
        "pooled_with_fixed_donors": (acs["delivered"] or 0.0) + fixed
        if len(group)
        else None,
        "pooled": pooled,
    }


def _acs_evidence(
    people: pd.DataFrame,
    receipt: Mapping[str, Any],
    targets: pd.DataFrame,
) -> tuple[pd.DataFrame, Sequence[Mapping[str, object]]]:
    if (
        not people["acs"].any()
        or people.groupby("person_household_id")["acs"].nunique().gt(1).any()
    ):
        raise ValueError("Expected whole ACS households.")
    try:
        medicaid = receipt["medicaid"]
        substitutions = medicaid["diagnostics"]["medicaid_enrollment_substitutions"]
        evidence_rows = medicaid["state_targets"]
    except (TypeError, KeyError) as exc:
        raise ValueError("Incomplete ACS Medicaid receipt.") from exc
    receipts = _by_state(
        pd.DataFrame(evidence_rows),
        "cms_count",
        "donor_enrolled_weight",
        "residual_target",
        "acs_enrolled_weight",
        "pooled_enrolled_weight",
    )
    if set(receipts.index) != set(targets.index):
        raise ValueError("ACS receipt and targets cover different states.")
    return receipts, substitutions


def compare_medicaid_stage(
    frame: Frame,
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    state_targets: pd.DataFrame,
    state_population_targets: pd.DataFrame | None = None,
    substitutions: Sequence[Mapping[str, object]] = (),
    acs_receipt: Mapping[str, Any] | None = None,
) -> Record:
    """Compare original eligibility × assigned flags with fresh engine enrollment.

    Pass the same CMS table and optional PEP table used for assignment.
    With an ACS receipt, report the ACS contribution against the residual,
    and the full fresh pool against CMS. Gaps subtract the target.
    CHIP and other coverage inputs reflect the stage at evaluation time.
    Enrollment without a take-up flag or without fresh eligibility warrants
    investigation before interpreting gaps. Neither check proves freshness.
    """
    people = _indexed(_people(frame))
    person = frame.table("person")
    _require(person, US_MEDICAID_TAKE_UP_VARIABLE)
    people[US_MEDICAID_TAKE_UP_VARIABLE] = _flags(person[US_MEDICAID_TAKE_UP_VARIABLE])
    _require(before, US_MEDICAID_ELIGIBILITY_COLUMN)
    _require(after, US_MEDICAID_ELIGIBILITY_COLUMN, "medicaid_enrolled")
    initial = _align(people, before)
    fresh = _align(people, after)
    people["eligible_before"] = _flags(initial[US_MEDICAID_ELIGIBILITY_COLUMN])
    people["eligible_after"] = _flags(fresh[US_MEDICAID_ELIGIBILITY_COLUMN])
    people["medicaid_enrolled"] = _flags(fresh["medicaid_enrolled"])
    targets = _by_state(state_targets, "target")
    scaling = {}
    basis = "pre_calibration_design_weights"
    receipts = None
    if acs_receipt is not None:
        if len(substitutions):
            raise ValueError("ACS substitutions must come from the stage receipt.")
        if state_population_targets is not None:
            raise ValueError("ACS uses pooled frame weights.")
        tag = spine_column("person")
        _require(person, tag)
        if not person[tag].isin([ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE]).all():
            raise ValueError("Unknown or missing ACS/donor origin.")
        people["acs"] = person[tag].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool)
        receipts, substitutions = _acs_evidence(people, acs_receipt, targets)
        basis = "pooled_pre_calibration_frame_person_weights"
    elif state_population_targets is not None and not state_population_targets.empty:
        _require(state_population_targets, "state_fips", "population")
        people, scaling = with_us_medicaid_state_population_weights(
            people, state_population_targets
        )
        basis = "state_population_scaled_pre_calibration_weights"

    groups = people.groupby("state_fips")
    rows = []
    for code in sorted(set(groups.groups) | set(targets.index)):
        group = groups.get_group(code) if code in groups.groups else people.iloc[:0]
        target = float(targets.at[code, "target"]) if code in targets.index else None
        source = (
            targets.at[code, "source_record_id"]
            if code in targets.index and "source_record_id" in targets
            else None
        )
        if receipts is None:
            row = _flows(group, target)
        else:
            evidence = receipts.loc[code] if code in receipts.index else None
            row = _local(group, target, evidence)
        rows.append(
            {
                "state_fips": code,
                "source_record_id": None if pd.isna(source) else str(source),
                **scaling.get(code, {}),
                **row,
            }
        )

    allowed = {field.name for field in fields(MedicaidEnrollmentSubstitution)} | {
        "applied",
        "stale",
    }
    return {
        "route": "national" if acs_receipt is None else "acs_local",
        "weights_basis": basis,
        "evaluation_basis": {
            "coverage_inputs": "stage_time_before_calibration",
            "eligible_before": "national"
            if acs_receipt is None
            else "donor_and_acs_separate",
            "eligible_after_and_enrolled": "national"
            if acs_receipt is None
            else "donor_and_acs_pooled",
        },
        "medicaid_enrollment_substitutions": [
            {k: v for k, v in record.items() if k in allowed}
            for record in substitutions
        ],
        "states": rows,
    }


def _evaluate_assigned(frame: Frame, evaluate: Evaluator) -> pd.DataFrame:
    # ACS input preparation edits tables in place. Give the evaluator its
    # own view, with even nonparticipants and ineligible people present.
    person = frame.table("person")
    _require(person, US_MEDICAID_TAKE_UP_VARIABLE)
    _flags(person[US_MEDICAID_TAKE_UP_VARIABLE])
    return evaluate(frame.select(np.ones(frame.n("person"), dtype=bool)))


def national_medicaid_diagnostics(
    frame: Frame,
    before: pd.DataFrame,
    *,
    evaluate: Evaluator,
    state_targets: pd.DataFrame,
    state_population_targets: pd.DataFrame | None = None,
    substitutions: Sequence[Mapping[str, object]] = (),
) -> Record:
    """Evaluate the assigned national frame before the signal gate and calibration."""
    return compare_medicaid_stage(
        frame,
        before,
        _evaluate_assigned(frame, evaluate),
        state_targets=state_targets,
        state_population_targets=state_population_targets,
        substitutions=substitutions,
    )


def acs_medicaid_diagnostics(
    frame: Frame,
    before: pd.DataFrame,
    *,
    evaluate: Evaluator,
    state_targets: pd.DataFrame,
    receipt: Mapping[str, Any],
) -> Record:
    """Evaluate all assigned households, keeping fixed donor evidence separate."""
    if not isinstance(receipt, Mapping) or not isinstance(
        receipt.get("medicaid"), Mapping
    ):
        raise ValueError("Missing ACS Medicaid receipt.")
    return compare_medicaid_stage(
        frame,
        before,
        _evaluate_assigned(frame, evaluate),
        state_targets=state_targets,
        acs_receipt=receipt,
    )
