"""Baseline SSI medical qualification for children below the age-15 survey cutoff.

Limit the financial screen to finding the threshold. The resulting disability
attribute applies to all children, including those first eligible under reform.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import asdict, dataclass
from importlib.resources import files
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec, load_source_manifest
from microcosm.build.us_runtime.child_disability_donor import (
    SIPP_CHILD_DISABILITY_READ_PARAMETERS,
    child_ssi_medical_severity_scores,
)
from microcosm.build.us_runtime.ssi_disability_criteria import (
    SIPP_2023_SSI_DISABILITY_DONOR_SHA256,
    SIPP_2023_SSI_DISABILITY_DONOR_SIZE_BYTES,
)
from microcosm.build.us_runtime.ssi_take_up import (
    US_SSI_TAKE_UP_PRIOR_BASIS_CURRENT_FRAME,
    SSITakeUpPriorBasis,
    _band_prior,
    _decoded_strings,
)
from microcosm.build.us_runtime.take_up_contract import load_take_up_contract
from microcosm.frame import Frame
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "US_CHILD_DISABILITY_OUTPUT_COLUMNS",
    "US_CHILD_DISABILITY_STAGE_NAME",
    "ChildSSISolution",
    "solve_child_ssi_cutoff",
    "us_child_disability_stage_spec",
    "us_child_ssi_delivery",
    "with_us_child_disability",
]

US_CHILD_DISABILITY_STAGE_NAME = "child_disability"
US_CHILD_DISABILITY_OUTPUT_COLUMNS = ("meets_ssi_disability_criteria",)
_CRITERIA = US_CHILD_DISABILITY_OUTPUT_COLUMNS[0]
_FIXED_DIFFICULTIES = 2


def us_child_disability_stage_spec() -> SourceStageSpec:
    """Check the shared December read and the narrow rewrite of the adult stage."""

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    spec = manifest.stage_map().get(US_CHILD_DISABILITY_STAGE_NAME)
    if (
        spec is None
        or spec.grain != "person"
        or spec.outputs != US_CHILD_DISABILITY_OUTPUT_COLUMNS
        or spec.rewrites != spec.outputs
        or [(op.kind, dict(op.parameters)) for op in spec.operations]
        != [
            ("read_table", SIPP_CHILD_DISABILITY_READ_PARAMETERS),
            ("derive_child_disability", {}),
        ]
    ):
        raise ValueError("US child disability source-stage contract drifted.")
    if not any(
        artifact.get("sha256") == SIPP_2023_SSI_DISABILITY_DONOR_SHA256
        and artifact.get("size_bytes") == SIPP_2023_SSI_DISABILITY_DONOR_SIZE_BYTES
        for artifact in spec.artifacts
    ):
        raise ValueError("US child disability requires the pinned full SIPP donor.")
    return spec


@dataclass(frozen=True)
class ChildSSISolution:
    """Exact required masses and the realized weighted counts at the boundary."""

    rate: float
    cutoff: float
    capacity: float
    reporter_floor: float
    teen_nonreporters: float
    required_child_nonreporters: float
    available_child_nonreporters: float
    eligible_child_nonreporters: float
    eligible_child_nonreporters_without_difficulties: float
    eligible_under_18: float
    boundary_weight: float
    nonreporter_prior: float


def solve_child_ssi_cutoff(
    *,
    age: np.ndarray,
    severity: np.ndarray,
    financial_eligible: np.ndarray,
    weights: np.ndarray,
    reporter: np.ndarray,
    target: float,
    rate: float,
) -> ChildSSISolution:
    """Solve on aligned arrays with a seeded fractional tie-break in severity.

    At ages 15–17 the probe already reflects existing medical criteria.
    Repeated copies of a source child share a score and enter together. The
    first crossing of the required mass thus overshoots by at most the
    boundary source person's combined financially eligible weight.
    """

    age = np.asarray(age, dtype=float)
    severity = np.asarray(severity, dtype=float)
    weights = np.asarray(weights, dtype=float)
    financial_eligible = np.asarray(financial_eligible)
    reporter = np.asarray(reporter)
    if age.ndim != 1 or any(
        column.shape != age.shape
        for column in (severity, weights, financial_eligible, reporter)
    ):
        raise ValueError("Child SSI requires aligned one-dimensional arrays.")
    if financial_eligible.dtype != bool or reporter.dtype != bool:
        raise ValueError("Child SSI eligibility and reporter masks must be boolean.")
    if not (np.isfinite(age) & (age >= 0) & (age == np.floor(age))).all():
        raise ValueError("Child SSI ages must be finite nonnegative integers.")
    if not (np.isfinite(weights) & (weights >= 0)).all():
        raise ValueError("Child SSI weights must be finite and nonnegative.")
    if not np.isfinite(severity[age < 15]).all():
        raise ValueError("Child SSI severity must be finite.")
    if not np.isfinite(target) or target <= 0 or not 0 < rate < 1:
        raise ValueError("Child SSI needs a positive finite target and rate in (0, 1).")

    eligible = (age < 18) & financial_eligible
    floor = float(weights[eligible & reporter].sum())
    teens = float(weights[eligible & ~reporter & (age >= 15)].sum())
    pool = eligible & ~reporter & (age < 15) & (weights > 0)
    available = float(weights[pool].sum())
    capacity = float(target / rate)
    required = capacity - floor - teens
    if floor > target:
        raise ValueError(f"Child SSI reporter floor {floor} exceeds target {target}.")
    if required <= 0 or required > available:
        raise ValueError(
            f"Child SSI at rate {rate} requires {required} eligible 0–14 "
            f"nonreporters, outside (0, {available}] after reporter floor "
            f"{floor} and 15–17 nonreporter capacity {teens}."
        )

    # Exclude the last cumulative sum from the search. The final record
    # covers exact pool exhaustion even if the two summation orders differ.
    order = np.argsort(-severity[pool], kind="stable")
    cumulative = np.cumsum(weights[pool][order])
    index = np.searchsorted(cumulative[:-1], required)
    cutoff = float(severity[pool][order[index]])
    qualified = pool & (severity >= cutoff)
    selected = float(weights[qualified].sum())
    return ChildSSISolution(
        rate=rate,
        cutoff=cutoff,
        capacity=capacity,
        reporter_floor=floor,
        teen_nonreporters=teens,
        required_child_nonreporters=required,
        available_child_nonreporters=available,
        eligible_child_nonreporters=selected,
        eligible_child_nonreporters_without_difficulties=float(
            weights[qualified & (severity < 1)].sum()
        ),
        eligible_under_18=floor + teens + selected,
        boundary_weight=float(weights[pool & (severity == cutoff)].sum()),
        nonreporter_prior=_band_prior(target, capacity, floor),
    )


def _capacity_check(capacity: float, target: float) -> dict[str, object]:
    """Report an investigation flag only. Zero capacity has no finite rate."""

    implied = target / capacity if capacity > 0 else None
    return {
        "capacity": capacity,
        "implied_rate": implied,
        "outside_57_77": implied is None or not 0.57 <= implied <= 0.77,
    }


def us_child_ssi_delivery(
    frame: Frame, *, uncapped_ssi: np.ndarray, target: float
) -> dict[str, object]:
    """Score frozen criteria with the release's December amounts and weights."""

    age = frame.table("person")["age"].to_numpy(dtype=float)
    weights = np.asarray(frame.resolve_weights("person").values, dtype=float)
    amounts = np.asarray(uncapped_ssi, dtype=float)
    if amounts.shape != age.shape or not np.isfinite(amounts).all():
        raise ValueError("Child SSI delivery requires aligned finite December amounts.")
    capacity = float(weights[(age < 18) & (amounts > 0)].sum())
    return _capacity_check(capacity, target)


def with_us_child_disability(
    frame: Frame,
    *,
    seed: int,
    sipp_donor: pd.DataFrame,
    probe_uncapped_ssi: np.ndarray,
    target: float,
    reporter_source_ids: Collection[str],
    prior_basis: SSITakeUpPriorBasis | None = None,
) -> tuple[Frame, dict[str, Any]]:
    """Solve both scenarios on baseline weights and persist only the reference.

    Retry artifacts have aggregate C and F only. They lack the person weights
    needed to rank eligible children or isolate teenagers, so the cutoff is
    always solved on this frame and any artifact's under-18 band is only
    recorded. The take-up draw then measures the under-18 band on its own
    December pass (``under_18_current_frame``), leaving any delivered-weight
    retry in force for adults.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("Child SSI qualification requires the US schema.")
    us_child_disability_stage_spec()
    program = load_take_up_contract().program_map()["takes_up_ssi_if_eligible"]
    exception = program.raw["calibration"]["research_rate_exception"]
    if exception["age_band"] != "under_18":
        raise ValueError("Child SSI research exception must cover only under_18.")
    person = frame.table("person")
    age = person["age"].to_numpy(dtype=float)
    weights = np.asarray(frame.resolve_weights("person").values, dtype=float)
    amounts = np.asarray(probe_uncapped_ssi, dtype=float)
    if amounts.shape != age.shape or not np.isfinite(amounts).all():
        raise ValueError("Child SSI requires aligned finite baseline probe amounts.")
    eligible = amounts > 0
    ids = _decoded_strings(person["person_source_id"])
    reporter = ids.isin(reporter_source_ids).to_numpy(dtype=bool)
    severity = child_ssi_medical_severity_scores(frame, sipp_donor, seed=seed)

    def solve(rate: float) -> ChildSSISolution:
        return solve_child_ssi_cutoff(
            age=age,
            severity=severity,
            financial_eligible=eligible,
            weights=weights,
            reporter=reporter,
            target=target,
            rate=rate,
        )

    reference = solve(exception["reference_rate"])
    sensitivity = solve(exception["sensitivity_rate"])
    child = age < 15
    fixed = (
        (age < 18) & eligible & (~child | reporter | (severity >= _FIXED_DIFFICULTIES))
    )
    diagnostics = {
        "target": target,
        "research_rate_exception": dict(exception),
        "age_zero_assumption": "Transport the age-1 SIPP distribution by sex to age 0.",
        "seed": seed,
        "weight_basis": US_SSI_TAKE_UP_PRIOR_BASIS_CURRENT_FRAME,
        "replaced_under_18_basis": (
            None if prior_basis is None else asdict(prior_basis.band("under_18"))
        ),
        "reference": asdict(reference),
        "sensitivity": asdict(sensitivity),
        "fixed_cutoff": {
            "minimum_difficulties": _FIXED_DIFFICULTIES,
            **_capacity_check(float(weights[fixed].sum()), target),
        },
    }
    criteria = person[_CRITERIA].copy()
    criteria.loc[child] = (reporter | (severity >= reference.cutoff))[child]
    return frame.with_columns("person", **{_CRITERIA: criteria}), diagnostics
