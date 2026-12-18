"""Baseline SSI medical qualification for children below the age-15 survey cutoff.

Limit the financial screen to finding the threshold. The resulting disability
attribute applies to all children, including those first eligible under reform.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass
from fractions import Fraction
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
    _mass,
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
    """Requested probe capacity and prior, and the realized first crossing."""

    rate: float
    cutoff: float
    cutoff_source_id: str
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

    def diagnostics(self) -> dict[str, float]:
        """Keep the source identifier local to the qualification decision."""

        result = asdict(self)
        del result["cutoff_source_id"]
        return result


def _contract_fraction(value: float) -> Fraction:
    """Read a contract decimal independently of the caller's arithmetic context."""

    return Fraction(repr(float(value)))


def solve_child_ssi_cutoff(
    *,
    age: np.ndarray,
    source_id: np.ndarray,
    severity: np.ndarray,
    financial_eligible: np.ndarray,
    weights: np.ndarray,
    reporter: np.ndarray,
    target: float,
    rate: float,
) -> ChildSSISolution:
    """Solve on aligned arrays with a seeded fractional tie-break in severity.

    At ages 15–17 the probe already reflects existing medical criteria.
    Rank by decreasing severity, then increasing source ID for exact ties.
    Copies of a source child enter together, so the overshoot is less than
    the boundary source person's combined financially eligible weight.
    """

    age = np.asarray(age, dtype=float)
    source_id = np.asarray(source_id)
    severity = np.asarray(severity, dtype=float)
    weights = np.asarray(weights, dtype=float)
    financial_eligible = np.asarray(financial_eligible)
    reporter = np.asarray(reporter)
    if age.ndim != 1 or any(
        column.shape != age.shape
        for column in (source_id, severity, weights, financial_eligible, reporter)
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
    floor = _mass(weights[eligible & reporter])
    teens = _mass(weights[eligible & ~reporter & (age >= 15)])
    pool = eligible & ~reporter & (age < 15) & (weights > 0)
    scores: dict[str, float] = {}
    masses: defaultdict[str, Fraction] = defaultdict(Fraction)
    for i in np.flatnonzero(age < 15):
        key = source_id[i]
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Child SSI requires nonblank string source IDs.")
        if scores.setdefault(key, severity[i]) != severity[i]:
            raise ValueError("Child SSI copies disagree on source severity.")
        if pool[i]:
            masses[key] += Fraction(float(weights[i]))

    # Requested capacity is the exact quotient of the contract's decimals.
    # Keep it exact through feasibility, the first crossing and the prior.
    available = sum(masses.values(), Fraction())
    exact_target = _contract_fraction(target)
    capacity = exact_target / _contract_fraction(rate)
    required = capacity - floor - teens
    if floor > exact_target:
        raise ValueError(
            f"Child SSI reporter floor {float(floor)} exceeds target {target}."
        )
    if required <= 0 or required > available:
        raise ValueError(
            f"Child SSI at rate {rate} requires {float(required)} eligible 0–14 "
            f"nonreporters, outside (0, {float(available)}] after reporter floor "
            f"{float(floor)} and 15–17 nonreporter capacity {float(teens)}."
        )

    selected = Fraction()
    without_difficulties = Fraction()
    for boundary in sorted(masses, key=lambda key: (-scores[key], key)):
        selected += masses[boundary]
        if scores[boundary] < 1:
            without_difficulties += masses[boundary]
        if selected >= required:
            break
    return ChildSSISolution(
        rate=rate,
        cutoff=float(scores[boundary]),
        cutoff_source_id=boundary,
        capacity=float(capacity),
        reporter_floor=float(floor),
        teen_nonreporters=float(teens),
        required_child_nonreporters=float(required),
        available_child_nonreporters=float(available),
        eligible_child_nonreporters=float(selected),
        eligible_child_nonreporters_without_difficulties=float(without_difficulties),
        eligible_under_18=float(floor + teens + selected),
        boundary_weight=float(masses[boundary]),
        nonreporter_prior=_band_prior(exact_target, capacity, floor),
    )


def _capacity_check(
    age: np.ndarray, weights: np.ndarray, uncapped_ssi: np.ndarray, target: float
) -> dict[str, object]:
    """Use the corresponding December pass for each independent check."""

    amounts = np.asarray(uncapped_ssi, dtype=float)
    if amounts.shape != age.shape or not np.isfinite(amounts).all():
        raise ValueError("Child SSI requires aligned finite December amounts.")
    capacity = float(_mass(weights[(age < 18) & (amounts > 0)]))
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
    return _capacity_check(age, weights, uncapped_ssi, target)


def with_us_child_disability(
    frame: Frame,
    *,
    seed: int,
    sipp_donor: pd.DataFrame,
    probe_uncapped_ssi: np.ndarray,
    fixed_uncapped_ssi: Callable[[np.ndarray], np.ndarray],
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

    The builder reruns December SSI for the fixed two-difficulty check.
    Changing which siblings qualify can change parental deeming, even for
    children who qualify under both sets of medical criteria.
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
    source_id = ids.to_numpy()
    reporter = ids.isin(reporter_source_ids).to_numpy(dtype=bool)
    severity = child_ssi_medical_severity_scores(frame, sipp_donor, seed=seed)

    def solve(rate: float) -> ChildSSISolution:
        return solve_child_ssi_cutoff(
            age=age,
            source_id=source_id,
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
    fixed = person[_CRITERIA].to_numpy(dtype=bool, copy=True)
    fixed[child] = (reporter | (severity >= _FIXED_DIFFICULTIES))[child]
    fixed_amounts = fixed_uncapped_ssi(fixed)
    diagnostics = {
        "target": target,
        "research_rate_exception": dict(exception),
        "age_zero_assumption": "Transport the age-1 SIPP distribution by sex to age 0.",
        "seed": seed,
        "weight_basis": US_SSI_TAKE_UP_PRIOR_BASIS_CURRENT_FRAME,
        "replaced_under_18_basis": (
            None if prior_basis is None else asdict(prior_basis.band("under_18"))
        ),
        "reference": reference.diagnostics(),
        "sensitivity": sensitivity.diagnostics(),
        "fixed_cutoff": {
            "minimum_difficulties": _FIXED_DIFFICULTIES,
            **_capacity_check(age, weights, fixed_amounts, target),
        },
    }
    criteria = person[_CRITERIA].copy()
    qualified = severity > reference.cutoff
    tied = child & (severity == reference.cutoff)
    qualified[tied] = source_id[tied] <= reference.cutoff_source_id
    criteria.loc[child] = (reporter | qualified)[child]
    return frame.with_columns("person", **{_CRITERIA: criteria}), diagnostics
