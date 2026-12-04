"""Infant support on a US national release (microcosm#1888).

The youngest population target a US national release calibrates to is the
PEP 0-4 band, so calibration can move weight freely between ages 0 and 4.
On ``populace-us-2024-spm-20260909`` age 0 weighed 2.751M against PEP
V2024's 3,615,598 (0.76), carried by 1,689 person records with a Kish
effective sample size of 232; a newborn-credit poverty analysis on that file
rested on an effective 35 poor-infant records. The 2026-11-27 national build
(``populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z``) carried 3.176M
(0.88) on 7,540 records with an effective sample size of 1,476.

This module measures that on the export frame, at the final household
weights mapped to persons:

- the age-0 person records, those with a positive weight and those with a
  weight of at least 1;
- the weighted age-0 persons and, when the compiled target surface carries
  the national PEP age-0 population target, its value and the ratio;
- the Kish effective sample size (ESS) of the age-0 persons, the same ESS at
  the starting (pre-calibration) weights and the ratio of the two, and the
  number of records holding half the age-0 weight.

:func:`us_infant_support_signal_gate` grades the ESS against
:data:`_MIN_AGE_0_EFFECTIVE_SAMPLE_SIZE` and, only when the target is on the
surface, the count against it within :data:`_AGE_0_TARGET_RELATIVE_TOLERANCE`.
Without the target the count is recorded, not graded. The national release
runs the gate on its export frame in the terminal batch, records it in the
build record and writes it to both manifests as ``infant_support_signal``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.calibrate.registry import TargetSpec
from microcosm.calibrate.solve import effective_sample_size
from microcosm.frame import Frame

__all__ = [
    "US_AGE_0_POPULATION_TARGET_NAME_PATTERN",
    "US_INFANT_SUPPORT_GATE_NAME",
    "us_age_0_population_target",
    "us_infant_support_measurement",
    "us_infant_support_signal_gate",
    "us_infant_support_summary",
]

#: The result name the gate mints.
US_INFANT_SUPPORT_GATE_NAME = "infant_support_signal"

#: The name the Chronicle feed gives the national PEP age-0 target
#: (``census_pep.cy2024.national_resident_population_age.age_0.population``,
#: PEP V2024 ``nc-est2024-agesex-res.csv``, AGE=0). A compiled target also
#: counts when its metadata says it is the national resident population at
#: ages [0, 1), whatever its name.
US_AGE_0_POPULATION_TARGET_NAME_PATTERN = re.compile(
    r"census_pep\.cy\d{4}\.national_resident_population_age\.age_0\.population"
)

#: Infants are persons aged at least 0 and under 1, the bounds the compiled
#: PEP age-0 target carries.
_AGE_0_BOUNDS = (0.0, 1.0)

# Pass rule (microcosm#1888). Both thresholds are here so they move together;
# the us_national_infant_support entry in us/gates.json declares the same
# values and the gate battery pins them to these constants.
#: Kish ESS of the age-0 persons at final weights. The default release
#: populace-us-2024-spm-20260909 had 232 and fails; the 2026-11-27 national
#: build (3b3de63) had 1,476 and passes.
_MIN_AGE_0_EFFECTIVE_SAMPLE_SIZE = 1_000.0
#: Weighted age-0 persons against the national PEP age-0 target, graded only
#: when the compiled target surface carries that target: within +/-2%, the
#: acceptance check microcosm#1888 asks for.
_AGE_0_TARGET_RELATIVE_TOLERANCE = 0.02

_TARGET_FAMILY = "census_population"
_TARGET_ROLE = "population_age"


def _bound(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _is_age_0_population_target(spec: TargetSpec) -> bool:
    """Whether ``spec`` is the national resident population at ages [0, 1)."""

    if US_AGE_0_POPULATION_TARGET_NAME_PATTERN.fullmatch(str(spec.name)):
        return True
    metadata = spec.metadata or {}
    return (
        spec.family == _TARGET_FAMILY
        and metadata.get("target_role") == _TARGET_ROLE
        and metadata.get("geography_scope") == "national"
        and _bound(metadata.get("age_lower_bound")) == _AGE_0_BOUNDS[0]
        and _bound(metadata.get("age_upper_bound")) == _AGE_0_BOUNDS[1]
    )


def us_age_0_population_target(
    target_specs: Iterable[TargetSpec] | Any | None,
) -> TargetSpec | None:
    """The national PEP age-0 population target on a target surface, if any.

    Args:
        target_specs: The compiled targets: a sequence of
            :class:`~microcosm.calibrate.registry.TargetSpec`, or a registry
            whose ``specs`` holds them. ``None`` is a surface without targets.

    Returns:
        The one target that is the national resident population at ages
        [0, 1), or ``None`` when the surface carries none.

    Raises:
        ValueError: If the surface carries more than one such target.
    """

    specs = getattr(target_specs, "specs", target_specs)
    matches = [spec for spec in (specs or ()) if _is_age_0_population_target(spec)]
    if len(matches) > 1:
        names = sorted(str(spec.name) for spec in matches)
        raise ValueError(
            f"the target surface carries {len(matches)} national age-0 "
            f"population targets ({names}); expected at most one."
        )
    return matches[0] if matches else None


def _records_holding_half(weights: np.ndarray) -> int:
    """The fewest records whose weights sum to at least half the total."""

    total = float(weights.sum())
    if total <= 0.0:
        return 0
    cumulative = np.cumsum(np.sort(weights)[::-1])
    return int(np.searchsorted(cumulative, total / 2.0, side="left")) + 1


def _infant_mask(age: np.ndarray) -> np.ndarray:
    low, high = _AGE_0_BOUNDS
    return (age >= low) & (age < high)


def _checked_age(age: object, label: str) -> np.ndarray:
    values = np.asarray(age, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"{label} ages must be one-dimensional.")
    missing = int((~np.isfinite(values)).sum())
    if missing:
        raise ValueError(f"{label} carries {missing} person row(s) without an age.")
    return values


def us_infant_support_measurement(
    age: object,
    weights: object,
    *,
    starting_age: object | None = None,
    starting_weights: object | None = None,
    age_0_target: TargetSpec | None = None,
) -> dict[str, object]:
    """The infant-support measurement on person-aligned arrays.

    Args:
        age: Each person's age.
        weights: Each person's final weight (its household's weight).
        starting_age: Each person's age on the starting frame, when known.
        starting_weights: Each starting-frame person's weight before
            calibration; with ``starting_age``, the starting ESS.
        age_0_target: The national PEP age-0 target, when the surface
            carries one (:func:`us_age_0_population_target`).

    Returns:
        JSON-ready details: counts, weighted persons, the target comparison
        (or its absence), ESS figures and the pass rule's thresholds.

    Raises:
        ValueError: On misaligned arrays, missing ages, or negative or
            non-finite weights.
    """

    ages = _checked_age(age, "the export frame")
    person_weights = np.asarray(weights, dtype=np.float64)
    if person_weights.shape != ages.shape:
        raise ValueError(
            f"{person_weights.shape} weights do not align with {ages.shape} ages."
        )
    infant = _infant_mask(ages)
    infant_weights = person_weights[infant]
    ess = effective_sample_size(infant_weights)
    weighted = float(infant_weights.sum())

    starting: dict[str, object]
    if starting_age is None or starting_weights is None:
        starting = {
            "starting_weights": "absent",
            "starting_age_0_effective_sample_size": None,
            "age_0_effective_sample_size_ratio": None,
        }
    else:
        start_ages = _checked_age(starting_age, "the starting frame")
        start_weights = np.asarray(starting_weights, dtype=np.float64)
        if start_weights.shape != start_ages.shape:
            raise ValueError(
                f"{start_weights.shape} starting weights do not align with "
                f"{start_ages.shape} starting ages."
            )
        starting_ess = effective_sample_size(start_weights[_infant_mask(start_ages)])
        starting = {
            "starting_weights": "present",
            "starting_age_0_effective_sample_size": starting_ess,
            "age_0_effective_sample_size_ratio": (
                ess / starting_ess if starting_ess > 0.0 else None
            ),
        }

    target: dict[str, object]
    if age_0_target is None:
        target = {
            "status": "absent",
            "relative_tolerance": _AGE_0_TARGET_RELATIVE_TOLERANCE,
        }
    else:
        value = float(age_0_target.value)
        ratio = weighted / value if value > 0.0 else None
        target = {
            "status": "present",
            "name": str(age_0_target.name),
            "value": value,
            "ratio": ratio,
            "relative_error": None if ratio is None else ratio - 1.0,
            "relative_tolerance": _AGE_0_TARGET_RELATIVE_TOLERANCE,
        }

    return {
        "age_bounds": list(_AGE_0_BOUNDS),
        "age_0_records": int(infant.sum()),
        "age_0_records_positive_weight": int((infant_weights > 0.0).sum()),
        "age_0_records_weight_at_least_one": int((infant_weights >= 1.0).sum()),
        "weighted_age_0_persons": weighted,
        "age_0_target": target,
        "age_0_effective_sample_size": ess,
        "min_age_0_effective_sample_size": _MIN_AGE_0_EFFECTIVE_SAMPLE_SIZE,
        "age_0_records_holding_half_weight": _records_holding_half(infant_weights),
        **starting,
    }


def _person_ages_and_household_weights(frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    """Each person's age and household weight, the issue's measurement."""

    person = frame.table("person")
    if "age" not in person.columns:
        raise KeyError("age")
    schema = frame.schema
    household = frame.table("household")
    household_weights = pd.Series(
        np.asarray(frame.resolve_weights("household").values, dtype=np.float64),
        index=household[schema.id_column("household")].to_numpy(),
    )
    membership = person[schema.membership_column("household")].to_numpy()
    weights = household_weights.reindex(membership).to_numpy(dtype=np.float64)
    unmatched = int(np.isnan(weights).sum())
    if unmatched:
        raise ValueError(f"{unmatched} person row(s) belong to no weighted household.")
    return person["age"].to_numpy(dtype=np.float64, na_value=np.nan), weights


def us_infant_support_summary(
    frame: Frame,
    *,
    target_registry: Iterable[TargetSpec] | Any | None = None,
    starting_frame: Frame | None = None,
) -> dict[str, object]:
    """The infant-support measurement of ``frame`` at its household weights.

    Args:
        frame: The export frame, carrying the final household weights.
        target_registry: The calibrated target surface (a registry or its
            specs); the age-0 count is graded only when it carries the
            national PEP age-0 target.
        starting_frame: The frame before calibration, whose household
            weights give the starting ESS; ``None`` records it as absent.
    """

    ages, weights = _person_ages_and_household_weights(frame)
    starting_age = starting_weights = None
    if starting_frame is not None:
        starting_age, starting_weights = _person_ages_and_household_weights(
            starting_frame
        )
    return us_infant_support_measurement(
        ages,
        weights,
        starting_age=starting_age,
        starting_weights=starting_weights,
        age_0_target=us_age_0_population_target(target_registry),
    )


def _failures(summary: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    ess = float(summary["age_0_effective_sample_size"])
    floor = float(summary["min_age_0_effective_sample_size"])
    if not ess >= floor:
        failures.append(
            f"age-0 Kish effective sample size {ess:,.1f} is below {floor:,.0f} "
            f"({summary['age_0_records']:,} age-0 records, "
            f"{summary['age_0_records_weight_at_least_one']:,} with weight >= 1; "
            f"{summary['age_0_records_holding_half_weight']:,} hold half the "
            "age-0 weight)."
        )
    target = summary["age_0_target"]
    if target["status"] == "present":
        ratio = target["ratio"]
        tolerance = float(target["relative_tolerance"])
        if ratio is None or not math.isfinite(ratio):
            failures.append(
                f"the age-0 population target {target['name']} has value "
                f"{target['value']!r}; its ratio is undefined."
            )
        elif abs(ratio - 1.0) > tolerance:
            failures.append(
                f"weighted age-0 persons {summary['weighted_age_0_persons']:,.0f} "
                f"are {ratio:.4f} of the PEP age-0 target "
                f"{target['value']:,.0f} ({target['name']}), outside "
                f"+/-{tolerance:.0%}."
            )
    return failures


def us_infant_support_signal_gate(
    frame: Frame,
    *,
    target_registry: Iterable[TargetSpec] | Any | None = None,
    starting_frame: Frame | None = None,
) -> GateResult:
    """Require enough age-0 records, and the PEP age-0 count when targeted.

    Fails when the age-0 persons' Kish ESS at final weights is below
    :data:`_MIN_AGE_0_EFFECTIVE_SAMPLE_SIZE`, and, only when the target
    surface carries the national PEP age-0 target, when the weighted age-0
    persons are more than :data:`_AGE_0_TARGET_RELATIVE_TOLERANCE` from it
    (microcosm#1888). A frame without ages, with unweighted persons or with
    an invalid weight fails with the reason.
    """

    try:
        summary = us_infant_support_summary(
            frame, target_registry=target_registry, starting_frame=starting_frame
        )
    except KeyError as missing:
        return GateResult(
            name=US_INFANT_SUPPORT_GATE_NAME,
            passed=False,
            failures=(f"person column missing: {missing.args[0]}.",),
            details={"missing": [str(missing.args[0])]},
        )
    except ValueError as exc:
        return GateResult(
            name=US_INFANT_SUPPORT_GATE_NAME,
            passed=False,
            failures=(str(exc),),
            details={"structural_error": str(exc)},
        )
    failures = _failures(summary)
    return GateResult(
        name=US_INFANT_SUPPORT_GATE_NAME,
        passed=not failures,
        failures=tuple(failures),
        details=summary,
    )
