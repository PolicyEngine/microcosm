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

:func:`us_infant_support_signal_gate` grades only the count: when the
target is on the surface, the weighted age-0 persons must be within the
relative tolerance its ``us/checks.json`` entry declares
(``age_0_target_relative_tolerance``) of it. Without the target the count
is recorded, not graded. The ESS figures are recorded as information and do
not fail the gate: the weighted count is what #1888 is about, and its
acceptance check (ask 3) is national age 0 within 2% of PEP, with the age-0
ESS printed beside the count. The national release runs the gate on its
export frame in the terminal batch, records it in the build record and writes
it to both manifests as ``infant_support_signal``.
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Iterable, Mapping
from fractions import Fraction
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
    r"census_pep\.cy(?P<year>\d{4})\.national_resident_population_age\.age_0\.population"
)

#: Infants are persons aged at least 0 and under 1, the bounds the compiled
#: PEP age-0 target carries.
_AGE_0_BOUNDS = (0.0, 1.0)

_TARGET_FAMILY = "census_population"
_TARGET_ROLE = "population_age"


def _bound(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _is_age_0_population_target(spec: TargetSpec, *, period: int | str | None) -> bool:
    """Whether ``spec`` is the national resident population at ages [0, 1)."""

    named = US_AGE_0_POPULATION_TARGET_NAME_PATTERN.fullmatch(str(spec.name))
    if not named and spec.family != _TARGET_FAMILY:
        return False

    metadata = spec.metadata or {}
    checks = {
        "target_role": metadata.get("target_role") == _TARGET_ROLE,
        "geography_scope": metadata.get("geography_scope") == "national",
        "age_lower_bound": _bound(metadata.get("age_lower_bound")) == _AGE_0_BOUNDS[0],
        "age_upper_bound": _bound(metadata.get("age_upper_bound")) == _AGE_0_BOUNDS[1],
    }
    year = str(spec.period) if spec.period not in (0, "", None) else None
    if named:
        # The name supplies missing fields, but cannot override explicit ones.
        conflicts = [key for key, ok in checks.items() if key in metadata and not ok]
        if spec.family not in (_TARGET_FAMILY, "unspecified"):
            conflicts.append("family")
        if year is not None and year != named["year"]:
            conflicts.append("period")
        if conflicts:
            raise ValueError(
                f"Target {spec.name!r} contradicts its name in {', '.join(conflicts)}."
            )
        year = named["year"]
    elif not all(checks.values()):
        return False
    return period is None or year == str(period)


def us_age_0_population_target(
    target_specs: Iterable[TargetSpec] | Any | None,
    *,
    period: int | str | None = None,
) -> TargetSpec | None:
    """The national PEP age-0 population target on a target surface, if any.

    Args:
        target_specs: The compiled targets: a sequence of
            :class:`~microcosm.calibrate.registry.TargetSpec`, or a registry
            whose ``specs`` holds them. ``None`` is a surface without targets.
        period: Require this year in the target's name or, for a metadata
            match, in its period. By default all years are considered.

    Returns:
        The one target that is the national resident population at ages
        [0, 1), or ``None`` when the surface carries none.

    Raises:
        ValueError: If a target's metadata contradicts its name or more than
            one target matches.
    """

    specs = getattr(target_specs, "specs", target_specs)
    matches = [
        spec
        for spec in (specs or ())
        if _is_age_0_population_target(spec, period=period)
    ]
    if len(matches) > 1:
        names = sorted(str(spec.name) for spec in matches)
        raise ValueError(
            f"the target surface carries {len(matches)} national age-0 "
            f"population targets ({names}); expected at most one."
        )
    return matches[0] if matches else None


def _dyadic(weights: np.ndarray) -> tuple[list[int], int]:
    """Each weight times one common power of two, as exact integers.

    Every finite float is an integer over a power of two, so scaling all of
    them by the largest such denominator makes every sum and comparison exact,
    whatever the row order and however far the weights span float range.
    """

    ratios = [float(w).as_integer_ratio() for w in weights]
    scale = max((denominator for _, denominator in ratios), default=1)
    return [
        numerator * (scale // denominator) for numerator, denominator in ratios
    ], scale


def _records_holding_half(weights: np.ndarray) -> int:
    """The fewest records whose weights sum to at least half the total, exactly."""

    numerators, _ = _dyadic(weights)
    total = sum(numerators)
    if total == 0:
        return 0
    held = 0
    for count, numerator in enumerate(sorted(numerators, reverse=True), start=1):
        held += numerator
        if 2 * held >= total:
            return count
    raise AssertionError("the whole total holds half of itself")


def _effective_sample_size(weights: np.ndarray) -> float:
    """Kish ESS of the weights divided by the largest one.

    The ESS does not depend on the weights' scale. Dividing by the largest
    weight first keeps every square within float range: the largest is 1, and
    a square that underflows belongs to a weight below 1e-154 of the largest,
    whose share of either sum is below float precision.
    """

    peak = float(weights.max()) if weights.size else 0.0
    return effective_sample_size(weights / peak) if peak > 0.0 else 0.0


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


def _checked_weights(weights: object, label: str) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64)
    invalid = int(np.count_nonzero(~np.isfinite(values) | (values < 0.0)))
    if invalid:
        raise ValueError(
            f"{label} carries {invalid} person row(s) without finite, non-negative weights."
        )
    return values


def us_infant_support_measurement(
    age: object,
    weights: object,
    *,
    starting_age: object | None = None,
    starting_weights: object | None = None,
    age_0_target: TargetSpec | None = None,
    age_0_target_relative_tolerance: float,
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
        age_0_target_relative_tolerance: How far, relative to the target,
            the weighted age-0 persons may be from it.

    Returns:
        JSON-ready details: counts, weighted persons, the target comparison
        (or its absence) with the count's tolerance, and the ESS figures.

    Raises:
        ValueError: On misaligned arrays, missing ages, negative or
            non-finite weights, or age-0 weights that sum past float range.
    """

    ages = _checked_age(age, "the export frame")
    person_weights = _checked_weights(weights, "the export frame")
    if person_weights.shape != ages.shape:
        raise ValueError(
            f"{person_weights.shape} weights do not align with {ages.shape} ages."
        )
    start_weights = (
        _checked_weights(starting_weights, "the starting frame")
        if starting_weights is not None
        else None
    )
    infant = _infant_mask(ages)
    infant_weights = person_weights[infant]
    ess = _effective_sample_size(infant_weights)
    # The exact sum grades the count: a rounded sum or ratio could move a
    # count that sits on a tolerance endpoint across it. The float reported
    # beside it is that exact sum, correctly rounded.
    numerators, scale = _dyadic(infant_weights)
    exact = Fraction(sum(numerators), scale)
    if exact > sys.float_info.max:
        raise ValueError("the export frame's age-0 weights sum past float range.")
    weighted = float(exact)

    starting: dict[str, object]
    if starting_age is None or start_weights is None:
        starting = {
            "starting_weights": "absent",
            "starting_age_0_effective_sample_size": None,
            "age_0_effective_sample_size_ratio": None,
        }
    else:
        start_ages = _checked_age(starting_age, "the starting frame")
        if start_weights.shape != start_ages.shape:
            raise ValueError(
                f"{start_weights.shape} starting weights do not align with "
                f"{start_ages.shape} starting ages."
            )
        starting_ess = _effective_sample_size(start_weights[_infant_mask(start_ages)])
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
            "relative_tolerance": age_0_target_relative_tolerance,
        }
    else:
        # TargetSpec guarantees a finite value.
        value = float(age_0_target.value)
        ratio = weighted / value if value > 0.0 else None
        if ratio is not None and not math.isfinite(ratio):
            ratio = None
        # The pass rule, in exact rationals: (1 - t) T <= S <= (1 + t) T.
        tolerance = Fraction(str(age_0_target_relative_tolerance))
        exact_value = Fraction(value)
        target = {
            "status": "present",
            "name": str(age_0_target.name),
            "value": value,
            "ratio": ratio,
            "relative_error": None if ratio is None else ratio - 1.0,
            "relative_tolerance": age_0_target_relative_tolerance,
            "within_tolerance": value > 0.0
            and (1 - tolerance) * exact_value <= exact <= (1 + tolerance) * exact_value,
        }

    return {
        "age_bounds": list(_AGE_0_BOUNDS),
        "age_0_records": int(infant.sum()),
        "age_0_records_positive_weight": int((infant_weights > 0.0).sum()),
        "age_0_records_weight_at_least_one": int((infant_weights >= 1.0).sum()),
        "weighted_age_0_persons": weighted,
        "age_0_target": target,
        "age_0_effective_sample_size": ess,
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
    period: int | str | None = None,
    age_0_target_relative_tolerance: float,
) -> dict[str, object]:
    """The infant-support measurement of ``frame`` at its household weights.

    Args:
        frame: The export frame, carrying the final household weights.
        target_registry: The calibrated target surface (a registry or its
            specs); the age-0 count is graded only when it carries the
            national PEP age-0 target.
        starting_frame: The frame before calibration, whose household
            weights give the starting ESS; ``None`` records it as absent.
        period: Only grade a target for this year, if supplied.
        age_0_target_relative_tolerance: How far, relative to the target,
            the weighted age-0 persons may be from it.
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
        age_0_target=us_age_0_population_target(target_registry, period=period),
        age_0_target_relative_tolerance=age_0_target_relative_tolerance,
    )


def _failures(summary: Mapping[str, Any]) -> list[str]:
    # Only the count is graded; the ESS figures in the summary are recorded.
    failures: list[str] = []
    target = summary["age_0_target"]
    if target["status"] == "present":
        ratio = target["ratio"]
        tolerance = float(target["relative_tolerance"])
        if ratio is None or not math.isfinite(ratio):
            failures.append(
                f"the age-0 population target {target['name']} has value "
                f"{target['value']!r}; its ratio is undefined."
            )
        elif not target["within_tolerance"]:
            # The verdict is exact; the figures shown are rounded, so name the
            # bound the exact count crossed (a count past 1.02 can print 1.0200).
            weighted = summary["weighted_age_0_persons"]
            value = target["value"]
            if weighted > value:
                side = (
                    f"; the exact count is above {1.0 + tolerance:g} times the target"
                )
            elif weighted < value:
                side = (
                    f"; the exact count is below {1.0 - tolerance:g} times the target"
                )
            else:
                side = ""
            failures.append(
                f"weighted age-0 persons {weighted:,.0f} "
                f"are {ratio:.4f} of the PEP age-0 target "
                f"{value:,.0f} ({target['name']}), outside "
                f"+/-{tolerance:.0%}{side} (figures shown are rounded)."
            )
    return failures


# The gate takes ``age_0_target_relative_tolerance`` from its entry in
# us/checks.json (us_national_infant_support). Pass rule (microcosm#1888): the
# gate grades one thing, the weighted age-0 count against the national PEP
# age-0 target, within that relative tolerance, the acceptance check
# microcosm#1888 asks for (ask 3). The age-0 Kish ESS is recorded beside the
# count, not graded (the default release populace-us-2024-spm-20260909 had
# 232, the 2026-11-27 national build 3b3de63 had 1,476).
def us_infant_support_signal_gate(
    frame: Frame,
    *,
    target_registry: Iterable[TargetSpec] | Any | None = None,
    starting_frame: Frame | None = None,
    period: int | str | None = None,
    age_0_target_relative_tolerance: float,
) -> GateResult:
    """Require the PEP age-0 count, when the target surface carries it.

    Fails, only when the target surface carries the national PEP age-0
    target, when the weighted age-0 persons are more than
    ``age_0_target_relative_tolerance`` from it (microcosm#1888). The
    age-0 Kish ESS at final and starting weights, their ratio and the records
    holding half the age-0 weight are recorded in the details and do not fail
    it. A frame without ages, with unweighted persons or with an invalid
    weight, or a surface with contradictory or ambiguous targets, fails
    with the reason. When supplied, ``period`` selects the release year's target.
    """

    try:
        summary = us_infant_support_summary(
            frame,
            target_registry=target_registry,
            starting_frame=starting_frame,
            period=period,
            age_0_target_relative_tolerance=age_0_target_relative_tolerance,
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
