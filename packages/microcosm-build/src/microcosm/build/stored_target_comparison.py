"""Compare two builds of one release on the per-target results they stored.

Every Microcosm build stores, for each of its calibration targets, the target
value and the build's own final estimate (the US local-area and national
releases in ``calibration_diagnostics.json``). Two builds can therefore be
compared on those stored rows in seconds, with no simulation and no dataset
file. This module does that for any country: a country adapter reads its
files and gives each row its geography level, area, parent area and family,
says how the compared rows are weighed, and marks the rows its declared target
set keeps (the blocking subset). The scorecard keeps the shape of the US
national comparison's (microcosm#1890): ``schema_version``, ``run_metadata``,
``yardstick``, ``artifacts`` and a ``comparison`` block that applies no
threshold.

The rules, in order:

1. **Matching.** Rows match on target name and period. A matched row whose
   family, level or area differ between the builds, or whose target values
   differ (beyond ``value_rel_tol``/``value_abs_tol``), is left out of the
   comparison and listed with both builds' values and the reason. A row only
   one build has is listed with the reason: the other build has no rows of
   that family at that level, or has rows there but none of that name. No
   row is dropped without being listed.
2. **One yardstick.** The compared rows are weighed once, from their target
   values (equal on both sides) by the adapter's weight function, so both
   builds carry the same weights. Each build's loss is
   :func:`microcosm.calibrate.relative_error_loss` with one cap and the
   default ``max(|target|, 1)`` scale. A build's own recorded loss is not
   used: two builds may calibrate with different weights or caps.
3. **Per target.** :func:`microcosm.build.head_to_head.compare_scored_targets`
   says which build is closer on each compared row. A zero target's relative
   error is the raw delta (:func:`signed_relative_error`), so the shares
   within tolerance and the median errors leave such rows out and count them.
4. **Breakdowns.** The same measures by level, family, family and level,
   family and group (a finer grouping the adapter names), parent area and
   area, and the groups on which the candidate's loss is higher.
5. **Blocking subset.** The totals again on the compared rows the declared
   target set keeps (each row's ``blocking_clause``), and the rows of that
   set that could not be compared. Weights stay the ones of the whole
   compared surface.
6. **Candidate rules.** What each candidate promotion rule would have decided
   on the blocking subset and on the whole compared surface, with how many
   of the scope's rows in either build each verdict is judged on (the share
   within tolerance leaves out zero-target rows, as in rule 3). None is
   applied: ``decision`` is ``owner_decides``.
7. **Reports.** Held-out rows and effective sample size by area, compared
   where both builds have them on one basis, and listed as not comparable,
   with the reason, where they do not. Held-out errors keep the build's own
   ``max(|target|, 1)`` scale, and their statistics and shares leave out
   zero-target rows as in rule 3.

Training rows are in-sample for both builds. The scorecard reports rows
with zero weight separately. Each build's estimates come from its own run,
engine and target compilation. The comparison leaves out rows that appear
in only one build.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from microcosm.build.head_to_head import (
    LOWER_CANDIDATE,
    LOWER_EQUAL,
    LOWER_REFERENCE,
    ScoredTarget,
    compare_scored_targets,
)

__all__ = [
    "DEFAULT_LOSS_MARGINS",
    "LEFT_OUT_IDENTITY_DIFFERS",
    "LEFT_OUT_TARGET_VALUE_DIFFERS",
    "NO_ROW_OF_THIS_NAME",
    "NO_ROWS_AT_FAMILY_AND_LEVEL",
    "STORED_TARGET_COMPARISON_SCHEMA_VERSION",
    "WITHIN_TOLERANCE",
    "AreaEffectiveSampleSize",
    "HeldOutResults",
    "HeldOutTarget",
    "StoredBuild",
    "StoredComparisonInputs",
    "StoredTarget",
    "compare_stored_builds",
    "render_markdown",
    "signed_relative_error",
]

STORED_TARGET_COMPARISON_SCHEMA_VERSION = 2
#: The relative margins on the reference's total loss that the candidate
#: rules record: the candidate's loss at most ``(1 + margin)`` times it.
DEFAULT_LOSS_MARGINS = (0.01, 0.02, 0.05, 0.10)
#: A row is within tolerance when its absolute signed relative error is at
#: most this (the "within 10%" share every US diagnostics file reports).
WITHIN_TOLERANCE = 0.10
LEFT_OUT_TARGET_VALUE_DIFFERS = "target_value_differs"
LEFT_OUT_IDENTITY_DIFFERS = "row_identity_differs"
NO_ROWS_AT_FAMILY_AND_LEVEL = "no_rows_of_this_family_at_this_level"
NO_ROW_OF_THIS_NAME = "no_row_of_this_name"
_CANDIDATE = "candidate"
_REFERENCE = "reference"
_UNASSIGNED = "unassigned"
#: How many of the groups that add most to the candidate's loss the Markdown
#: lists; the JSON keeps them all.
_WORSE_GROUPS_SHOWN = 15


@dataclass(frozen=True)
class StoredTarget:
    """One calibration target as a build stored it.

    ``area`` is the row's place at its ``level`` (a state, district, county,
    constituency or local authority code) and ``parent_area`` the place that
    groups it for a breakdown (its state or region); either may be ``None``.
    ``blocking_clause`` names the declared clause that keeps the row in the
    blocking subset, or is ``None`` when the declared target set does not
    keep it. ``group`` is a finer grouping within the family that the adapter
    names (the US names the Ledger measure), for a breakdown only.
    """

    name: str
    period: Hashable | None
    family: str | None
    level: str
    area: str | None
    parent_area: str | None
    target: float
    estimate: float
    basis: str | None = None
    blocking_clause: str | None = None
    group: str | None = None

    @property
    def key(self) -> tuple[str, Hashable | None]:
        return (self.name, self.period)


@dataclass(frozen=True)
class HeldOutTarget:
    """One target a build held out of its solve, scored after it."""

    name: str
    level: str
    area: str | None
    parent_area: str | None
    family: str | None
    target: float
    calibrated: float
    baseline: float | None = None
    design: float | None = None


@dataclass(frozen=True)
class HeldOutResults:
    """A build's held-out rows, with what its baseline is and where they came
    from."""

    targets: tuple[HeldOutTarget, ...]
    baseline: str | None
    source: str


@dataclass(frozen=True)
class AreaEffectiveSampleSize:
    """Effective sample size by area at each level, on one named basis."""

    basis: str
    by_level: Mapping[str, Mapping[str, float]]
    source: str


@dataclass(frozen=True)
class StoredBuild:
    """A build's stored per-target results and what identifies them.

    ``identity`` is the adapter's JSON-safe record of the build: the digests
    of its files, its feed, engine and code. It is copied into the scorecard.
    """

    build: str
    targets: tuple[StoredTarget, ...]
    identity: Mapping[str, Any] = field(default_factory=dict)
    held_out: HeldOutResults | None = None
    effective_sample_size: AreaEffectiveSampleSize | None = None


@dataclass(frozen=True)
class StoredComparisonInputs:
    """:func:`compare_stored_builds`' arguments for one pair of builds.

    A release's reader of its stored builds returns them (for example
    ``microcosm.build.us_runtime.stored_builds.us_local_area_comparison_inputs``),
    and a caller passes each field as the argument of the same name::

        compare_stored_builds(
            inputs.candidate,
            inputs.reference,
            weigh=inputs.weigh,
            weighting=inputs.weighting,
            loss_cap=inputs.loss_cap,
            blocking_subset=inputs.blocking_subset,
            sensitivity_caps=inputs.sensitivity_caps,
            limits=inputs.limits,
            run_metadata=inputs.run_metadata,
        )

    The other arguments of :func:`compare_stored_builds` keep their defaults.
    """

    candidate: StoredBuild
    reference: StoredBuild
    weigh: Callable[[Sequence[StoredTarget]], np.ndarray]
    weighting: Mapping[str, Any] | Callable[[], Mapping[str, Any]]
    loss_cap: float
    blocking_subset: Mapping[str, Any]
    sensitivity_caps: Sequence[float] = ()
    limits: Sequence[str] = ()
    run_metadata: Mapping[str, Any] = field(default_factory=dict)


def signed_relative_error(target: float, estimate: float) -> float:
    """``(estimate - target) / target``; the raw delta when the target is zero.

    The rule of the US head-to-head scorer and of the build's diagnostics.
    """

    target = float(target)
    estimate = float(estimate)
    return (estimate - target) / target if target != 0.0 else estimate - target


def _scale(target: float) -> float:
    return max(abs(float(target)), 1.0)


def _capped_error(target: float, estimate: float, cap: float) -> float:
    return min(abs(float(estimate) - float(target)) / _scale(target), float(cap))


def _index(
    build: StoredBuild, side: str
) -> dict[tuple[str, Hashable | None], StoredTarget]:
    rows: dict[tuple[str, Hashable | None], StoredTarget] = {}
    for row in build.targets:
        if row.key in rows:
            raise ValueError(
                f"The {side} build {build.build} stores target {row.key!r} twice."
            )
        if not (math.isfinite(row.target) and math.isfinite(row.estimate)):
            raise ValueError(
                f"The {side} build {build.build} stores a non-finite target or "
                f"estimate for {row.key!r}."
            )
        rows[row.key] = row
    return rows


def _values_match(left: float, right: float, *, rel_tol: float, abs_tol: float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=rel_tol, abs_tol=abs_tol)


def _row_label(row: StoredTarget) -> dict[str, Any]:
    return {
        "name": row.name,
        "period": row.period,
        "family": row.family,
        "group": row.group,
        "level": row.level,
        "area": row.area,
        "parent_area": row.parent_area,
        "in_blocking_subset": row.blocking_clause is not None,
        "blocking_clause": row.blocking_clause,
    }


def _absent_rows(
    present: Mapping[tuple[str, Hashable | None], StoredTarget],
    other: Mapping[tuple[str, Hashable | None], StoredTarget],
    *,
    other_side: str,
    other_build: str,
) -> dict[str, Any]:
    """Rows one build has and the other lacks, each with its reason."""

    other_cells = {(row.family, row.level) for row in other.values()}
    rows = []
    for key in sorted(set(present) - set(other), key=_sort_key):
        row = present[key]
        if (row.family, row.level) in other_cells:
            reason = NO_ROW_OF_THIS_NAME
            detail = (
                f"the {other_side} build {other_build} has rows of family "
                f"{row.family!r} at level {row.level!r}, but none of this name "
                "and period"
            )
        else:
            reason = NO_ROWS_AT_FAMILY_AND_LEVEL
            detail = (
                f"the {other_side} build {other_build} has no rows of family "
                f"{row.family!r} at level {row.level!r}"
            )
        rows.append({**_row_label(row), "reason": reason, "detail": detail})
    by_reason = Counter(row["reason"] for row in rows)
    by_cell = Counter(f"{row['family']}|{row['level']}" for row in rows)
    in_blocking = [row for row in rows if row["in_blocking_subset"]]
    return {
        "count": len(rows),
        "by_reason": dict(sorted(by_reason.items())),
        "by_family_and_level": dict(sorted(by_cell.items())),
        "in_blocking_subset_count": len(in_blocking),
        "in_blocking_subset_by_family_and_level": dict(
            sorted(Counter(f"{r['family']}|{r['level']}" for r in in_blocking).items())
        ),
        "rows": rows,
    }


def _sort_key(key: tuple[str, Hashable | None]) -> tuple[str, str]:
    return (key[0], "" if key[1] is None else str(key[1]))


@dataclass(frozen=True)
class _Compared:
    """Compared rows as aligned arrays, with their per-target comparison."""

    rows: tuple[StoredTarget, ...]
    reference_rows: tuple[StoredTarget, ...]
    targets: np.ndarray
    candidate_estimates: np.ndarray
    reference_estimates: np.ndarray
    weights: np.ndarray
    cap: float

    @cached_property
    def candidate_relative_errors(self) -> np.ndarray:
        return np.asarray(
            [
                signed_relative_error(t, e)
                for t, e in zip(self.targets, self.candidate_estimates, strict=True)
            ],
            dtype=np.float64,
        )

    @cached_property
    def reference_relative_errors(self) -> np.ndarray:
        return np.asarray(
            [
                signed_relative_error(t, e)
                for t, e in zip(self.targets, self.reference_estimates, strict=True)
            ],
            dtype=np.float64,
        )

    @cached_property
    def candidate_capped(self) -> np.ndarray:
        return self.capped(self.candidate_estimates)

    @cached_property
    def reference_capped(self) -> np.ndarray:
        return self.capped(self.reference_estimates)

    def scaled(self, estimates: np.ndarray) -> np.ndarray:
        """``|estimate - target| / max(|target|, 1)``, before the cap."""

        return np.abs(estimates - self.targets) / np.maximum(np.abs(self.targets), 1.0)

    def capped(self, estimates: np.ndarray, cap: float | None = None) -> np.ndarray:
        cap = self.cap if cap is None else float(cap)
        return np.minimum(self.scaled(estimates), cap)

    def beyond_cap(self, indices: np.ndarray, cap: float) -> dict[str, Any]:
        """How many of the rows miss by more than the cap, per build."""

        return {
            "cap": float(cap),
            _CANDIDATE: int(
                (self.scaled(self.candidate_estimates)[indices] > cap).sum()
            ),
            _REFERENCE: int(
                (self.scaled(self.reference_estimates)[indices] > cap).sum()
            ),
        }


def _weighted_loss(
    estimates: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    cap: float,
) -> float:
    from microcosm.calibrate import relative_error_loss

    if not len(targets):
        return math.nan
    return float(
        relative_error_loss(
            estimates, targets, target_loss_weights=weights, target_loss_cap=cap
        )
    )


def _relative_rows(targets: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """The rows of ``idx`` whose relative error is defined: a nonzero target.

    A zero target's error is the raw delta (:func:`signed_relative_error`), in
    the target's own units, so the within-tolerance shares and the error
    statistics leave such rows out; each scope, held-out side and group counts
    them as ``zero_target_count``. The loss keeps them: it scales every error
    by ``max(|target|, 1)``.
    """

    return idx[targets[idx] != 0.0]


def _row_fit(
    compared: _Compared,
    idx: np.ndarray,
    lower: Sequence[str],
    candidate_errors: np.ndarray,
    reference_errors: np.ndarray,
) -> dict[str, Any]:
    """Closer counts include zero targets. Relative shares need a nonzero target."""
    relative = _relative_rows(compared.targets, idx)
    counts = Counter(lower[i] for i in idx)

    def share(errors: np.ndarray) -> float | None:
        if not len(relative):
            return None
        return float((np.abs(errors[relative]) <= WITHIN_TOLERANCE).mean())

    return {
        "target_count": len(idx),
        "within_tolerance_target_count": len(relative),
        "candidate_within_tolerance_share": share(candidate_errors),
        "reference_within_tolerance_share": share(reference_errors),
        "candidate_lower_count": counts[LOWER_CANDIDATE],
        "reference_lower_count": counts[LOWER_REFERENCE],
        "equal_count": counts[LOWER_EQUAL],
    }


def _fit_by_weight(
    compared: _Compared,
    idx: np.ndarray,
    lower: Sequence[str],
    candidate_errors: np.ndarray,
    reference_errors: np.ndarray,
) -> dict[str, Any]:
    training = compared.weights[idx] > 0
    args = (lower, candidate_errors, reference_errors)
    fit = _row_fit(compared, idx[training], *args)
    fit["training_target_count"] = fit.pop("target_count")
    fit["zero_weight"] = _row_fit(compared, idx[~training], *args)
    return fit


def _group_measures(
    compared: _Compared,
    indices: Sequence[int],
    *,
    lower: Sequence[str],
    candidate_errors: np.ndarray,
    reference_errors: np.ndarray,
    total_weight: float,
) -> dict[str, Any]:
    """One group's measures on the shared yardstick."""

    idx = np.asarray(indices, dtype=np.int64)
    n = len(idx)
    weights = compared.weights[idx]
    group_weight = float(weights.sum())
    candidate_capped = compared.candidate_capped[idx]
    reference_capped = compared.reference_capped[idx]
    candidate_sum = float((weights * candidate_capped).sum())
    reference_sum = float((weights * reference_capped).sum())
    fit = _fit_by_weight(compared, idx, lower, candidate_errors, reference_errors)
    relative = _relative_rows(compared.targets, idx[weights > 0])
    m = len(relative)
    candidate_abs = np.abs(candidate_errors[relative])
    reference_abs = np.abs(reference_errors[relative])
    candidate_loss = candidate_sum / group_weight if group_weight else None
    reference_loss = reference_sum / group_weight if group_weight else None
    return {
        "target_count": n,
        "zero_target_count": int(np.count_nonzero(compared.targets[idx] == 0)),
        "weight_share": group_weight / total_weight if total_weight else 0.0,
        "candidate_loss": candidate_loss,
        "reference_loss": reference_loss,
        "candidate_minus_reference_loss": (
            candidate_loss - reference_loss if group_weight else None
        ),
        "candidate_loss_contribution": candidate_sum / total_weight
        if total_weight
        else 0.0,
        "reference_loss_contribution": reference_sum / total_weight
        if total_weight
        else 0.0,
        "loss_contribution_delta": (candidate_sum - reference_sum) / total_weight
        if total_weight
        else 0.0,
        **fit,
        "candidate_median_absolute_relative_error": float(np.median(candidate_abs))
        if m
        else None,
        "reference_median_absolute_relative_error": float(np.median(reference_abs))
        if m
        else None,
        "candidate_loss_higher": bool(group_weight and candidate_loss > reference_loss),
    }


def _grouped(
    compared: _Compared,
    key_of: Callable[[StoredTarget], str],
    **measures: Any,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(compared.rows):
        groups.setdefault(key_of(row), []).append(index)
    return {
        key: _group_measures(compared, indices, **measures)
        for key, indices in sorted(groups.items())
    }


def _worse_on(groups: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The groups where the candidate's loss is higher, largest share first."""

    worse = [
        {"group": key, **values}
        for key, values in groups.items()
        if values["candidate_loss_higher"]
    ]
    return sorted(
        worse, key=lambda row: (-row["loss_contribution_delta"], row["group"])
    )


def _scope_totals(
    compared: _Compared,
    indices: Sequence[int],
    *,
    lower: Sequence[str],
    candidate_errors: np.ndarray,
    reference_errors: np.ndarray,
    by_family: Mapping[str, Mapping[str, Any]] | None = None,
    by_level: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    idx = np.asarray(indices, dtype=np.int64)
    weights = compared.weights[idx]
    targets = compared.targets[idx]
    # A blocking subset made up of measured rows has no loss.
    candidate_loss = reference_loss = difference = None
    if weights.any():
        candidate_loss = _weighted_loss(
            compared.candidate_estimates[idx], targets, weights, compared.cap
        )
        reference_loss = _weighted_loss(
            compared.reference_estimates[idx], targets, weights, compared.cap
        )
        difference = candidate_loss - reference_loss
    fit = _fit_by_weight(compared, idx, lower, candidate_errors, reference_errors)
    relative = _relative_rows(compared.targets, idx)
    totals = {
        "target_count": len(idx),
        "zero_target_count": len(idx) - len(relative),
        "weighted_loss": {
            _CANDIDATE: candidate_loss,
            _REFERENCE: reference_loss,
            "candidate_minus_reference": difference,
        },
        "within_tolerance_share": {
            "tolerance": WITHIN_TOLERANCE,
            _CANDIDATE: fit.pop("candidate_within_tolerance_share"),
            _REFERENCE: fit.pop("reference_within_tolerance_share"),
        },
        "rows_beyond_cap": compared.beyond_cap(idx, compared.cap),
        **fit,
    }
    if by_family is not None:
        totals["families_with_candidate_loss_higher"] = sorted(
            key for key, value in by_family.items() if value["candidate_loss_higher"]
        )
    if by_level is not None:
        totals["levels_with_candidate_loss_higher"] = sorted(
            key for key, value in by_level.items() if value["candidate_loss_higher"]
        )
    return totals


def _candidate_rules(
    totals: Mapping[str, Any], margins: Sequence[float]
) -> list[dict[str, Any]]:
    """What each candidate rule would have decided on one scope; none applied.

    Each rule records in ``judged_on_rows`` the compared rows its verdict
    rests on. Only training rows count. The share within tolerance also
    requires a nonzero target (:func:`_relative_rows`).
    """

    if not totals["training_target_count"]:
        return []
    loss = totals["weighted_loss"]
    candidate = float(loss[_CANDIDATE])
    reference = float(loss[_REFERENCE])
    share = totals["within_tolerance_share"]
    rules = [
        {
            "rule": "strictly_lower_total_loss",
            "description": "the candidate's weighted loss is lower than the reference's",
            "would_pass": bool(candidate < reference),
        }
    ]
    for margin in margins:
        bound = reference * (1.0 + float(margin))
        rules.append(
            {
                "rule": f"total_loss_within_{round(float(margin) * 100, 4):g}pct",
                "description": (
                    "the candidate's weighted loss is at most "
                    f"{1.0 + float(margin):g} times the reference's"
                ),
                "margin": float(margin),
                "bound": bound,
                "would_pass": bool(candidate <= bound),
            }
        )
    rules.extend(
        [
            {
                "rule": "within_tolerance_share_not_lower",
                "description": (
                    "the candidate's share of rows within "
                    f"{WITHIN_TOLERANCE:.0%} of target is not lower"
                ),
                "judged_on_rows": totals["within_tolerance_target_count"],
                "would_pass": bool(
                    totals["within_tolerance_target_count"]
                    and share[_CANDIDATE] >= share[_REFERENCE]
                ),
            },
            {
                "rule": "majority_of_rows_closer",
                "description": "the candidate is closer on more rows than the reference",
                "would_pass": bool(
                    totals["candidate_lower_count"] > totals["reference_lower_count"]
                ),
            },
        ]
    )
    if "families_with_candidate_loss_higher" in totals:
        rules.append(
            {
                "rule": "no_family_worse",
                "description": "no family's loss is higher for the candidate",
                "would_pass": not totals["families_with_candidate_loss_higher"],
            }
        )
    if "levels_with_candidate_loss_higher" in totals:
        rules.append(
            {
                "rule": "no_level_worse",
                "description": "no geography level's loss is higher for the candidate",
                "would_pass": not totals["levels_with_candidate_loss_higher"],
            }
        )
    for rule in rules:
        rule.setdefault("judged_on_rows", totals["training_target_count"])
        rule["zero_weight_rows"] = totals["zero_weight"]["target_count"]
    return rules


def _compared_share(compared: int, rows: int) -> dict[str, Any]:
    """How many of a scope's rows in either build its verdicts rest on."""

    return {
        "compared": compared,
        "rows": rows,
        "share": compared / rows if rows else math.nan,
    }


def _distribution(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    if not len(array):
        return {"count": 0}
    return {
        "count": int(len(array)),
        "min": float(array.min()),
        "p10": float(np.quantile(array, 0.10)),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
        "max": float(array.max()),
    }


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else math.nan


def _held_out_summary(
    estimates: np.ndarray, targets: np.ndarray, cap: float
) -> dict[str, float]:
    """One held-out summary on the build's own scale, zero targets as in rule 3.

    :func:`microcosm.build.target_holdouts.error_summary` scales each error by
    ``max(|target|, 1)``, so a zero target's error is the raw delta. The error
    statistics and the share within 10% are taken over the rows with a nonzero
    target; the capped loss keeps every row. With no zero target this is the
    build's own held-out summary.
    """

    from microcosm.build.target_holdouts import error_summary

    whole = error_summary(estimates, targets, cap=cap)
    nonzero = targets != 0.0
    if nonzero.all():
        return whole
    summary = (
        error_summary(estimates[nonzero], targets[nonzero], cap=cap)
        if nonzero.any()
        else dict.fromkeys(whole, math.nan)
    )
    return {**summary, "capped_loss": whole["capped_loss"]}


def _held_out_side(results: HeldOutResults | None, cap: float) -> dict[str, Any]:
    if results is None or not results.targets:
        return {"present": False, "n_targets": 0}
    rows = results.targets
    targets = np.asarray([row.target for row in rows], dtype=np.float64)
    calibrated = np.asarray([row.calibrated for row in rows], dtype=np.float64)
    scale = np.maximum(np.abs(targets), 1.0)
    calibrated_error = np.abs(calibrated - targets) / scale
    payload: dict[str, Any] = {
        "present": True,
        "source": results.source,
        "n_targets": len(rows),
        "zero_target_count": int((targets == 0.0).sum()),
        "report_only": True,
        "calibrated": _held_out_summary(calibrated, targets, cap),
    }
    baseline_error = None
    if all(row.baseline is not None for row in rows):
        baseline = np.asarray([row.baseline for row in rows], dtype=np.float64)
        baseline_error = np.abs(baseline - targets) / scale
        payload["baseline"] = results.baseline
        payload["baseline_errors"] = _held_out_summary(baseline, targets, cap)
        payload["calibrated_beats_baseline_share"] = float(
            (calibrated_error < baseline_error).mean()
        )
    if all(row.design is not None for row in rows):
        design = np.asarray([row.design for row in rows], dtype=np.float64)
        payload["design_weights"] = _held_out_summary(design, targets, cap)

    def grouped(key_of: Callable[[HeldOutTarget], str | None]) -> dict[str, Any]:
        groups: dict[str, list[int]] = {}
        for index, row in enumerate(rows):
            groups.setdefault(key_of(row) or _UNASSIGNED, []).append(index)
        out = {}
        for key, indices in sorted(groups.items()):
            idx = np.asarray(indices)
            relative = _relative_rows(targets, idx)
            entry = {
                "n_targets": len(indices),
                "zero_target_count": len(idx) - len(relative),
                "calibrated_mean_absolute_relative_error": _mean(
                    calibrated_error[relative]
                ),
                "calibrated_within_tolerance_share": _mean(
                    calibrated_error[relative] <= WITHIN_TOLERANCE
                ),
            }
            if baseline_error is not None:
                entry["baseline_mean_absolute_relative_error"] = _mean(
                    baseline_error[relative]
                )
                # Closer is judged within each row, in one unit: zero targets stay.
                entry["calibrated_beats_baseline_share"] = float(
                    (calibrated_error[idx] < baseline_error[idx]).mean()
                )
            out[key] = entry
        return out

    payload["by_level"] = grouped(lambda row: row.level)
    payload["by_family"] = grouped(lambda row: row.family)
    payload["by_parent_area"] = grouped(lambda row: row.parent_area)
    return payload


def _held_out(
    candidate: StoredBuild, reference: StoredBuild, cap: float
) -> dict[str, Any]:
    candidate_side = _held_out_side(candidate.held_out, cap)
    reference_side = _held_out_side(reference.held_out, cap)
    if candidate_side["present"] and reference_side["present"]:
        assert candidate.held_out is not None and reference.held_out is not None
        candidate_rows = {row.name: row for row in candidate.held_out.targets}
        reference_rows = {row.name: row for row in reference.held_out.targets}
        shared = [
            name
            for name in sorted(set(candidate_rows) & set(reference_rows))
            if math.isclose(
                candidate_rows[name].target,
                reference_rows[name].target,
                rel_tol=1e-12,
                abs_tol=1e-9,
            )
        ]
        if shared:
            lower = Counter(
                _lower(
                    _capped_error(
                        candidate_rows[n].target, candidate_rows[n].calibrated, math.inf
                    ),
                    _capped_error(
                        reference_rows[n].target, reference_rows[n].calibrated, math.inf
                    ),
                )
                for n in shared
            )
            comparison: dict[str, Any] = {
                "comparable": True,
                "shared_targets": len(shared),
                "candidate_lower_count": lower[LOWER_CANDIDATE],
                "reference_lower_count": lower[LOWER_REFERENCE],
                "equal_count": lower[LOWER_EQUAL],
            }
        else:
            comparison = {
                "comparable": False,
                "reason": "the two builds held out no target of the same name and value",
            }
    else:
        missing = [
            side
            for side, payload in (
                (_CANDIDATE, candidate_side),
                (_REFERENCE, reference_side),
            )
            if not payload["present"]
        ]
        comparison = {
            "comparable": False,
            "reason": "no held-out rows stored for the "
            + " and the ".join(f"{side} build" for side in missing),
        }
    return {
        "report_only": True,
        _CANDIDATE: candidate_side,
        _REFERENCE: reference_side,
        "comparison": comparison,
    }


def _lower(candidate_error: float, reference_error: float) -> str:
    if candidate_error < reference_error:
        return LOWER_CANDIDATE
    if candidate_error > reference_error:
        return LOWER_REFERENCE
    return LOWER_EQUAL


def _effective_sample_size(
    candidate: StoredBuild, reference: StoredBuild
) -> dict[str, Any]:
    sides = {
        _CANDIDATE: candidate.effective_sample_size,
        _REFERENCE: reference.effective_sample_size,
    }
    payload: dict[str, Any] = {
        "report_only": True,
        **{
            side: (
                {"present": False}
                if value is None
                else {
                    "present": True,
                    "basis": value.basis,
                    "source": value.source,
                    "by_level": {
                        level: _distribution(areas.values())
                        for level, areas in sorted(value.by_level.items())
                    },
                }
            )
            for side, value in sides.items()
        },
    }
    candidate_ess = sides[_CANDIDATE]
    reference_ess = sides[_REFERENCE]
    if candidate_ess is None or reference_ess is None:
        missing = [side for side, value in sides.items() if value is None]
        payload["comparison"] = {
            "comparable": False,
            "reason": "no effective sample size by area stored for the "
            + " and the ".join(f"{side} build" for side in missing),
        }
        return payload
    if candidate_ess.basis != reference_ess.basis:
        payload["comparison"] = {
            "comparable": False,
            "reason": (
                f"the builds store it on different bases ({candidate_ess.basis!r} "
                f"and {reference_ess.basis!r})"
            ),
        }
        return payload
    levels = {}
    for level in sorted(set(candidate_ess.by_level) | set(reference_ess.by_level)):
        candidate_areas = candidate_ess.by_level.get(level, {})
        reference_areas = reference_ess.by_level.get(level, {})
        shared = sorted(set(candidate_areas) & set(reference_areas))
        ratios = [
            candidate_areas[area] / reference_areas[area]
            for area in shared
            if reference_areas[area] > 0
        ]
        levels[level] = {
            "areas_in_both": len(shared),
            "areas_only_in_candidate": len(set(candidate_areas) - set(reference_areas)),
            "areas_only_in_reference": len(set(reference_areas) - set(candidate_areas)),
            "candidate_higher_count": sum(
                candidate_areas[a] > reference_areas[a] for a in shared
            ),
            "reference_higher_count": sum(
                candidate_areas[a] < reference_areas[a] for a in shared
            ),
            "candidate_over_reference_ratio": _distribution(ratios),
        }
    payload["comparison"] = {
        "comparable": True,
        "basis": candidate_ess.basis,
        "by_level": levels,
    }
    return payload


def compare_stored_builds(
    candidate: StoredBuild,
    reference: StoredBuild,
    *,
    weigh: Callable[[Sequence[StoredTarget]], np.ndarray],
    weighting: Mapping[str, Any] | Callable[[], Mapping[str, Any]],
    loss_cap: float,
    blocking_subset: Mapping[str, Any],
    sensitivity_caps: Sequence[float] = (),
    loss_margins: Sequence[float] = DEFAULT_LOSS_MARGINS,
    value_rel_tol: float = 1e-12,
    value_abs_tol: float = 1e-9,
    limits: Sequence[str] = (),
    run_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The scorecard of ``candidate`` against ``reference`` (module docstring).

    ``weigh`` returns one nonnegative finite weight per compared row, from those
    rows alone. ``weighting`` describes it for the scorecard (its name and
    rule); a callable is called once the weights are computed, for a weight
    function whose description depends on the rows it was given.
    ``blocking_subset`` describes the declaration the rows'
    ``blocking_clause`` came from. ``sensitivity_caps`` are other caps to
    report the two losses under. ``limits`` are the adapter's own statements
    of what the comparison cannot show, added to the module's.

    Raises:
        ValueError: If a build stores a target twice or a non-finite value,
            if no row can be compared, or if ``weigh`` returns weights that
            are misaligned, negative, nonfinite or all zero.
    """

    if not (math.isfinite(loss_cap) and loss_cap > 0):
        raise ValueError(f"The loss cap must be positive and finite, not {loss_cap!r}.")
    candidate_rows = _index(candidate, _CANDIDATE)
    reference_rows = _index(reference, _REFERENCE)
    shared_keys = sorted(set(candidate_rows) & set(reference_rows), key=_sort_key)

    compared_keys: list[tuple[str, Hashable | None]] = []
    left_out: list[dict[str, Any]] = []
    blocking_disagreements: list[dict[str, Any]] = []
    for key in shared_keys:
        cand = candidate_rows[key]
        ref = reference_rows[key]
        differs = [
            name
            for name in ("family", "level", "area", "parent_area")
            if getattr(cand, name) != getattr(ref, name)
        ]
        if differs:
            left_out.append(
                {
                    **_row_label(cand),
                    "reason": LEFT_OUT_IDENTITY_DIFFERS,
                    "detail": "the builds disagree on the row's " + ", ".join(differs),
                    "reference": {name: getattr(ref, name) for name in differs},
                    "candidate_target": cand.target,
                    "reference_target": ref.target,
                    # Set aside before its values are compared, the row still
                    # says whether they match, for a count of equal values.
                    "target_values_match": _values_match(
                        cand.target,
                        ref.target,
                        rel_tol=value_rel_tol,
                        abs_tol=value_abs_tol,
                    ),
                }
            )
            continue
        if not _values_match(
            cand.target, ref.target, rel_tol=value_rel_tol, abs_tol=value_abs_tol
        ):
            left_out.append(
                {
                    **_row_label(cand),
                    "reason": LEFT_OUT_TARGET_VALUE_DIFFERS,
                    "detail": "the builds calibrated this target to different values",
                    "candidate_target": cand.target,
                    "reference_target": ref.target,
                    "candidate_over_reference_target": (
                        cand.target / ref.target if ref.target else None
                    ),
                }
            )
            continue
        if (cand.blocking_clause is None) != (ref.blocking_clause is None):
            blocking_disagreements.append(
                {
                    "name": cand.name,
                    "period": cand.period,
                    "candidate_clause": cand.blocking_clause,
                    "reference_clause": ref.blocking_clause,
                }
            )
        compared_keys.append(key)
    if not compared_keys:
        raise ValueError(
            f"{candidate.build} and {reference.build} share no target with the "
            "same name, period, identity and value: nothing can be compared."
        )

    rows = tuple(candidate_rows[key] for key in compared_keys)
    reference_compared = tuple(reference_rows[key] for key in compared_keys)
    weights = np.asarray(weigh(rows), dtype=np.float64)
    if weights.shape != (len(rows),) or not (
        np.isfinite(weights).all() and (weights >= 0).all() and weights.any()
    ):
        raise ValueError(
            "The weight function must return a positive total and one "
            "nonnegative finite weight per "
            f"compared row ({len(rows)}), got shape {weights.shape}."
        )
    weighting_description = dict(weighting() if callable(weighting) else weighting)
    compared = _Compared(
        rows=rows,
        reference_rows=reference_compared,
        targets=np.asarray([row.target for row in rows], dtype=np.float64),
        candidate_estimates=np.asarray(
            [row.estimate for row in rows], dtype=np.float64
        ),
        reference_estimates=np.asarray(
            [row.estimate for row in reference_compared], dtype=np.float64
        ),
        weights=weights,
        cap=float(loss_cap),
    )
    candidate_errors = compared.candidate_relative_errors
    reference_errors = compared.reference_relative_errors
    total_weight = float(weights.sum())
    candidate_loss = _weighted_loss(
        compared.candidate_estimates, compared.targets, weights, compared.cap
    )
    reference_loss = _weighted_loss(
        compared.reference_estimates, compared.targets, weights, compared.cap
    )
    # The per-row contributions must reproduce the canonical loss.
    for estimates, loss in (
        (compared.candidate_estimates, candidate_loss),
        (compared.reference_estimates, reference_loss),
    ):
        contributions = math.fsum(weights * compared.capped(estimates)) / total_weight
        if not math.isclose(contributions, loss, rel_tol=1e-9, abs_tol=1e-12):
            raise RuntimeError("Row contributions do not reproduce the weighted loss.")

    head_to_head = compare_scored_targets(
        [
            ScoredTarget(
                name=row.name,
                period=row.period,
                family=row.family,
                relative_error=float(error),
            )
            for row, error in zip(rows, candidate_errors, strict=True)
        ],
        [
            ScoredTarget(
                name=row.name,
                period=row.period,
                family=row.family,
                relative_error=float(error),
            )
            for row, error in zip(reference_compared, reference_errors, strict=True)
        ],
        candidate_loss=candidate_loss,
        reference_loss=reference_loss,
    )
    lower = [comparison.lower for comparison in head_to_head.comparisons]
    measures = {
        "lower": lower,
        "candidate_errors": candidate_errors,
        "reference_errors": reference_errors,
        "total_weight": total_weight,
    }
    by_level = _grouped(compared, lambda row: row.level, **measures)
    by_family = _grouped(compared, lambda row: str(row.family), **measures)
    by_family_and_level = _grouped(
        compared, lambda row: f"{row.family}|{row.level}", **measures
    )
    by_family_and_group = _grouped(
        compared, lambda row: f"{row.family}|{row.group or _UNASSIGNED}", **measures
    )
    by_parent_area = _grouped(
        compared, lambda row: row.parent_area or _UNASSIGNED, **measures
    )
    by_area = _grouped(
        compared, lambda row: f"{row.level}|{row.area or _UNASSIGNED}", **measures
    )

    scope_measures = {
        "lower": lower,
        "candidate_errors": candidate_errors,
        "reference_errors": reference_errors,
    }
    everything = _scope_totals(
        compared,
        range(len(rows)),
        by_family=by_family,
        by_level=by_level,
        **scope_measures,
    )
    blocking_indices = [
        index for index, row in enumerate(rows) if row.blocking_clause is not None
    ]
    blocking_compared = _Compared(
        rows=tuple(rows[i] for i in blocking_indices),
        reference_rows=tuple(reference_compared[i] for i in blocking_indices),
        targets=compared.targets[blocking_indices],
        candidate_estimates=compared.candidate_estimates[blocking_indices],
        reference_estimates=compared.reference_estimates[blocking_indices],
        weights=weights[blocking_indices],
        cap=compared.cap,
    )
    blocking_measures = {
        "lower": [lower[i] for i in blocking_indices],
        "candidate_errors": candidate_errors[blocking_indices],
        "reference_errors": reference_errors[blocking_indices],
        "total_weight": float(weights[blocking_indices].sum()),
    }
    if blocking_indices:
        blocking_by_family = _grouped(
            blocking_compared, lambda row: str(row.family), **blocking_measures
        )
        blocking_by_level = _grouped(
            blocking_compared, lambda row: row.level, **blocking_measures
        )
        blocking_totals = _scope_totals(
            blocking_compared,
            range(len(blocking_indices)),
            by_family=blocking_by_family,
            by_level=blocking_by_level,
            lower=blocking_measures["lower"],
            candidate_errors=blocking_measures["candidate_errors"],
            reference_errors=blocking_measures["reference_errors"],
        )
    else:
        blocking_by_family = {}
        blocking_by_level = {}
        blocking_totals = None

    only_in_candidate = _absent_rows(
        candidate_rows,
        reference_rows,
        other_side=_REFERENCE,
        other_build=reference.build,
    )
    only_in_reference = _absent_rows(
        reference_rows,
        candidate_rows,
        other_side=_CANDIDATE,
        other_build=candidate.build,
    )
    left_out_blocking = [row for row in left_out if row["in_blocking_subset"]]
    # The rows each scope's verdicts rest on, out of the scope's rows in either
    # build: compared, left out, or held by one build only.
    compared_share = {
        "blocking_subset": _compared_share(
            len(blocking_indices),
            len(blocking_indices)
            + len(left_out_blocking)
            + only_in_candidate["in_blocking_subset_count"]
            + only_in_reference["in_blocking_subset_count"],
        ),
        "entire_compared_surface": _compared_share(
            len(rows),
            len(rows)
            + len(left_out)
            + only_in_candidate["count"]
            + only_in_reference["count"],
        ),
    }
    clause_counts = Counter(row.blocking_clause for row in rows if row.blocking_clause)

    sensitivity = []
    for cap in sensitivity_caps:
        cap = float(cap)
        c_loss = _weighted_loss(
            compared.candidate_estimates, compared.targets, weights, cap
        )
        r_loss = _weighted_loss(
            compared.reference_estimates, compared.targets, weights, cap
        )
        entry: dict[str, Any] = {
            "loss_cap": cap,
            "entire_compared_surface": {
                _CANDIDATE: c_loss,
                _REFERENCE: r_loss,
                "candidate_minus_reference": c_loss - r_loss,
                "strictly_lower_total_loss": bool(c_loss < r_loss),
                "rows_beyond_cap": compared.beyond_cap(np.arange(len(rows)), cap),
            },
        }
        if blocking_compared.weights.any():
            bc = _weighted_loss(
                blocking_compared.candidate_estimates,
                blocking_compared.targets,
                blocking_compared.weights,
                cap,
            )
            br = _weighted_loss(
                blocking_compared.reference_estimates,
                blocking_compared.targets,
                blocking_compared.weights,
                cap,
            )
            entry["blocking_subset"] = {
                _CANDIDATE: bc,
                _REFERENCE: br,
                "candidate_minus_reference": bc - br,
                "strictly_lower_total_loss": bool(bc < br),
                "rows_beyond_cap": blocking_compared.beyond_cap(
                    np.arange(len(blocking_indices)), cap
                ),
            }
        sensitivity.append(entry)

    candidate_capped = compared.candidate_capped
    reference_capped = compared.reference_capped
    per_target = []
    for index, (row, comparison) in enumerate(
        zip(rows, head_to_head.comparisons, strict=True)
    ):
        per_target.append(
            {
                **_row_label(row),
                "basis": row.basis,
                "target": row.target,
                "candidate_estimate": row.estimate,
                "reference_estimate": reference_compared[index].estimate,
                "candidate_relative_error": comparison.candidate_relative_error,
                "reference_relative_error": comparison.reference_relative_error,
                "candidate_absolute_relative_error": (
                    comparison.candidate_absolute_relative_error
                ),
                "reference_absolute_relative_error": (
                    comparison.reference_absolute_relative_error
                ),
                "candidate_minus_reference_absolute_relative_error": (
                    comparison.candidate_absolute_relative_error
                    - comparison.reference_absolute_relative_error
                ),
                "weight": float(weights[index]),
                "candidate_capped_error": float(candidate_capped[index]),
                "reference_capped_error": float(reference_capped[index]),
                "lower_absolute_relative_error": comparison.lower,
            }
        )

    module_limits = [
        "Training rows are in-sample for both builds. Rows with zero weight "
        "are reported separately.",
        "Each build's estimates come from its own run, engine and target "
        "compilation; the two are not one register scored by one engine and "
        "one scorer.",
        "Rows only one build has, and shared rows whose target values or "
        "identity differ, are listed under surface and not compared.",
    ]
    return {
        "schema_version": STORED_TARGET_COMPARISON_SCHEMA_VERSION,
        "kind": "stored_target_comparison",
        "run_metadata": dict(run_metadata or {}),
        "yardstick": {
            "weighting": weighting_description,
            "weights_from": (
                "the compared rows' target values alone, so both builds carry "
                "the same weights"
            ),
            "loss": "microcosm.calibrate.relative_error_loss",
            "loss_rule": (
                "weighted mean over the compared rows of "
                "min(|estimate - target| / max(|target|, 1), cap)"
            ),
            "loss_cap": float(loss_cap),
            "sensitivity_loss_caps": [float(cap) for cap in sensitivity_caps],
            "relative_error_rule": (
                "(estimate - target) / target; when target is zero, the raw "
                "estimate-minus-target delta, which the within-tolerance shares "
                "and the median errors leave out (each scope and group counts "
                "these rows as zero_target_count). The medians use training rows only. "
                "`zero_target_count` covers every row, zero-weight rows included."
            ),
            "held_out_error_rule": (
                "|estimate - target| / max(|target|, 1), the scale of the build's "
                "own held-out report (microcosm.build.target_holdouts.error_summary). "
                "Unlike that report, the error statistics and the within-tolerance "
                "shares leave zero-target rows out (each side and group counts them "
                "as zero_target_count); the capped loss and the share closer than "
                "the baseline keep them"
            ),
            "within_tolerance": WITHIN_TOLERANCE,
            "value_match": {"rel_tol": value_rel_tol, "abs_tol": value_abs_tol},
        },
        "artifacts": {
            _REFERENCE: {
                "build": reference.build,
                "target_count": len(reference_rows),
                "identity": dict(reference.identity),
            },
            _CANDIDATE: {
                "build": candidate.build,
                "target_count": len(candidate_rows),
                "identity": dict(candidate.identity),
            },
        },
        "surface": {
            "candidate_targets": len(candidate_rows),
            "reference_targets": len(reference_rows),
            "shared_names": len(shared_keys),
            "compared": len(rows),
            "left_out": {
                "count": len(left_out),
                "by_reason": dict(
                    sorted(Counter(r["reason"] for r in left_out).items())
                ),
                "in_blocking_subset_count": len(left_out_blocking),
                "rows": left_out,
            },
            "only_in_candidate": only_in_candidate,
            "only_in_reference": only_in_reference,
        },
        "comparison": {
            "decision": "owner_decides",
            "no_threshold_applied": True,
            "weighted_loss": {
                _CANDIDATE: candidate_loss,
                _REFERENCE: reference_loss,
                "candidate_minus_reference": candidate_loss - reference_loss,
            },
            "entire_compared_surface": everything,
            "per_target_absolute_relative_error": {
                "target_count": everything["training_target_count"],
                "candidate_lower_count": everything["candidate_lower_count"],
                "equal_count": everything["equal_count"],
                "reference_lower_count": everything["reference_lower_count"],
                "zero_weight": everything["zero_weight"],
                "targets": per_target,
            },
            "by_level": by_level,
            "by_family": by_family,
            "by_family_and_level": by_family_and_level,
            "by_family_and_group": by_family_and_group,
            "by_parent_area": by_parent_area,
            "by_area": by_area,
            "candidate_worse_on": {
                "levels": _worse_on(by_level),
                "families": _worse_on(by_family),
                "family_groups": _worse_on(by_family_and_group),
                "parent_areas": _worse_on(by_parent_area),
            },
            "blocking_subset": {
                "declaration": dict(blocking_subset),
                "compared": len(blocking_indices),
                "compared_by_clause": dict(sorted(clause_counts.items())),
                "not_in_subset_compared": len(rows) - len(blocking_indices),
                "membership_disagreements": blocking_disagreements,
                "not_comparable": {
                    "left_out": len(left_out_blocking),
                    "only_in_candidate": only_in_candidate["in_blocking_subset_count"],
                    "only_in_reference": only_in_reference["in_blocking_subset_count"],
                },
                "totals": blocking_totals,
                "by_level": blocking_by_level,
                "by_family": blocking_by_family,
            },
            "candidate_rules": {
                "applied": False,
                "note": (
                    "what each rule would have decided; no rule is applied and "
                    "the owner decides"
                ),
                "compared_share": compared_share,
                "blocking_subset": (
                    _candidate_rules(blocking_totals, loss_margins)
                    if blocking_totals is not None
                    else []
                ),
                "entire_compared_surface": _candidate_rules(everything, loss_margins),
            },
            "loss_cap_sensitivity": sensitivity,
        },
        "held_out": _held_out(candidate, reference, float(loss_cap)),
        "effective_sample_size": _effective_sample_size(candidate, reference),
        "limits": [*module_limits, *limits],
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _pct(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{float(value):.1%}"


def _num(value: Any, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _signed(value: Any, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{float(value):+.{digits}f}"


def _cell(value: Any) -> str:
    """``value`` as one table cell: Markdown ends a cell at a bare ``|``."""

    return str(value).replace("|", "\\|")


def _group_table(
    groups: Mapping[str, Mapping[str, Any]],
    *,
    heading: str,
    labels: Mapping[str, str] | None = None,
) -> list[str]:
    labels = labels or {}
    lines = [
        f"| {heading} | Training rows | Rows for 10% | Weight share | Candidate loss | Reference loss | "
        "Difference | Candidate within 10% | Reference within 10% | "
        "Candidate closer | Reference closer |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, value in groups.items():
        lines.append(
            f"| {_cell(labels.get(key, key))} | {value['training_target_count']:,} | "
            f"{value['within_tolerance_target_count']:,} | "
            f"{_pct(value['weight_share'])} | {_num(value['candidate_loss'])} | "
            f"{_num(value['reference_loss'])} | "
            f"{_signed(value['candidate_minus_reference_loss'])} | "
            f"{_pct(value['candidate_within_tolerance_share'])} | "
            f"{_pct(value['reference_within_tolerance_share'])} | "
            f"{value['candidate_lower_count']:,} | {value['reference_lower_count']:,} |"
        )
    return lines


def _beyond_cap_text(beyond: Mapping[str, Any]) -> str:
    return (
        f"rows missing by more than the cap ({beyond['cap']:g}): candidate "
        f"{beyond['candidate']:,}, reference {beyond['reference']:,}"
    )


def _totals_lines(totals: Mapping[str, Any]) -> list[str]:
    loss = totals["weighted_loss"]
    share = totals["within_tolerance_share"]
    zero_targets = (
        totals["training_target_count"] - totals["within_tolerance_target_count"]
    )
    measured = totals["zero_weight"]
    return [
        f"- Rows compared: {totals['target_count']:,}",
        f"- Weighted loss: candidate {_num(loss['candidate'])}, reference "
        f"{_num(loss['reference'])} (difference "
        f"{_signed(loss['candidate_minus_reference'])})",
        f"- Within 10% on {totals['within_tolerance_target_count']:,} training rows: "
        f"candidate {_pct(share['candidate'])}, reference "
        f"{_pct(share['reference'])}"
        + (
            " (of the rows with a nonzero target; zero-target rows left out: "
            f"{zero_targets:,})"
            if zero_targets
            else ""
        ),
        f"- Closer on {totals['training_target_count']:,} training rows: "
        f"candidate {totals['candidate_lower_count']:,}, reference "
        f"{totals['reference_lower_count']:,}, equal {totals['equal_count']:,}",
        f"- Closer on {measured['target_count']:,} zero-weight rows: "
        f"candidate {measured['candidate_lower_count']:,}, reference "
        f"{measured['reference_lower_count']:,}, equal {measured['equal_count']:,}. "
        f"Within 10% on {measured['within_tolerance_target_count']:,} of these rows: "
        f"candidate {_pct(measured['candidate_within_tolerance_share'])}, "
        f"reference {_pct(measured['reference_within_tolerance_share'])}.",
        f"- {_beyond_cap_text(totals['rows_beyond_cap']).capitalize()}",
    ]


def _rules_lines(
    rules: Sequence[Mapping[str, Any]], base: Mapping[str, Any], rows_of: str
) -> list[str]:
    """Each rule's verdict, with the rows of its scope it is judged on."""

    lines = []
    for rule in rules:
        judged = rule["judged_on_rows"]
        zero_weight = rule["zero_weight_rows"]
        zero_targets = base["compared"] - judged - zero_weight
        lines.append(
            f"- `{rule['rule']}`: "
            f"{'would pass' if rule['would_pass'] else 'would not pass'}, judged on "
            f"{judged:,} of the {base['rows']:,} {rows_of} "
            f"({_pct(judged / base['rows'])}"
            + (f", zero-weight rows left out: {zero_weight:,}" if zero_weight else "")
            + (f"; zero-target rows left out: {zero_targets:,}" if zero_targets else "")
            + f"). It passes when {rule['description']}."
        )
    return lines


def render_markdown(
    payload: Mapping[str, Any],
    *,
    title: str = "Stored-results comparison",
    parent_area_heading: str = "Parent area",
    parent_area_labels: Mapping[str, str] | None = None,
    area_breakdowns: bool = True,
    group_breakdowns: bool = True,
    extra_sections: Sequence[tuple[str, Sequence[str]]] = (),
) -> str:
    """The scorecard for people to read: totals, breakdowns, no per-row values.

    Per-row values stay in the JSON. With ``area_breakdowns`` false the
    by-parent-area and by-area sections, and the lowest area's effective
    sample size, are left out, for a country whose area figures need a
    disclosure check before people read them; ``group_breakdowns`` false
    leaves out the table of groups within a family, whose smallest groups
    can be a few rows. ``extra_sections`` are the adapter's own
    ``(heading, lines)``, placed after the identity.
    """

    artifacts = payload["artifacts"]
    surface = payload["surface"]
    comparison = payload["comparison"]
    yardstick = payload["yardstick"]
    lines = [
        f"# {title}",
        "",
        f"- Candidate: `{artifacts['candidate']['build']}`",
        f"- Reference: `{artifacts['reference']['build']}`",
        f"- Decision: `{comparison['decision']}`; no threshold applied. The rules "
        "below record what each would have decided.",
        "",
        "## Identity",
        "",
    ]
    for side in ("reference", "candidate"):
        identity = artifacts[side]["identity"]
        lines.append(f"- {side.capitalize()}:")
        for key, value in identity.items():
            if isinstance(value, Mapping | list):
                continue
            lines.append(f"  - {key}: `{value}`")
    for heading, section in extra_sections:
        lines += ["", f"## {heading}", "", *section]
    lines += [
        "",
        "## Surface",
        "",
        f"- Rows: candidate {surface['candidate_targets']:,}, reference "
        f"{surface['reference_targets']:,}; shared names {surface['shared_names']:,}; "
        f"compared {surface['compared']:,}.",
        f"- Shared but left out: {surface['left_out']['count']:,} "
        f"({', '.join(f'{k}: {v:,}' for k, v in surface['left_out']['by_reason'].items()) or 'none'}).",
    ]
    for label, key in (
        ("Only in the candidate", "only_in_candidate"),
        ("Only in the reference", "only_in_reference"),
    ):
        absent = surface[key]
        cells = ", ".join(
            f"{cell} {count:,}" for cell, count in absent["by_family_and_level"].items()
        )
        lines.append(
            f"- {label}: {absent['count']:,}"
            + (f" ({cells})" if cells else "")
            + "; reasons: "
            + (
                ", ".join(f"{k} {v:,}" for k, v in absent["by_reason"].items())
                or "none"
            )
            + "."
        )
    lines += [
        "",
        "## Yardstick",
        "",
        f"- Weights: {yardstick['weighting'].get('name', 'adapter weights')}, "
        f"{yardstick['weights_from']}.",
        f"- Loss: {yardstick['loss_rule']}, cap {yardstick['loss_cap']:g}.",
        "",
        "## Totals",
        "",
        "### Blocking subset",
        "",
    ]
    blocking = comparison["blocking_subset"]
    declaration = blocking["declaration"]
    lines.append(
        "- Declared by: "
        + ", ".join(
            f"{k} `{v}`"
            for k, v in declaration.items()
            if not isinstance(v, Mapping | list)
        )
    )
    not_comparable = blocking["not_comparable"]
    lines.append(
        f"- Rows of the declared set that could not be compared: left out "
        f"{not_comparable['left_out']:,}, only in the candidate "
        f"{not_comparable['only_in_candidate']:,}, only in the reference "
        f"{not_comparable['only_in_reference']:,}."
    )
    if blocking["totals"] is not None:
        lines += _totals_lines(blocking["totals"])
    else:
        lines.append("- No compared row is in the declared set.")
    lines += ["", "### Entire compared surface", ""]
    lines += _totals_lines(comparison["entire_compared_surface"])
    lines += ["", "## What each candidate rule would have decided", ""]
    rules = comparison["candidate_rules"]
    base = rules["compared_share"]
    lines += ["On the blocking subset:", ""]
    lines += _rules_lines(
        rules["blocking_subset"],
        base["blocking_subset"],
        "rows of the declared set that either build has",
    ) or ["- No training rows in this subset."]
    lines += ["", "On the entire compared surface:", ""]
    lines += _rules_lines(
        rules["entire_compared_surface"],
        base["entire_compared_surface"],
        "rows that either build has",
    )
    if comparison["loss_cap_sensitivity"]:
        lines += ["", "Under another loss cap:", ""]
        for entry in comparison["loss_cap_sensitivity"]:
            surface_entry = entry["entire_compared_surface"]
            text = (
                f"- Cap {entry['loss_cap']:g}, entire compared surface: candidate "
                f"{_num(surface_entry['candidate'])}, reference "
                f"{_num(surface_entry['reference'])}; candidate strictly lower: "
                f"{surface_entry['strictly_lower_total_loss']}; "
                f"{_beyond_cap_text(surface_entry['rows_beyond_cap'])}."
            )
            if "blocking_subset" in entry:
                blocking_entry = entry["blocking_subset"]
                text += (
                    f" Blocking subset: candidate {_num(blocking_entry['candidate'])}, "
                    f"reference {_num(blocking_entry['reference'])}; candidate strictly "
                    f"lower: {blocking_entry['strictly_lower_total_loss']}."
                )
            lines.append(text)
    lines += ["", "## By level", ""]
    lines += _group_table(comparison["by_level"], heading="Level")
    lines += ["", "## By family and level", ""]
    lines += _group_table(comparison["by_family_and_level"], heading="Family and level")
    worse = comparison["candidate_worse_on"]
    lines += ["", "## Where the candidate's loss is higher", ""]
    lines.append(
        "- Levels: " + (", ".join(row["group"] for row in worse["levels"]) or "none")
    )
    lines.append(
        "- Families: "
        + (", ".join(row["group"] for row in worse["families"]) or "none")
    )
    groups = comparison["by_family_and_group"]
    worse_groups = worse["family_groups"]
    if group_breakdowns and worse_groups:
        shown = worse_groups[:_WORSE_GROUPS_SHOWN]
        lines += [
            f"- Groups within a family: {len(worse_groups)} of {len(groups)}. "
            f"The {len(shown)} that add most to the difference between the two "
            "losses (over all groups, the contributions add up to that "
            "difference):",
            "",
            "| Family and group | Training rows | Candidate loss | Reference loss | "
            "Contribution to the difference | Candidate closer | "
            "Reference closer |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in shown:
            lines.append(
                f"| {_cell(row['group'])} | {row['training_target_count']:,} | "
                f"{_num(row['candidate_loss'])} | {_num(row['reference_loss'])} | "
                f"{_signed(row['loss_contribution_delta'])} | "
                f"{row['candidate_lower_count']:,} | {row['reference_lower_count']:,} |"
            )
        lines.append("")
    elif group_breakdowns:
        lines.append(f"- Groups within a family: none of {len(groups)}.")
    if area_breakdowns:
        labels = parent_area_labels or {}
        parents = comparison["by_parent_area"]
        worse_parents = worse["parent_areas"]
        lines.append(
            f"- {parent_area_heading}s: {len(worse_parents)} of {len(parents)}: "
            + (
                ", ".join(
                    labels.get(row["group"], row["group"]) for row in worse_parents
                )
                or "none"
            )
        )
        lines += ["", f"## By {parent_area_heading.lower()}", ""]
        lines += _group_table(parents, heading=parent_area_heading, labels=labels)
        lines += ["", "## By area, summarized per level", ""]
        per_level: dict[str, Counter] = {}
        for key, value in comparison["by_area"].items():
            level = key.split("|", 1)[0]
            counter = per_level.setdefault(level, Counter())
            counter["areas"] += 1
            if value["candidate_loss"] is None or value["reference_loss"] is None:
                counter["no_loss"] += 1
            elif value["candidate_loss"] < value["reference_loss"]:
                counter["candidate_lower"] += 1
            elif value["candidate_loss"] > value["reference_loss"]:
                counter["reference_lower"] += 1
            else:
                counter["equal"] += 1
        for level, counter in sorted(per_level.items()):
            lines.append(
                f"- {level}: {counter['areas']:,} areas. Candidate's loss lower in "
                f"{counter['candidate_lower']:,}, reference's in "
                f"{counter['reference_lower']:,}, equal in {counter['equal']:,}, "
                f"no loss in {counter['no_loss']:,}."
            )
    held_out = payload["held_out"]
    lines += ["", "## Held-out rows (report only)", ""]
    for side in ("candidate", "reference"):
        entry = held_out[side]
        if not entry["present"]:
            lines.append(f"- {side.capitalize()}: none stored.")
            continue
        text = (
            f"- {side.capitalize()}: {entry['n_targets']:,} rows from {entry['source']}; "
            f"calibrated mean absolute relative error "
            f"{_num(entry['calibrated']['mean_abs_rel_error'], 4)}, within 10% "
            f"{_pct(entry['calibrated']['fraction_within_10pct'])}"
        )
        if "baseline_errors" in entry:
            text += (
                f"; baseline ({entry['baseline']}) "
                f"{_num(entry['baseline_errors']['mean_abs_rel_error'], 4)}, within 10% "
                f"{_pct(entry['baseline_errors']['fraction_within_10pct'])}; calibrated "
                f"closer than the baseline on {_pct(entry['calibrated_beats_baseline_share'])}"
            )
        if entry["zero_target_count"]:
            text += (
                "; the errors and the shares within 10% are of the rows with a "
                "nonzero target (zero-target rows left out: "
                f"{entry['zero_target_count']:,})"
            )
        lines.append(text + ".")
    held_comparison = held_out["comparison"]
    lines.append(
        "- Between the builds: "
        + (
            f"{held_comparison['shared_targets']:,} shared rows; candidate closer on "
            f"{held_comparison['candidate_lower_count']:,}, reference on "
            f"{held_comparison['reference_lower_count']:,}."
            if held_comparison["comparable"]
            else f"not comparable: {held_comparison['reason']}."
        )
    )
    ess = payload["effective_sample_size"]
    lines += ["", "## Effective sample size by area (report only)", ""]
    ess_comparison = ess["comparison"]
    if ess_comparison["comparable"]:
        lines.append(f"- Basis: {ess_comparison['basis']}.")
        for level, entry in ess_comparison["by_level"].items():
            ratio = entry["candidate_over_reference_ratio"]
            candidate_dist = ess["candidate"]["by_level"].get(level, {})
            reference_dist = ess["reference"]["by_level"].get(level, {})
            text = (
                f"- {level}: {entry['areas_in_both']:,} areas in both; candidate higher "
                f"in {entry['candidate_higher_count']:,}, reference higher in "
                f"{entry['reference_higher_count']:,}. Median: candidate "
                f"{_num(candidate_dist.get('median'), 1)}, reference "
                f"{_num(reference_dist.get('median'), 1)}. Candidate over reference: "
                f"median {_num(ratio.get('median'), 2)}"
            )
            if area_breakdowns:
                text += (
                    f", lowest {_num(ratio.get('min'), 2)}. Lowest area: candidate "
                    f"{_num(candidate_dist.get('min'), 1)}, reference "
                    f"{_num(reference_dist.get('min'), 1)}"
                )
            lines.append(text + ".")
    else:
        lines.append(f"- Not comparable: {ess_comparison['reason']}.")
    lines += ["", "## What this comparison cannot show", ""]
    lines += [f"- {limit}" for limit in payload["limits"]]
    return "\n".join(lines) + "\n"
