"""The promotion check: a build against its release's current build.

Each release's promotion part declares one entry of this check (the US
entries name it ``us_current_build_comparison``, the UK entries
``uk_current_build_comparison``). The check reads the per-target rows the two
builds stored, through the reader its entry's ``release`` parameter names,
compares them with
:func:`microcosm.build.stored_target_comparison.compare_stored_builds`, and
passes when the build's total capped loss on the release's declared target
set (the scorecard's blocking subset) is at most ``1 + tolerance`` times the
current build's.

A tolerance above zero lets through a build whose loss differs from the
current build's by the small amount two builds' random draws move it, and
stops a build that is clearly worse.

The loss is summed only over the targets both builds store with the same
value, so a build that drops or revises most of the current build's targets
would be judged on the few left. ``minimum_current_target_share`` sets how many
of the current build's targets in the declared set the build must store with
the same value; targets only the build adds don't count against it. Each
promotion entry sets 0.8 (Anthony, 2026-12-24); below it the check raises
:class:`~microcosm.build.gate_battery.EvidenceAbsent`. ``strictly_lower`` and
``same_target_rows`` give the exact-k arm's stricter rule: a loss strictly
below the bound, on exactly the current build's target rows.

When the two builds share no row that can be compared, none of the
compared rows is in the declared target set, or the build stores too few of
the current build's targets with the same value, the check raises
:class:`~microcosm.build.gate_battery.EvidenceAbsent`: the battery records
``evidence_absent``, which every promotion entry declares blocking. Any other
error a reader or the comparison raises (a missing file, a digest that does
not match) fails the check with that error.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from importlib import import_module
from os import PathLike
from typing import Any

from microcosm.build.gate_battery import EvidenceAbsent
from microcosm.build.gates import GateResult
from microcosm.build.stored_target_comparison import (
    StoredTarget,
    compare_stored_builds,
)

__all__ = ["CURRENT_BUILD_COMPARISON", "RELEASE_READERS", "current_build_comparison"]

#: The result name the check mints; each country's binding re-mints it under
#: the check's declared name.
CURRENT_BUILD_COMPARISON = "current_build_comparison"

#: Each release's reader of two stored builds, as ``module:function``. A
#: reader takes the build's folder and the current build's folder and returns
#: a :class:`~microcosm.build.stored_target_comparison.StoredComparisonInputs`.
RELEASE_READERS: Mapping[str, str] = {
    "microcosm-us-2024-national": (
        "microcosm.build.us_runtime.stored_builds:us_national_comparison_inputs"
    ),
    "microcosm-us-2024-local": (
        "microcosm.build.us_runtime.stored_builds:us_local_area_comparison_inputs"
    ),
    "microcosm-uk-2024-25-national": (
        "microcosm.build.uk_runtime.stored_builds:uk_national_comparison_inputs"
    ),
    "microcosm-uk-2024-25-dense": (
        "microcosm.build.uk_runtime.stored_builds:uk_local_area_comparison_inputs"
    ),
}

#: The message ``compare_stored_builds`` raises when no row can be compared.
_NOTHING_COMPARABLE = "share no target with the same name"

_RULE = "total_loss_within_tolerance"
_SCOPE = "blocking_subset"


def _reader_of(release: str) -> Callable[[Any, Any], Any] | None:
    """The reader of ``release``'s stored builds, or ``None`` if it has none."""

    reference = RELEASE_READERS.get(release)
    if reference is None:
        return None
    module, _, name = reference.partition(":")
    return getattr(import_module(module), name)


def _checked_tolerance(tolerance: object) -> float:
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError(
            f"tolerance must be a finite number of zero or more, not {tolerance!r}."
        )
    return float(tolerance)


def _checked_minimum_share(minimum: object) -> float:
    if (
        isinstance(minimum, bool)
        or not isinstance(minimum, (int, float))
        or not math.isfinite(minimum)
        or not 0 <= minimum <= 1
    ):
        raise ValueError(
            "minimum_current_target_share must be a number from 0 to 1, not "
            f"{minimum!r}."
        )
    return float(minimum)


def _current_targets_shared(
    current_targets: Iterable[StoredTarget], surface: Mapping[str, Any]
) -> dict[str, Any]:
    """How many of the current build's targets in the declared set the build
    also stores with the same value: every one not left out of the
    comparison and not held by the current build only."""

    declared = {row.key for row in current_targets if row.blocking_clause is not None}
    not_shared = {
        (row["name"], row["period"])
        for rows in (surface["left_out"]["rows"], surface["only_in_reference"]["rows"])
        for row in rows
    }
    shared = len(declared - not_shared)
    return {
        "current_targets": len(declared),
        "shared": shared,
        "share": shared / len(declared) if declared else math.nan,
    }


def _percent_cut_at_hundredths(part: int, whole: int) -> str:
    """``part`` of ``whole`` as a percentage cut, not rounded, at hundredths,
    so a share below a minimum never reads as the minimum."""

    hundredths = part * 10_000 // whole
    return f"{hundredths // 100}.{hundredths % 100:02d}%"


def _row_differences(surface: Mapping[str, Any]) -> dict[str, int]:
    """How many target rows the two builds do not share, by reason."""

    return {
        "left_out": int(surface["left_out"]["count"]),
        "only_in_candidate": int(surface["only_in_candidate"]["count"]),
        "only_in_current": int(surface["only_in_reference"]["count"]),
    }


def current_build_comparison(
    *,
    candidate_folder: str | PathLike[str],
    current_build_folder: str | PathLike[str],
    release: str,
    tolerance: float,
    strictly_lower: bool = False,
    same_target_rows: bool = False,
    minimum_current_target_share: float = 0.0,
) -> GateResult:
    """Whether a build's loss is within ``tolerance`` of the current build's.

    Args:
        candidate_folder: The folder of the build being promoted.
        current_build_folder: The folder of the release's current build.
        release: The release's id; it names the reader of both folders.
        tolerance: How much higher than the current build's total loss the
            build's may be, as a share of it: 0.02 lets the build's loss be
            1.02 times the current build's.
        strictly_lower: Require the build's loss to be strictly below the
            bound, not at most it.
        same_target_rows: Require both builds to store the same target rows,
            with no row left out of the comparison or held by one build only.
        minimum_current_target_share: The least share of the current build's
            targets in the declared set that the build must store with the
            same value, from 0 to 1; 0 sets no minimum.

    Returns:
        The verdict, named :data:`CURRENT_BUILD_COMPARISON`. Its details name
        the release, both builds and their folders, the rule, both losses and
        their ratio, the compared rows and their share of the declared target
        set, how many of the current build's targets the build stores with the
        same value, the builds' effective sample sizes and the comparison's
        limits.

    Raises:
        ValueError: ``tolerance`` is not a finite number of zero or more, or
            ``minimum_current_target_share`` is not a number from 0 to 1.
        EvidenceAbsent: The builds share no row that can be compared, no
            compared row is in the declared target set, or the build stores
            less than ``minimum_current_target_share`` of the current build's
            targets in that set with the same value.
    """

    bound_share = _checked_tolerance(tolerance)
    minimum_share = _checked_minimum_share(minimum_current_target_share)
    reader = _reader_of(release)
    if reader is None:
        return GateResult(
            name=CURRENT_BUILD_COMPARISON,
            passed=False,
            failures=(
                f"no reader for release {release!r}: the comparison with the "
                f"current build reads only {sorted(RELEASE_READERS)}.",
            ),
            details={"release": release},
        )
    inputs = reader(candidate_folder, current_build_folder)
    try:
        scorecard = compare_stored_builds(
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
    except ValueError as error:
        if _NOTHING_COMPARABLE in str(error):
            raise EvidenceAbsent(str(error)) from error
        raise
    candidate_build = inputs.candidate.build
    current_build = inputs.reference.build
    declared = scorecard["comparison"]["blocking_subset"]
    totals = declared["totals"]
    if totals is None:
        raise EvidenceAbsent(
            f"{candidate_build} and {current_build} share comparable target rows, "
            "but none of them is in the release's declared target set."
        )
    targets_shared = {
        **_current_targets_shared(inputs.reference.targets, scorecard["surface"]),
        "minimum": minimum_share,
    }
    if minimum_share > 0 and not targets_shared["share"] >= minimum_share:
        current_count = targets_shared["current_targets"]
        if not current_count:
            raise EvidenceAbsent(
                f"The current build {current_build} stores no target in the "
                "release's declared target set, so the share of its targets "
                f"that {candidate_build} stores cannot be measured."
            )
        share = _percent_cut_at_hundredths(targets_shared["shared"], current_count)
        raise EvidenceAbsent(
            f"{candidate_build} stores {targets_shared['shared']} of the current "
            f"build {current_build}'s {current_count} targets in the release's "
            f"declared target set with the same value, a share of {share}, "
            f"below the minimum of {minimum_share * 100:g}%: too few to judge it "
            "against the current build."
        )
    candidate_loss = float(totals["weighted_loss"]["candidate"])
    current_loss = float(totals["weighted_loss"]["reference"])
    bound = current_loss * (1.0 + bound_share)
    within = candidate_loss < bound if strictly_lower else candidate_loss <= bound
    differences = _row_differences(scorecard["surface"])

    failures: list[str] = []
    if not within:
        if strictly_lower:
            times = f"{1.0 + bound_share:g} times " if bound_share else ""
            failures.append(
                f"{candidate_build}'s total capped loss on the declared target set, "
                f"{candidate_loss:.6g}, is not lower than {times}the current build "
                f"{current_build}'s, {current_loss:.6g}."
            )
        else:
            failures.append(
                f"{candidate_build}'s total capped loss on the declared target set, "
                f"{candidate_loss:.6g}, is not at most {1.0 + bound_share:g} times "
                f"the current build {current_build}'s, {current_loss:.6g} "
                f"(bound {bound:.6g})."
            )
    if same_target_rows and any(differences.values()):
        failures.append(
            f"{candidate_build} and the current build {current_build} do not store "
            f"the same target rows: {differences['left_out']} left out of the "
            f"comparison, {differences['only_in_candidate']} only in "
            f"{candidate_build}, {differences['only_in_current']} only in "
            f"{current_build}."
        )

    return GateResult(
        name=CURRENT_BUILD_COMPARISON,
        passed=not failures,
        failures=tuple(failures),
        details={
            "release": release,
            "candidate": {"build": candidate_build, "folder": str(candidate_folder)},
            "current": {"build": current_build, "folder": str(current_build_folder)},
            # The current build this comparison was made with, which promotion
            # reads to tell whether the release's current build has changed
            # since the build was verified.
            "current_build": current_build,
            "rule": {
                "rule": _RULE,
                "tolerance": bound_share,
                "bound": bound,
                "strictly_lower": bool(strictly_lower),
                "same_target_rows": bool(same_target_rows),
                "scope": _SCOPE,
            },
            "weighted_loss": {"candidate": candidate_loss, "current": current_loss},
            "loss_ratio": candidate_loss / current_loss if current_loss > 0 else None,
            "loss_cap": float(inputs.loss_cap),
            "compared_rows": int(declared["compared"]),
            "compared_share": dict(
                scorecard["comparison"]["candidate_rules"]["compared_share"][_SCOPE]
            ),
            "rows_not_shared": differences,
            "current_targets_shared": targets_shared,
            "effective_sample_size": scorecard["effective_sample_size"],
            "limits": list(scorecard["limits"]),
        },
    )
