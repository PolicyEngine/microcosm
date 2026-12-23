"""The UK local-area release candidate's data checks, as check functions.

``tools/preflight_uk_local_release_candidate.py --candidate-dir`` decides
these on a finished build's ``rowwise_candidate_manifest.json`` through the
``local_release`` part of ``uk/checks.json`` (stage ``local_release.final``),
whose entries name them. Each function returns the failures the preflight
wrote in code before, with the same messages, and reads only the candidate
manifest (the evidence artifact :data:`CANDIDATE_MANIFEST`) and its entry's
parameters, which hold the ruled values the preflight restated: the check
file records the ruling, so the candidate is checked against it rather than
against the code that ran the build. The measure-exclusion check also reads
the date it is evaluated on (:data:`EVALUATED_ON`).

The release candidate's household-base geography is the same check the
national release runs, ``uk_household_base_geography``, at the local-area
release's clone count (entry ``uk_local_household_base_geography``): it reads
the binding the manifest records as ``geography.assignment``, which
:func:`candidate_evidence` hands it in a household-base sidecar's form.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from microcosm.data.contract import _check_uk_measure_exclusions

from ..gates import GateResult

__all__ = [
    "CANDIDATE_MANIFEST",
    "EVALUATED_ON",
    "candidate_evidence",
    "local_census_uprating",
    "local_doctrine",
    "local_holdout_record",
    "local_measure_exclusions_in_force",
    "local_measure_resolution",
    "local_size_doctrine",
]

#: The evidence artifact every check here reads: the parsed
#: ``rowwise_candidate_manifest.json`` of the build.
CANDIDATE_MANIFEST = "uk_local_candidate_manifest"
#: The evidence artifact the measure-exclusion check reads: the
#: :class:`datetime.date` the exclusions must be in force on.
EVALUATED_ON = "uk_local_exclusions_evaluated_on"


def candidate_evidence(
    manifest: Mapping[str, Any], *, evaluated_on: date
) -> dict[str, object]:
    """The evidence artifacts of stage ``local_release.final``: the candidate
    manifest, the date the measure exclusions must be in force on, and the
    household base's geography binding the manifest records as
    ``geography.assignment``, in the form of a household-base sidecar
    (``geography``, and ``geographic_clone_count`` when the binding records
    one) for the geography check
    (``household_base_checks.household_base_geography``; 2.1 · 2)."""

    from .household_base_checks import HOUSEHOLD_BASE_SIDECAR

    geography = manifest.get("geography")
    assignment = geography.get("assignment") if isinstance(geography, Mapping) else None
    household_base: dict[str, object] = {"geography": assignment}
    if isinstance(assignment, Mapping) and "geographic_clone_count" in assignment:
        household_base["geographic_clone_count"] = assignment["geographic_clone_count"]
    return {
        CANDIDATE_MANIFEST: manifest,
        EVALUATED_ON: evaluated_on,
        HOUSEHOLD_BASE_SIDECAR: household_base,
    }


def plain_json(value: object) -> object:
    """``value`` with the check file's frozen containers made plain again.

    The loader freezes an entry's parameters (mappings become read-only
    mappings and lists tuples), while the manifest holds JSON lists and
    dicts; comparing and naming them needs the JSON shapes.
    """

    if isinstance(value, Mapping):
        return {key: plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_json(item) for item in value]
    return value


def _result(name: str, failures: Sequence[str]) -> GateResult:
    return GateResult(name=name, passed=not failures, failures=tuple(failures))


def local_doctrine(
    manifest: Mapping[str, Any],
    *,
    max_weight_ratio: float,
    target_weight_rule: str,
    solve_epochs: int,
    clone_count: int,
    frs_vintages: Sequence[str],
) -> GateResult:
    """The build ran the ruled local solve doctrine and run parameters, with
    no selection L2 penalty."""

    parameters = manifest.get("parameters", {})
    doctrine = parameters.get("doctrine", {})
    expected = {
        "max_weight_ratio": max_weight_ratio,
        "target_weight_rule": target_weight_rule,
        "solve_epochs": solve_epochs,
        "clone_count": clone_count,
        "frs_vintages": plain_json(frs_vintages),
    }
    failures = [
        f"doctrine.{key} = {doctrine.get(key)!r}, expected {value!r}."
        for key, value in expected.items()
        if doctrine.get(key) != value
    ]
    if (
        parameters.get("epochs") != solve_epochs
        or parameters.get("n_clones") != clone_count
    ):
        failures.append(
            f"run parameters epochs={parameters.get('epochs')} "
            f"n_clones={parameters.get('n_clones')} are not the doctrine's "
            f"{solve_epochs} / {clone_count}."
        )
    if parameters.get("selection_l2") is not None:
        failures.append("a selection L2 penalty was applied (candidate-only).")
    return _result("uk_local_doctrine", failures)


def local_size_doctrine(
    manifest: Mapping[str, Any],
    *,
    dataset_households: int,
    selection_pi_hi: float,
    baseline_pi_floor: float,
    refit_l2: Mapping[str, object],
    selection_search_bracket: Mapping[str, float],
) -> GateResult:
    """A sized run carries the size doctrine; an unsized one, no refit L2.

    The local size doctrine (microcosm#1124, ruling of 2026-10-13, as amended
    for microcosm#1301): a sized release candidate ships ``dataset_households``
    households, drawn and refit under these settings, with no selection L2
    penalty (:func:`local_doctrine` refuses one for every run), selected by a
    size search over ``selection_search_bracket``.
    """

    parameters = manifest.get("parameters", {})
    requested = parameters.get("dataset_households")
    if requested is None:
        if parameters.get("refit_l2") is not None:
            return _result(
                "uk_local_size_doctrine",
                ["a refit L2 penalty was applied without a size request."],
            )
        return _result("uk_local_size_doctrine", [])
    size_doctrine = {
        "dataset_households": dataset_households,
        "selection_pi_hi": selection_pi_hi,
        "baseline_pi_floor": baseline_pi_floor,
    }
    refit_doctrine = plain_json(refit_l2)
    bracket = plain_json(selection_search_bracket)
    failures = [
        f"parameters.{key} = {parameters.get(key)!r}, expected the size "
        f"doctrine's {value!r}."
        for key, value in size_doctrine.items()
        if parameters.get(key) != value
    ]
    if parameters.get("refit_l2") != refit_doctrine:
        failures.append(
            f"parameters.refit_l2 = {parameters.get('refit_l2')!r}, expected the "
            f"size doctrine's {refit_doctrine!r}."
        )
    if parameters.get("resume_size_checkpoint") is not None:
        failures.append(
            "the selection was resumed from a size checkpoint; a release draws its own."
        )
    size = manifest.get("solve", {}).get("dataset_size")
    if not isinstance(size, dict):
        failures.append("solve.dataset_size is missing from a sized run.")
    elif not (
        size.get("requested_households") == size.get("realized_households") == requested
    ):
        failures.append(
            "solve.dataset_size requested "
            f"{size.get('requested_households')!r} / realized "
            f"{size.get('realized_households')!r}, expected {requested!r}."
        )
    if isinstance(size, dict) and size.get("selection_search_bracket") != bracket:
        failures.append(
            "solve.dataset_size.selection_search_bracket = "
            f"{size.get('selection_search_bracket')!r}, expected the size "
            f"doctrine's {bracket!r}."
        )
    if manifest.get("release_posture", {}).get("size_doctrine") is not True:
        failures.append("release_posture.size_doctrine is not true.")
    return _result("uk_local_size_doctrine", failures)


def local_measure_resolution(manifest: Mapping[str, Any]) -> GateResult:
    """The engine population is exact, and no target-weight rule was overridden.

    One block per clone stands for the pool when the build recorded it exact
    (``rowwise_cli.release_verdict``): every block scaled to the pool's mass
    and corrected to its share denominator, with a clean guard, so the
    measures equal one engine over the pool to float32 rounding (exact_basis
    pool_share_injection_with_population_guard, microcosm#931). The build
    decides exact once its blocks ran, and nothing else stands in for it. The
    run's n_clones is its spine's K, which the build takes from the spine it
    binds and holds its engine blocks to (one or K), so one block per clone is
    4 blocks there (microcosm#931, microcosm#1765). The check does not require
    exact_basis, so a receipt from before the correction, when exact meant
    identical copies, passes too; whether it should is open for Max's review.
    """

    parameters = manifest.get("parameters", {})
    solve = manifest.get("solve", {})
    resolution = solve.get("measure_resolution", {})
    blocks = resolution.get("blocks")
    representation = resolution.get("engine_population_representation") or {}
    per_clone_exact = (
        type(blocks) is int
        and blocks > 1
        and blocks == parameters.get("n_clones")
        and representation.get("blocks") == blocks
        and representation.get("mode") == "block_weights_scaled_to_pool"
        and representation.get("exact") is True
    )
    failures: list[str] = []
    if blocks != 1 and not per_clone_exact:
        failures.append(
            f"engine resolved in {blocks} blocks without an exact pool "
            "representation; release posture is one block, or one block per "
            "clone recorded exact."
        )
    if solve.get("target_weight_rule_override"):
        failures.append("a target-weight-rule override was applied.")
    return _result("uk_local_measure_resolution", failures)


def local_holdout_record(manifest: Mapping[str, Any], *, folds: int) -> GateResult:
    """The rotated holdout record agrees with its request (microcosm#1301).

    The rotated holdout is an opt-in diagnostic. A run that did not request
    it records the skip marker and claims no out-of-sample fit; a run that did
    must carry ``folds`` measured folds and a finite mean.
    """

    parameters = manifest.get("parameters", {})
    return _result(
        "uk_local_holdout_record", _holdout_failures(manifest, parameters, folds)
    )


def _holdout_failures(
    manifest: Mapping[str, Any], parameters: Mapping[str, Any], folds: int
) -> list[str]:
    holdout = (manifest.get("fit") or {}).get("rotated_holdout")
    if not isinstance(holdout, dict):
        return ["fit.rotated_holdout is missing: neither measured nor skipped."]
    requested_skip = parameters.get("skip_holdout")
    if requested_skip not in (True, False):
        return [
            f"parameters.skip_holdout = {requested_skip!r}; the run must record "
            "whether the holdout was requested."
        ]
    if holdout.get("skipped") is True:
        if requested_skip is not True:
            return [
                "the rotated holdout was requested (--rotated-holdout) but the "
                "run recorded it as skipped."
            ]
        return []
    if requested_skip is True:
        return [
            "the rotated holdout was not requested but the run recorded a "
            "measured holdout."
        ]
    mean = holdout.get("mean_holdout_loss")
    if (
        holdout.get("n_folds") != folds
        or isinstance(mean, bool)
        or not isinstance(mean, (int, float))
        or not math.isfinite(mean)
    ):
        return [
            f"rotated holdout is not measured with {folds} folds and a finite mean."
        ]
    return []


def local_census_uprating(
    manifest: Mapping[str, Any], *, grains: Sequence[str]
) -> GateResult:
    """The A15 census household uprating and the A17 tenure uprating were
    applied, at a positive finite factor for each of ``grains``, and each
    cell count closes over its hold receipt."""

    failures: list[str] = []
    uprating = manifest.get("census_household_uprating", {})
    if uprating.get("applied") is not True:
        failures.append("A15 census household uprating not applied.")
    recorded = uprating.get("grains")
    if not isinstance(recorded, dict):
        failures.append("A15 census household uprating grains are missing.")
    else:
        for grain in grains:
            factor = (recorded.get(grain) or {}).get("factor")
            if (
                not isinstance(factor, (int, float))
                or isinstance(factor, bool)
                or not math.isfinite(factor)
                or factor <= 0
            ):
                failures.append(
                    "A15 census household uprating "
                    f"grains.{grain}.factor is not positive and finite."
                )
    for label, cells in (
        ("A15 household", uprating.get("household_cells", {})),
        ("A17 tenure", uprating.get("tenure_cells", {})),
    ):
        if (
            cells.get("applied") is not True
            or not isinstance(cells.get("cells"), int)
            or cells.get("cells", 0) <= 0
        ):
            failures.append(f"{label}-cell uprating not applied or unmeasured.")
        holds = cells.get("holds")
        if not isinstance(holds, list) or not holds:
            failures.append(f"{label}-cell hold receipt is missing.")
            continue
        for key, field in (
            ("cells", "applied"),
            ("attempted_cells", "attempted"),
            ("eligible_cells", "eligible"),
            ("skipped_cells", "skipped"),
        ):
            if cells.get(key) != sum(hold.get(field) is True for hold in holds):
                failures.append(f"{label}-cell {key} does not close over its holds.")
        if cells.get("total_cells") != len(holds):
            failures.append(f"{label}-cell total_cells does not close over its holds.")
        if any(
            hold.get("attempted") is True and hold.get("applied") is not True
            for hold in holds
        ):
            failures.append(
                f"{label} contains skipped attempted holds; "
                "review vintage/reason evidence."
            )
    return _result("uk_local_census_uprating", failures)


def local_measure_exclusions_in_force(
    manifest: Mapping[str, Any], *, evaluated_on: date
) -> GateResult:
    """Every measure exclusion the build applied is a time-limited approval in
    force on ``evaluated_on``, as the release contract requires."""

    failures: list[str] = []
    _check_uk_measure_exclusions(
        manifest.get("measure_exclusions") or {}, failures, today=evaluated_on
    )
    return _result("uk_local_measure_exclusions_in_force", failures)
