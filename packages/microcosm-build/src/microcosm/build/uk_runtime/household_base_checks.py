"""The UK household base's admission checks and the certifier's own checks.

Before 2.1 · 1 the UK builds refused a household base (the UK spine) they
could not build on with a ``ValueError`` from code, and the release
certifier refused a candidate it could not certify with a ``SystemExit``.
Each refusal is now an entry of ``uk/checks.json`` whose check is bound here:

* stage ``calibration.household_base``, which a build runs before its graph
  (``calibration_run.run_household_base_stage``): the household base's own
  checks passed (``uk_household_base_spine_checks``), its roster is
  geography-first (``uk_household_base_roster``), it has the national
  build's clone count and FRS years (``uk_household_base_national_shape``),
  its savings columns are the producer's layout
  (``uk_household_base_isa_income_contract``), and the area-basis exclusion
  is signed for the national build (``uk_national_area_basis_exclusion_signed``);
* stage ``national_release.final``, which the certifier runs before it checks
  its commits and reads the Ledger: the household base's geography binding
  (``uk_household_base_geography``) and package pins
  (``uk_household_base_package``), the complete reform validation
  (``uk_reform_validation_complete``), no clone index in the candidate
  (``uk_no_clone_index``) and the score receipt (``uk_score_receipt``).

Each check's failure is today's refusal message, without the ``error: `` a
command's refusal starts with. The checks read the evidence
:func:`household_base_evidence` and :func:`national_release_evidence` give
them as named artifacts; one with no evidence is ``evidence_absent``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.gates import GateResult
from microcosm.build.uk_runtime import spine_posture

__all__ = [
    "HOUSEHOLD_BASE_CHECK_ARTIFACTS",
    "HOUSEHOLD_BASE_PART",
    "HOUSEHOLD_BASE_STAGE",
    "NATIONAL_RELEASE_PART",
    "NATIONAL_RELEASE_STAGE",
    "household_base_evidence",
    "household_base_geography",
    "household_base_package",
    "household_base_spine_check_failures",
    "national_release_evidence",
    "no_clone_index",
    "reform_validation_complete",
    "require_household_base_checks_passed",
    "score_receipt",
]

#: The part and stage a build checks its household base in, before its graph.
HOUSEHOLD_BASE_PART = "calibration"
HOUSEHOLD_BASE_STAGE = "calibration.household_base"
#: The part and stage of the certifier's own checks.
NATIONAL_RELEASE_PART = "national_release"
NATIONAL_RELEASE_STAGE = "national_release.final"

#: The build roles a household base is checked for: the national build and
#: the local-area (dense) build.
_ROLES = ("national", "dense")

# The household-base stage's evidence.
_SIDECAR = "household_base_sidecar"
_SPINE_CHECK_RESULTS = "household_base_check_results"
_ROLE = "household_base_role"
_REVIEW_DATE = "household_base_review_date"
# The certifier's evidence.
_SPINE_SUPPORTS = "household_base_spine_supports"
_REFORM_VALIDATION = "reform_validation_path"
_CANDIDATE_SHA256 = "candidate_sha256"
_RELEASE_ID = "release_id"
_SCORE_RECEIPT = "score_receipt"
_REFERENCE_RECORD = "reference_record"
_EVALUATED_ON = "evaluated_on"


def household_base_evidence(
    frame: object,
    *,
    sidecar: Mapping[str, Any],
    spine_check_results: Mapping[str, Any] | None,
    role: str,
    review_date: date | None,
) -> EvidenceContext:
    """The evidence of stage ``calibration.household_base``.

    Args:
        frame: The household base's frame; only its savings declaration is
            read.
        sidecar: Its authenticated build sidecar.
        spine_check_results: Its household-base (``spine``) part file, as
            JSON reads it, authenticated against ``sidecar``
            (``calibration_run.load_household_base_check_results``); ``None``
            when the sidecar binds none, which the checks entry records as
            absent evidence.
        role: ``"national"`` or ``"dense"``: which build's roster message
            the roster check gives.
        review_date: The national build's review date, for its exclusion
            check; ``None`` for the local-area build, which doesn't run it.
    """

    if role not in _ROLES:
        raise ValueError(f"household base role must be one of {_ROLES}; got {role!r}.")
    artifacts: dict[str, object] = {_SIDECAR: sidecar, _ROLE: role}
    if spine_check_results is not None:
        artifacts[_SPINE_CHECK_RESULTS] = spine_check_results
    if review_date is not None:
        artifacts[_REVIEW_DATE] = review_date
    return EvidenceContext(frame=frame, artifacts=artifacts)  # type: ignore[arg-type]


def national_release_evidence(
    frame: object,
    *,
    sidecar: Mapping[str, Any],
    spine_supports: Mapping[str, Path | None],
    reform_validation: Path,
    candidate_sha256: str,
    release_id: str,
    score_receipt: Mapping[str, Any],
    reference_record: Mapping[str, Any],
    evaluated_on: date,
) -> EvidenceContext:
    """The evidence of stage ``national_release.final``: the candidate's
    frame and the inputs the certifier read and measured."""

    return EvidenceContext(
        frame=frame,  # type: ignore[arg-type]
        artifacts={
            _SIDECAR: sidecar,
            _SPINE_SUPPORTS: dict(spine_supports),
            _REFORM_VALIDATION: Path(reform_validation),
            _CANDIDATE_SHA256: candidate_sha256,
            _RELEASE_ID: release_id,
            _SCORE_RECEIPT: score_receipt,
            _REFERENCE_RECORD: reference_record,
            _EVALUATED_ON: evaluated_on,
        },
    )


# -- the household base's own checks ----------------------------------------------


def require_household_base_checks_passed(
    sidecar: Mapping[str, Any], spine_check_results: Mapping[str, Any]
) -> None:
    """Refuse a household base whose own checks did not pass.

    ``spine_check_results`` is the household-base (``spine``) part file its
    sidecar binds. The refusals keep the messages, and the order, of the
    report the sidecar bound before 2.1 · 1: a historical bypass, a stop, a
    release-blocking entry that did not pass, digests other than the current
    spine part's, other entries than the part's, another criticality, and an
    entry that did not pass. A part file that is not finished is refused
    too.

    Raises:
        ValueError: With the first refusal.
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import part_manifest
    from microcosm.build.uk_runtime.calibration_run import (
        uk_spine_checkpoint_gate_digests,
    )
    from microcosm.diagnostics.check_results import CheckResultsV1

    if sidecar.get("spine_gate_bypass") is not None:
        raise ValueError("Canonical spine checkpoints do not accept spine_gate_bypass.")
    try:
        CheckResultsV1.model_validate(spine_check_results)
    except ValueError as error:
        raise ValueError(
            f"input H5 spine check results are not a check results file: {error}"
        ) from error
    parts = spine_check_results["parts"]
    if len(parts) != 1 or parts[0]["part"] != "spine":
        raise ValueError("input H5 spine check results are not the spine part's.")
    (part,) = parts
    if part["stopped_at"] is not None:
        raise ValueError(
            "input H5 spine gate report blocked_at_phase must be null; "
            f"got {part['stopped_at']!r}."
        )
    if not part["finished"]:
        raise ValueError("input H5 spine check results are not a finished part.")
    outcomes = {
        row["entry"]: row for stage in part["stages"] for row in stage["outcomes"]
    }
    failing = sorted(
        f"{entry_id}:{row['status']}"
        for entry_id, row in outcomes.items()
        if row["criticality"] == "release_blocking" and row["status"] != "passed"
    )
    if failing:
        raise ValueError(
            "input H5 spine gate report has non-passing release-blocking "
            f"entries: {failing}."
        )
    recorded = sidecar.get("spine_check_digests")
    recorded = recorded if isinstance(recorded, Mapping) else {}
    current = uk_spine_checkpoint_gate_digests()
    for field, expected in current.items():
        if recorded.get(field) != expected:
            raise ValueError(
                f"Spine checkpoint gate report {field} differs from current "
                "declarations."
            )
    if part["run"]["policy_sha256"] != current["policy_sha256"]:
        raise ValueError(
            "Spine checkpoint gate report policy_sha256 differs from current "
            "declarations."
        )
    declared = {
        entry.id: entry
        for entry in part_manifest(load_country_spec("uk").gates, "spine").gates
    }
    if set(outcomes) != set(declared):
        raise ValueError(
            "Spine checkpoint gate report differs from the declared spine part."
        )
    for entry_id, entry in declared.items():
        row = outcomes[entry_id]
        if row["criticality"] != entry.criticality:
            raise ValueError(f"Spine checkpoint gate {entry_id} criticality mismatch.")
        if entry.criticality == "release_blocking" and row["status"] != "passed":
            raise ValueError(f"Spine checkpoint gate {entry_id} did not pass.")


def household_base_spine_check_failures(
    sidecar: Mapping[str, Any], spine_check_results: Mapping[str, Any]
) -> tuple[str, ...]:
    """:func:`require_household_base_checks_passed`'s refusal, as failures."""

    return _failures(require_household_base_checks_passed, sidecar, spine_check_results)


def household_base_roster(sidecar: Mapping[str, Any], *, role: str) -> tuple[str, ...]:
    """What the household base's roster lacks, in the message of the build
    that reads it: the national build's, or the local-area build's."""

    if role == "national":
        _, roster = spine_posture.national_spine_problems(sidecar)
        return (spine_posture.national_spine_refusal(roster),) if roster else ()
    return _failures(
        spine_posture.require_geography_first_spine,
        sidecar.get("stages"),
        sidecar.get("operations"),
        sidecar.get("geography"),
    )


def household_base_national_shape(sidecar: Mapping[str, Any]) -> tuple[str, ...]:
    """The national build's refusal of a household base of another clone
    count or other FRS years."""

    shape, _ = spine_posture.national_spine_problems(sidecar)
    return (spine_posture.national_spine_refusal(shape),) if shape else ()


def household_base_isa_income_contract(
    frame: object, *, label: str = "--input-h5"
) -> tuple[str, ...]:
    """The refusal of a household base whose savings columns are not the
    producer's layout."""

    from microcosm.build.uk_runtime.national_frame import (
        require_uk_producer_isa_income_contract,
    )

    return _failures(require_uk_producer_isa_income_contract, frame, label=label)


def national_area_basis_exclusion_signed(review_date: date) -> tuple[str, ...]:
    """The refusal of a national build whose area-basis exclusion is not
    signed for it on ``review_date``."""

    return _failures(spine_posture.require_national_exclusion_signed, review_date)


# -- the certifier's own checks ------------------------------------------------------


#: The lead of the geography check's refusals.
_GEOGRAPHY_LEAD = (
    "a national release certifies only a spine of one geographic clone "
    "whose geography binding is a release's (microcosm#931); "
)


def household_base_geography(
    sidecar: Mapping[str, Any], *, clone_count: int
) -> tuple[str, ...]:
    """The refusal of a household base whose areas a national release cannot
    certify.

    The household base's build sidecar must record ``clone_count`` geographic
    clones (``geographic_clone_count``, an int; a sidecar that records none
    describes one clone, as the bound checkpoint reads it) and a
    ``geography`` block that is a release's: the helper the local-area
    release check holds a dense candidate's binding to,
    :func:`~microcosm.build.uk_runtime.country_adapter.uk_spine_geography_binding_failures`,
    holds the block, with the sidecar's count beside it, to ``clone_count``.
    The refusal names each field that fails and the count, never a value.
    """

    from microcosm.build.uk_runtime import country_adapter
    from microcosm.build.uk_runtime.spine_posture import NATIONAL_CLONE_COUNT

    clones = sidecar.get("geographic_clone_count", NATIONAL_CLONE_COUNT)
    geography = sidecar.get("geography")
    if not (isinstance(geography, Mapping) and geography):
        refusal = (
            "the spine sidecar records no geography binding (a spine that "
            "runs no area draw writes none)"
        )
        if type(clones) is not int or clones != clone_count:
            refusal += f", and its geographic_clone_count is not K = {clone_count}"
        return (_GEOGRAPHY_LEAD + refusal + ".",)
    failures = country_adapter.uk_spine_geography_binding_failures(
        {**geography, "geographic_clone_count": clones},
        clone_count=clone_count,
    )
    if failures:
        return (
            _GEOGRAPHY_LEAD
            + "the spine sidecar's binding fails: "
            + "; ".join(failures)
            + ".",
        )
    return ()


def household_base_package(
    sidecar: Mapping[str, Any], spine_supports: Mapping[str, Path | None]
) -> tuple[str, ...]:
    """The refusal of a household base built from another package than the
    certifier's.

    The household base may have been built at another commit than the one
    certifying it (microcosm#931), so its sidecar is held to this checkout's
    package: its ``resource_pins`` and ``stage_artifact_pins`` must be the
    package's for the stages it ran
    (``spine_build.uk_spine_package_pin_failures``), its FRS years the
    national recipe's, and its geography block's ``definition_sha256`` must
    name the definition the three conditioned supports compose
    (``country_adapter.uk_spine_definition_failures``). ``spine_supports``
    are the household base's ``--spine-support-ew``,
    ``--spine-support-scotland`` and ``--spine-support-ni``
    (``spine_build.SPINE_SUPPORT_FLAGS``), each held to sources.yaml's
    conditioned register first. The refusal names flags, fields, stages,
    resources and artifacts, never a digest or a path.
    """

    from microcosm.build.uk_runtime.country_adapter import (
        uk_spine_definition_failures,
    )
    from microcosm.build.uk_runtime.local_doctrine import UK_NATIONAL_FRS_YEARS
    from microcosm.build.uk_runtime.spine_build import (
        SPINE_SUPPORT_FLAGS,
        registered_atomic_support_payloads,
        uk_spine_package_pin_failures,
    )

    paths = {system: spine_supports.get(system) for system in SPINE_SUPPORT_FLAGS}
    missing = [
        flag for system, flag in SPINE_SUPPORT_FLAGS.items() if paths[system] is None
    ]
    if missing:
        return (
            f"the certifier requires {', '.join(missing)}: the conditioned "
            "atomic-area supports the spine's areas were drawn on, from which it "
            "recomputes the spine's area definition (microcosm#931).",
        )
    try:
        supports = registered_atomic_support_payloads(paths, flags=SPINE_SUPPORT_FLAGS)
    except ValueError as refused:
        return (str(refused),)
    failures = [
        *(
            f"its geography binding's {failure}"
            for failure in uk_spine_definition_failures(
                sidecar.get("geography"), supports
            )
        ),
        *(f"its {failure}" for failure in uk_spine_package_pin_failures(sidecar)),
        # The national build reads its recipe's FRS years; a sidecar that
        # records none read the anchor alone (microcosm#1765).
        *(
            [
                f"its FRS years {sidecar['frs_vintages']!r} are not the national "
                f"recipe's {list(UK_NATIONAL_FRS_YEARS)}"
            ]
            if sidecar.get("frs_vintages") is not None
            and sidecar.get("frs_vintages") != list(UK_NATIONAL_FRS_YEARS)
            else []
        ),
    ]
    if failures:
        return (
            "a release certifies only a spine built from the package it is "
            "certified with (microcosm#931); the spine sidecar fails it: "
            + "; ".join(failures)
            + ".",
        )
    return ()


def reform_validation_complete(
    path: Path, *, candidate_sha256: str, release_id: str
) -> tuple[str, ...]:
    """The refusal of a reform validation that is missing, not JSON, or not
    complete for the candidate
    (``release_certification.uk_reform_validation_record``)."""

    from microcosm.build.uk_runtime.release_certification import (
        UKReleaseCertificationError,
        uk_reform_validation_record,
    )

    try:
        uk_reform_validation_record(
            path, candidate_sha256=candidate_sha256, release_id=release_id
        )
    except UKReleaseCertificationError as refused:
        return (str(refused),)
    return ()


def no_clone_index(frame: Any) -> tuple[str, ...]:
    """The refusal of a national candidate that carries a geographic clone
    index.

    The national build's export drops each entity's clone index, constant on
    the one-clone household base it builds on (microcosm#931), and the
    release checks' degenerate-surface check, which skips what the national
    export drops, would let a kept one through. The refusal names the
    columns, never a value.
    """

    from microcosm.build.uk_runtime.national_frame import (
        UK_NATIONAL_EXPORT_DROPPED_COLUMNS,
    )

    carried = [
        column
        for entity, columns in UK_NATIONAL_EXPORT_DROPPED_COLUMNS.items()
        for column in columns
        if column in frame.table(entity).columns
    ]
    if carried:
        return (
            "a national release carries no geographic clone index "
            f"(microcosm#931); the candidate carries {', '.join(carried)}.",
        )
    return ()


def score_receipt(
    receipt: Mapping[str, Any],
    *,
    candidate_sha256: str,
    reference_record: Mapping[str, Any],
    evaluated_on: date,
    reviewed_unresolvable_measures: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """The refusal of a score receipt that does not certify the candidate
    against its reference (``release_certification._verify_score_receipt``)."""

    from microcosm.build.uk_runtime.cut_reference import UKCutReference
    from microcosm.build.uk_runtime.release_certification import (
        UKReleaseCertificationError,
        _verify_score_receipt,
    )

    try:
        _verify_score_receipt(
            receipt,
            candidate_sha256=candidate_sha256,
            reference=UKCutReference.from_record(reference_record),
            reviewed_unresolvable_measures=reviewed_unresolvable_measures,
            evaluated_on=evaluated_on,
        )
    except UKReleaseCertificationError as refused:
        return (str(refused),)
    return ()


# -- bindings ----------------------------------------------------------------------


def _failures(check: Callable[..., object], *args: object, **kwargs: object):
    try:
        check(*args, **kwargs)
    except ValueError as refused:
        return (str(refused),)
    return ()


def _result(name: str, failures: Sequence[str]) -> GateResult:
    found = tuple(failures)
    return GateResult(name=name, passed=not found, failures=found)


#: The artifacts each check reads, by its name in ``uk/checks.json``; a
#: check whose artifact is missing is ``evidence_absent``.
HOUSEHOLD_BASE_CHECK_ARTIFACTS: Mapping[str, frozenset[str]] = {
    "uk_household_base_spine_checks": frozenset({_SIDECAR, _SPINE_CHECK_RESULTS}),
    "uk_household_base_roster": frozenset({_SIDECAR, _ROLE}),
    "uk_household_base_national_shape": frozenset({_SIDECAR}),
    "uk_household_base_isa_income_contract": frozenset(),
    "uk_national_area_basis_exclusion_signed": frozenset({_REVIEW_DATE}),
    "uk_household_base_geography": frozenset({_SIDECAR}),
    "uk_household_base_package": frozenset({_SIDECAR, _SPINE_SUPPORTS}),
    "uk_reform_validation_complete": frozenset(
        {_REFORM_VALIDATION, _CANDIDATE_SHA256, _RELEASE_ID}
    ),
    "uk_no_clone_index": frozenset(),
    "uk_score_receipt": frozenset(
        {_SCORE_RECEIPT, _CANDIDATE_SHA256, _REFERENCE_RECORD, _EVALUATED_ON}
    ),
}


# -- the checks' evaluators, which ``battery_bindings.UK_CHECK_BINDINGS`` binds --


def evaluate_household_base_spine_checks(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result(
        "uk_household_base_spine_checks",
        household_base_spine_check_failures(
            context.artifacts[_SIDECAR], context.artifacts[_SPINE_CHECK_RESULTS]
        ),
    )


def evaluate_household_base_roster(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result(
        "uk_household_base_roster",
        household_base_roster(
            context.artifacts[_SIDECAR], role=str(context.artifacts[_ROLE])
        ),
    )


def evaluate_household_base_national_shape(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result(
        "uk_household_base_national_shape",
        household_base_national_shape(context.artifacts[_SIDECAR]),
    )


def evaluate_household_base_isa_income_contract(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result(
        "uk_household_base_isa_income_contract",
        household_base_isa_income_contract(context.frame),
    )


def evaluate_national_area_basis_exclusion_signed(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result(
        "uk_national_area_basis_exclusion_signed",
        national_area_basis_exclusion_signed(context.artifacts[_REVIEW_DATE]),
    )


def evaluate_household_base_geography(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result(
        "uk_household_base_geography",
        household_base_geography(
            context.artifacts[_SIDECAR], clone_count=int(parameters["clone_count"])
        ),
    )


def evaluate_household_base_package(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result(
        "uk_household_base_package",
        household_base_package(
            context.artifacts[_SIDECAR], context.artifacts[_SPINE_SUPPORTS]
        ),
    )


def evaluate_reform_validation_complete(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result(
        "uk_reform_validation_complete",
        reform_validation_complete(
            context.artifacts[_REFORM_VALIDATION],
            candidate_sha256=str(context.artifacts[_CANDIDATE_SHA256]),
            release_id=str(context.artifacts[_RELEASE_ID]),
        ),
    )


def evaluate_no_clone_index(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result("uk_no_clone_index", no_clone_index(context.frame))


def evaluate_score_receipt(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> GateResult:
    return _result(
        "uk_score_receipt",
        score_receipt(
            context.artifacts[_SCORE_RECEIPT],
            candidate_sha256=str(context.artifacts[_CANDIDATE_SHA256]),
            reference_record=context.artifacts[_REFERENCE_RECORD],
            evaluated_on=context.artifacts[_EVALUATED_ON],
        ),
    )
