"""The values Microcosm's checks are recorded in, defined once.

The check runner (``microcosm.build.gate_battery``), the check file parser
(``microcosm.build.country_spec``), the release contract
(``microcosm.data.contract``), the UK Orrery gate summary
(``microcosm.build.uk_runtime.orrery_contract``) and the check results and
verification report models (:mod:`microcosm.diagnostics.check_results`,
:mod:`microcosm.diagnostics.verification_report`) read the ones they use from
here. Both ``microcosm-build`` and ``microcosm-data`` depend on this package, so
this is the lowest package every reader shares (``docs/shared-constants.md``).
Import them; do not keep a copy.

Each set of values is a :class:`typing.Literal` type, which the models use as
a field type, and a tuple derived from it, in the order below. A frozenset of
each sits beside the tuple, for membership tests and set operations.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, get_args

if TYPE_CHECKING:
    from microcosm.diagnostics.check_results import PartResultV1

#: An entry's outcome: its check passed or failed; it does not apply on the run
#: (``not_applicable``); the evidence it reads is missing (``evidence_absent``);
#: or an earlier stop kept it from running (``unreached``).
CheckOutcomeStatus = Literal[
    "passed", "failed", "not_applicable", "evidence_absent", "unreached"
]
CHECK_OUTCOME_STATUSES: Final[tuple[CheckOutcomeStatus, ...]] = get_args(
    CheckOutcomeStatus
)
CHECK_OUTCOME_STATUS_SET: Final[frozenset[str]] = frozenset(CHECK_OUTCOME_STATUSES)

#: A stage's result: decided, as ``passed`` or ``failed``; not decided because
#: the run stopped before it (``unreached``); or recorded and waiting for a
#: later stage's call to decide it (``pending``).
CheckStageStatus = Literal["passed", "failed", "unreached", "pending"]
CHECK_STAGE_STATUSES: Final[tuple[CheckStageStatus, ...]] = get_args(CheckStageStatus)
CHECK_STAGE_STATUS_SET: Final[frozenset[str]] = frozenset(CHECK_STAGE_STATUSES)

#: Whether a failed entry can stop a build (``release_blocking``) or is only
#: recorded (``diagnostic``).
CheckCriticality = Literal["release_blocking", "diagnostic"]
CHECK_CRITICALITIES: Final[tuple[CheckCriticality, ...]] = get_args(CheckCriticality)
CHECK_CRITICALITY_SET: Final[frozenset[str]] = frozenset(CHECK_CRITICALITIES)

#: Why an entry's result can differ on a build with fewer households: it
#: depends on the number of households (``size_dependent``), or it may, because
#: the code does not record the full-size value that decides it (``unclear``).
SizeDependenceClassification = Literal["size_dependent", "unclear"]
SIZE_DEPENDENCE_CLASSIFICATIONS: Final[tuple[SizeDependenceClassification, ...]] = (
    get_args(SizeDependenceClassification)
)
SIZE_DEPENDENCE_CLASSIFICATION_SET: Final[frozenset[str]] = frozenset(
    SIZE_DEPENDENCE_CLASSIFICATIONS
)

#: How a group's checks ran, from the strictest mode to the least strict: a
#: blocking failure stops the build (``enforce``); the checks run and are
#: recorded, and nothing stops (``report``); or no check ran (``skip``).
CheckGroupMode = Literal["enforce", "report", "skip"]
CHECK_GROUP_MODES: Final[tuple[CheckGroupMode, ...]] = get_args(CheckGroupMode)
CHECK_GROUP_MODE_SET: Final[frozenset[str]] = frozenset(CHECK_GROUP_MODES)


def least_strict_check_group_mode(modes: Iterable[str]) -> CheckGroupMode:
    """The least strict of ``modes``: the one that comes last in
    :data:`CHECK_GROUP_MODES`, strictest first.

    A verification report's group runs in this mode of its parts' modes:
    ``skip`` when any part's checks were skipped, otherwise ``report`` when any
    ran in ``report``, otherwise ``enforce``. The caller chooses which parts'
    modes to pass.

    Raises:
        ValueError: ``modes`` is empty, or holds a value that is not a mode.
    """

    given = list(modes)
    if not given:
        raise ValueError("no mode given: a group's mode is its parts' modes.")
    unknown = [mode for mode in given if mode not in CHECK_GROUP_MODE_SET]
    if unknown:
        raise ValueError(
            f"{unknown[0]!r} is not a check group mode "
            f"(one of {', '.join(CHECK_GROUP_MODES)})."
        )
    return next(mode for mode in reversed(CHECK_GROUP_MODES) if mode in given)


#: The part whose run decides whether each release's build is a release
#: candidate: for the US and UK national releases the part certification
#: runs, for the two local-area releases the local-area build's own part, for
#: Belgium's two national releases the part their assembly runs, and for a
#: source enrichment of either kind (``release_type`` ``source_enrichment``)
#: the part its tool runs. Keyed by the release and the release manifest's
#: ``release_type``; a key whose ``release_type`` is ``None`` holds for every
#: ``release_type`` the release has no key of its own for
#: (:func:`release_candidacy_part`). The release ids and part names copy the
#: build package's check files; a test of the build package holds them equal.
RELEASE_CANDIDACY_PARTS: Final[Mapping[tuple[str, str | None], str]] = MappingProxyType(
    {
        ("microcosm-us-2024-national", None): "national_release",
        ("microcosm-us-2024-national", "source_enrichment"): "source_enrichment",
        (
            "microcosm-us-2024-receipt-donor",
            "source_enrichment",
        ): "source_enrichment",
        ("microcosm-us-2024-local", None): "local",
        ("microcosm-uk-2024-25-national", None): "national_release",
        ("microcosm-uk-2024-25-dense", None): "local",
        ("microcosm-be-2025-national", None): "national_release",
        ("microcosm-be-2026-national", None): "national_release",
    }
)


def release_candidacy_part(release: str, release_type: str | None = None) -> str | None:
    """The part that decides whether a build of ``release`` whose release
    manifest declares ``release_type`` is a release candidate
    (:data:`RELEASE_CANDIDACY_PARTS`): the pair's own key, else the
    release's key for every ``release_type``; ``None`` when it has none."""

    deciding = RELEASE_CANDIDACY_PARTS.get((release, release_type))
    if deciding is None:
        deciding = RELEASE_CANDIDACY_PARTS.get((release, None))
    return deciding


def report_release_candidate(
    release: str, parts: Iterable[PartResultV1], *, release_type: str | None = None
) -> bool:
    """A verification report's ``release_candidate``: whether the deciding
    part of ``release``'s builds of ``release_type``
    (:func:`release_candidacy_part`) is among ``parts`` and ran as a release
    candidate, with no part of the build reduced.

    Parts that never run as a release candidate, such as the US national
    build's ``pool`` or the UK national build's ``calibration``, don't decide
    it. Without the deciding part it is false.

    Raises:
        ValueError: ``release`` has no deciding part for ``release_type``, as
            the US evidence release has none.
    """

    deciding = release_candidacy_part(release, release_type)
    if deciding is None:
        having = sorted({name for name, _ in RELEASE_CANDIDACY_PARTS})
        raise ValueError(
            f"release {release!r} has no part that decides release candidacy "
            f"for release_type {release_type!r} (the releases that have one: "
            f"{', '.join(having)})."
        )
    held = list(parts)
    if any(part.run.reduced_build is not None for part in held):
        return False
    return any(
        part.part == deciding and part.run.release_candidate is True for part in held
    )


#: Detail keys only the runner writes on a failed result, when the check could
#: not measure or its measurement cannot be attested: the check raised
#: (``evaluation_error``), returned something other than a result
#: (``returned_type``) or a result under another check's name
#: (``returned_gate``), or its evidence could not be attested
#: (``evidence_error``). A failure that carries one is not a failure the check
#: measured, so neither a waiver nor a reduced build excuses it.
CHECK_FAIL_CLOSED_DETAIL_KEYS: Final[tuple[str, ...]] = (
    "evaluation_error",
    "evidence_error",
    "returned_type",
    "returned_gate",
)
CHECK_FAIL_CLOSED_DETAIL_KEY_SET: Final[frozenset[str]] = frozenset(
    CHECK_FAIL_CLOSED_DETAIL_KEYS
)

__all__ = [
    "CHECK_CRITICALITIES",
    "CHECK_CRITICALITY_SET",
    "CHECK_FAIL_CLOSED_DETAIL_KEYS",
    "CHECK_FAIL_CLOSED_DETAIL_KEY_SET",
    "CHECK_GROUP_MODES",
    "CHECK_GROUP_MODE_SET",
    "CHECK_OUTCOME_STATUSES",
    "CHECK_OUTCOME_STATUS_SET",
    "CHECK_STAGE_STATUSES",
    "CHECK_STAGE_STATUS_SET",
    "SIZE_DEPENDENCE_CLASSIFICATIONS",
    "SIZE_DEPENDENCE_CLASSIFICATION_SET",
    "CheckCriticality",
    "CheckGroupMode",
    "CheckOutcomeStatus",
    "CheckStageStatus",
    "RELEASE_CANDIDACY_PARTS",
    "SizeDependenceClassification",
    "least_strict_check_group_mode",
    "release_candidacy_part",
    "report_release_candidate",
]
