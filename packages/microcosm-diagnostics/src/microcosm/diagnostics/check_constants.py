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

from typing import Final, Literal, get_args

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
    "SizeDependenceClassification",
]
