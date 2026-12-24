"""Typed model of ``check_results.json``, schema 1.

A build's check results: for each part of the country's ``checks.json`` that
the build ran (for example the US ``base``, ``pool`` and ``national`` parts),
the check file and run settings the part ran with, and each stage's status and
entry outcomes. A tool writes the parts it runs; the build's file holds all of
them.

The models check every field and the rules that tie fields together (see each
validator). They don't read the check file, so they can't check that the parts,
stages and entries are the file's or in its order.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Annotated, Final, Literal

from pydantic import Field, JsonValue, model_validator

from microcosm.diagnostics.check_constants import (
    CHECK_FAIL_CLOSED_DETAIL_KEY_SET,
    CheckCriticality,
    CheckGroupMode,
    CheckOutcomeStatus,
    CheckStageStatus,
    SizeDependenceClassification,
)
from microcosm.diagnostics.schema import DiagnosticsModel, NonBlankText, PositiveInt

CHECK_RESULTS_SCHEMA_VERSION: Final[Literal[1]] = 1
CHECK_RESULTS_KIND: Final[Literal["microcosm_check_results"]] = (
    "microcosm_check_results"
)

#: A lowercase hexadecimal SHA-256 digest.
Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
SampleFraction = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
HouseholdCap = Annotated[int, Field(ge=1)]

#: Outcome statuses that carry no result: the check did not evaluate.
_UNEVALUATED_STATUSES: Final = frozenset(
    {"not_applicable", "evidence_absent", "unreached"}
)
#: Outcome statuses that need a reason: why the check does not apply, or which
#: evidence is missing.
_REASONED_STATUSES: Final = frozenset({"not_applicable", "evidence_absent"})
#: Outcome statuses that can block a build.
_BLOCKABLE_STATUSES: Final = frozenset({"failed", "evidence_absent"})


def repeated_values(values: Iterable[str]) -> list[str]:
    """The values that occur more than once, sorted."""

    return sorted(value for value, count in Counter(values).items() if count > 1)


def _carries_fail_closed_keys(details: dict[str, JsonValue]) -> bool:
    return not CHECK_FAIL_CLOSED_DETAIL_KEY_SET.isdisjoint(details)


class ReducedBuildV1(DiagnosticsModel):
    """How a run was reduced: a sample of households, a cap, or both.

    The JSON form of ``microcosm.build.gate_battery.ReducedBuild``
    (``to_payload()``), which always holds both keys.
    """

    sample_fraction: SampleFraction | None
    household_cap: HouseholdCap | None

    @model_validator(mode="after")
    def states_a_reduction(self) -> ReducedBuildV1:
        if self.sample_fraction is None and self.household_cap is None:
            raise ValueError(
                "a reduced build states a sample_fraction, a household_cap or both"
            )
        return self


class ReducedBuildRecordV1(DiagnosticsModel):
    """Why a reduced build let an entry's measured failure through.

    The JSON form of the entry's ``microcosm.build.country_spec.SizeDependence``
    (``to_payload()``), as ``microcosm.build.gate_battery.reduced_build_record``
    returns it.
    """

    classification: SizeDependenceClassification
    reason: NonBlankText


class ChecksFileV1(DiagnosticsModel):
    """The check file a part ran: ``path`` from the repository root, the SHA-256
    of the file's bytes, and the file's ``version``."""

    path: NonBlankText
    sha256: Sha256Hex
    version: PositiveInt


class PartRunV1(DiagnosticsModel):
    """The settings a part ran with.

    ``mode`` says how the part's checks ran: ``enforce``, where a blocking
    outcome stops the build; ``report``, where the run keeps going past blocking
    outcomes and records no stop (a dry run or an evidence build); or ``skip``,
    where no check ran. ``conditions`` gives each condition the part's entries
    apply under its value on the run; ``waivers`` each waived entry's options
    that waive it. ``policy_sha256`` is the runner's digest of the part's
    entries' run policy.
    """

    release_candidate: bool
    reduced_build: ReducedBuildV1 | None
    synthetic_smoke: bool
    mode: CheckGroupMode
    conditions: dict[NonBlankText, bool]
    waivers: dict[NonBlankText, Annotated[list[NonBlankText], Field(min_length=1)]]
    policy_sha256: Sha256Hex

    @model_validator(mode="after")
    def release_candidate_is_full_size_and_real(self) -> PartRunV1:
        if self.release_candidate and self.synthetic_smoke:
            raise ValueError("a synthetic smoke build cannot be a release candidate")
        if self.release_candidate and self.reduced_build is not None:
            raise ValueError("a reduced build cannot be a release candidate")
        return self


class EntryOutcomeV1(DiagnosticsModel):
    """One entry's outcome.

    ``blocking`` says whether the outcome stops the build under the part's run
    settings, or would stop it, on a ``pending`` stage or a part in ``report``
    mode. ``waived`` says a waiver excused a failure the check measured, and
    ``reduced_build_record`` that a reduced build let it through because the
    entry depends on the number of households. ``failures`` and ``details`` are
    the check's result, empty when it did not evaluate.
    """

    entry: NonBlankText
    check: NonBlankText
    criticality: CheckCriticality
    status: CheckOutcomeStatus
    blocking: bool
    waived: bool
    reduced_build_record: ReducedBuildRecordV1 | None
    reason: NonBlankText | None
    failures: list[str]
    details: dict[str, JsonValue]
    evidence_sha256: Sha256Hex | None

    @model_validator(mode="after")
    def result_matches_status(self) -> EntryOutcomeV1:
        if self.status in _REASONED_STATUSES and self.reason is None:
            raise ValueError(
                f"entry {self.entry!r}: a {self.status} outcome needs a reason"
            )
        if self.status in _UNEVALUATED_STATUSES and (self.failures or self.details):
            raise ValueError(
                f"entry {self.entry!r}: a {self.status} outcome has no failures "
                "and no details, because its check did not evaluate"
            )
        if self.status == "passed" and self.failures:
            raise ValueError(f"entry {self.entry!r}: a passed outcome has no failures")
        if self.status == "failed" and not self.failures:
            raise ValueError(
                f"entry {self.entry!r}: a failed outcome names at least one failure"
            )
        return self

    @model_validator(mode="after")
    def blocks_only_a_release_blocking_failure(self) -> EntryOutcomeV1:
        if self.blocking and (
            self.criticality != "release_blocking"
            or self.status not in _BLOCKABLE_STATUSES
        ):
            raise ValueError(
                f"entry {self.entry!r}: only a release_blocking outcome that "
                "failed or whose evidence is absent can block"
            )
        return self

    @model_validator(mode="after")
    def excuses_only_a_measured_failure(self) -> EntryOutcomeV1:
        excuses = [
            name
            for name, excused in (
                ("waived", self.waived),
                ("reduced_build_record", self.reduced_build_record is not None),
            )
            if excused
        ]
        if not excuses:
            return self
        if (
            self.status != "failed"
            or self.blocking
            or _carries_fail_closed_keys(self.details)
        ):
            raise ValueError(
                f"entry {self.entry!r}: {' and '.join(excuses)} excuse only a "
                "failure the check measured: status failed, not blocking, and "
                "no fail-closed detail key"
            )
        return self


class StageResultV1(DiagnosticsModel):
    """One stage's status and its entries' outcomes.

    ``decided_at`` names the later stage whose call decided this stage or, on a
    ``pending`` stage, will decide it; it is null when the stage's own call, or
    the end of the run, decided it, and on an ``unreached`` stage.
    """

    stage: NonBlankText
    status: CheckStageStatus
    decided_at: NonBlankText | None
    outcomes: list[EntryOutcomeV1]

    @model_validator(mode="after")
    def status_matches_outcomes(self) -> StageResultV1:
        blocking = [outcome.entry for outcome in self.outcomes if outcome.blocking]
        if self.status == "pending" and self.decided_at is None:
            raise ValueError(
                f"stage {self.stage!r}: a pending stage names the stage that "
                "will decide it in decided_at"
            )
        if self.status == "unreached":
            if self.decided_at is not None:
                raise ValueError(
                    f"stage {self.stage!r}: no call decided an unreached stage, "
                    "so its decided_at is null"
                )
            evaluated = [
                outcome.entry
                for outcome in self.outcomes
                if outcome.status not in _UNEVALUATED_STATUSES
            ]
            if evaluated:
                raise ValueError(
                    f"stage {self.stage!r}: an unreached stage holds only "
                    "unreached, evidence_absent and not_applicable outcomes, "
                    f"not those of {evaluated}"
                )
        if self.status == "failed" and not blocking:
            raise ValueError(
                f"stage {self.stage!r}: a failed stage has at least one blocking "
                "outcome"
            )
        if self.status == "passed" and blocking:
            raise ValueError(
                f"stage {self.stage!r}: a passed stage has no blocking outcome, "
                f"but {blocking} block"
            )
        return self


class PartResultV1(DiagnosticsModel):
    """One part's check file, run settings and stages.

    ``finished`` is false in the file a process saves for the part's later
    processes, which still have stages to run or to decide. Such a file has no
    stages when that process ran none, and neither has a part whose mode is
    ``skip``. ``stopped_at`` names the stage whose decision stopped the run, or
    is null when the run did not stop.
    """

    part: NonBlankText
    checks_file: ChecksFileV1
    run: PartRunV1
    finished: bool
    stopped_at: NonBlankText | None
    stages: list[StageResultV1]

    @model_validator(mode="after")
    def stages_and_entries_are_unique(self) -> PartResultV1:
        stages = repeated_values(stage.stage for stage in self.stages)
        if stages:
            raise ValueError(f"part {self.part!r}: stages {stages} are repeated")
        entries = repeated_values(
            outcome.entry for stage in self.stages for outcome in stage.outcomes
        )
        if entries:
            raise ValueError(f"part {self.part!r}: entries {entries} are repeated")
        return self

    @model_validator(mode="after")
    def skipped_part_ran_nothing(self) -> PartResultV1:
        if self.run.mode != "skip":
            return self
        if not self.finished or self.stages or self.stopped_at is not None:
            raise ValueError(
                f"part {self.part!r}: a skipped part ran no check, so it is "
                "finished, has no stages and did not stop"
            )
        return self

    @model_validator(mode="after")
    def finished_part_is_decided(self) -> PartResultV1:
        if not self.finished or self.run.mode == "skip":
            return self
        if not self.stages:
            raise ValueError(
                f"part {self.part!r}: a finished part has at least one stage, "
                "unless its mode is skip"
            )
        pending = [stage.stage for stage in self.stages if stage.status == "pending"]
        if pending:
            raise ValueError(
                f"part {self.part!r}: a finished part has no pending stage, but "
                f"{pending} are pending"
            )
        return self

    @model_validator(mode="after")
    def stop_names_a_failed_decision(self) -> PartResultV1:
        if self.stopped_at is None:
            return self
        failed = [stage for stage in self.stages if stage.status == "failed"]
        deciders = {stage.stage for stage in failed} | {
            stage.decided_at for stage in failed if stage.decided_at is not None
        }
        if self.stopped_at not in deciders:
            raise ValueError(
                f"part {self.part!r}: stopped_at {self.stopped_at!r} names neither "
                "a failed stage nor the stage whose call decided one"
            )
        if not (self.run.mode == "enforce" and self.finished):
            raise ValueError(
                f"part {self.part!r}: only a run in enforce mode stops, and a "
                "stopped part is finished"
            )
        return self

    @model_validator(mode="after")
    def unreached_entries_follow_a_stop(self) -> PartResultV1:
        unreached = [
            stage.stage
            for stage in self.stages
            if stage.status == "unreached"
            or any(outcome.status == "unreached" for outcome in stage.outcomes)
        ]
        if unreached and self.stopped_at is None:
            raise ValueError(
                f"part {self.part!r}: stages {unreached} hold unreached entries, "
                "but stopped_at is null: only a stop leaves an entry unreached"
            )
        return self

    @model_validator(mode="after")
    def waived_outcomes_name_run_waivers(self) -> PartResultV1:
        unwaived = [
            outcome.entry
            for stage in self.stages
            for outcome in stage.outcomes
            if outcome.waived and outcome.entry not in self.run.waivers
        ]
        if unwaived:
            raise ValueError(
                f"part {self.part!r}: entries {unwaived} are marked waived, but "
                "run.waivers does not name them"
            )
        return self

    @model_validator(mode="after")
    def reduced_build_records_need_a_reduced_run(self) -> PartResultV1:
        recorded = [
            outcome.entry
            for stage in self.stages
            for outcome in stage.outcomes
            if outcome.reduced_build_record is not None
        ]
        if recorded and self.run.reduced_build is None:
            raise ValueError(
                f"part {self.part!r}: entries {recorded} carry a "
                "reduced_build_record, but run.reduced_build is null"
            )
        return self

    @model_validator(mode="after")
    def release_candidate_outcomes_block(self) -> PartResultV1:
        """The rule ``microcosm.build.gate_battery.blocking_outcomes`` applies
        to a release candidate, which is neither reduced nor synthetic."""

        if not self.run.release_candidate:
            return self
        ignored = [
            outcome.entry
            for stage in self.stages
            if stage.status != "unreached"
            for outcome in stage.outcomes
            if outcome.criticality == "release_blocking"
            and outcome.status in _BLOCKABLE_STATUSES
            and not (outcome.blocking or outcome.waived)
        ]
        if ignored:
            raise ValueError(
                f"part {self.part!r}: release_blocking entries {ignored} neither "
                "block a release candidate nor carry a waiver, though they failed "
                "or lack evidence"
            )
        return self


class CheckResultsV1(DiagnosticsModel):
    """``check_results.json``, schema 1: one or more parts of a build."""

    schema_version: Literal[1]
    kind: Literal["microcosm_check_results"]
    country: NonBlankText
    parts: list[PartResultV1] = Field(min_length=1)

    @model_validator(mode="after")
    def parts_are_unique(self) -> CheckResultsV1:
        parts = repeated_values(part.part for part in self.parts)
        if parts:
            raise ValueError(f"parts {parts} are repeated")
        return self


__all__ = [
    "CHECK_RESULTS_KIND",
    "CHECK_RESULTS_SCHEMA_VERSION",
    "CheckResultsV1",
    "ChecksFileV1",
    "EntryOutcomeV1",
    "PartResultV1",
    "PartRunV1",
    "ReducedBuildRecordV1",
    "ReducedBuildV1",
    "StageResultV1",
]
