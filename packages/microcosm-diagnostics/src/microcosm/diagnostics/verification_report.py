"""Typed model of ``verification_report.json``, schema 1.

The one overall result of verifying a build for a release: whether it passed,
which entries block in each group, and the SHA-256 of the build's
``check_results.json`` and of each data file the verdict covers. Paths are
relative to the build folder.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Final, Literal

from pydantic import AfterValidator, Field, model_validator

from microcosm.diagnostics.check_constants import CheckGroupMode
from microcosm.diagnostics.check_results import (
    ReducedBuildV1,
    Sha256Hex,
    repeated_values,
)
from microcosm.diagnostics.schema import (
    DiagnosticsModel,
    NonBlankText,
    NonNegativeInt,
)

VERIFICATION_REPORT_SCHEMA_VERSION: Final[Literal[1]] = 1
VERIFICATION_REPORT_KIND: Final[Literal["microcosm_verification_report"]] = (
    "microcosm_verification_report"
)

#: The largest ``verification_report.json``, in bytes, that the build
#: verification command writes: the most the telemetry collector accepts for
#: a submission's ``verification_report`` file (4 MiB).
VERIFICATION_REPORT_MAX_BYTES: Final[int] = 4 * 1024 * 1024

#: A full 40-character lowercase git commit.
GitCommit = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]

_UTC_SECOND_FORMAT: Final = "%Y-%m-%dT%H:%M:%SZ"


def _require_utc_second(value: str) -> str:
    try:
        datetime.strptime(value, _UTC_SECOND_FORMAT)
    except ValueError as error:
        raise ValueError(
            "verified_at must be a UTC time to the second, YYYY-MM-DDTHH:MM:SSZ"
        ) from error
    return value


UtcSecond = Annotated[
    str,
    Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$"),
    AfterValidator(_require_utc_second),
]
Verdict = Literal["passed", "failed"]

#: The rule the report's model can't check, because it doesn't read
#: check_results.json.
_GROUP_MODE_DESCRIPTION: Final = (
    "How the group's checks ran. The build group's mode is the least strict of "
    "the modes its parts ran in, as check_results.json records them: skip when "
    "any of them was skipped, otherwise report when any only recorded its "
    "outcomes, and otherwise enforce."
)


class ReportGroupV1(DiagnosticsModel):
    """One group's mode and verdict, how many entries it covers, the ids of
    those that block, and the ids of those whose failure a waiver excused.

    A group whose mode is ``skip`` fails, so a reader that looks only at the
    verdict never takes it as passed. It can still hold the entries and
    blocking ids of the parts that ran. A waived outcome never blocks, so it
    doesn't change the verdict; automatic promotion refuses a build that has
    one.
    """

    mode: CheckGroupMode = Field(description=_GROUP_MODE_DESCRIPTION)
    verdict: Verdict
    entries: NonNegativeInt
    blocking: list[NonBlankText]
    waived: list[NonBlankText]

    @model_validator(mode="after")
    def verdict_matches_blocking(self) -> ReportGroupV1:
        repeated = repeated_values(self.blocking)
        if repeated:
            raise ValueError(f"blocking entries {repeated} are repeated")
        if len(self.blocking) > self.entries:
            raise ValueError(
                f"{len(self.blocking)} blocking entries are more than the "
                f"group's {self.entries} entries"
            )
        if (self.verdict == "failed") != (bool(self.blocking) or self.mode == "skip"):
            raise ValueError(
                "a group fails exactly when at least one of its entries blocks or "
                "its mode is skip"
            )
        return self

    @model_validator(mode="after")
    def waived_entries_are_unique_and_not_blocking(self) -> ReportGroupV1:
        repeated = repeated_values(self.waived)
        if repeated:
            raise ValueError(f"waived entries {repeated} are repeated")
        both = [entry for entry in self.waived if entry in set(self.blocking)]
        if both:
            raise ValueError(f"entries {both} are both waived and blocking")
        if len(self.blocking) + len(self.waived) > self.entries:
            raise ValueError(
                f"{len(self.blocking) + len(self.waived)} blocking or waived "
                f"entries are more than the group's {self.entries} entries"
            )
        return self


class ReportGroupsV1(DiagnosticsModel):
    """The two groups a report decides: the build's own entries, and the
    entries that decide whether the build may be promoted."""

    build: ReportGroupV1
    promotion: ReportGroupV1


class ReportFileV1(DiagnosticsModel):
    """A file the report covers, by its path in the build folder and the
    SHA-256 of its bytes.

    Neither the model nor the JSON Schema checks that the path is relative and
    stays inside the build folder, so a reader that opens it must.
    """

    path: NonBlankText
    sha256: Sha256Hex


class VerificationReportV1(DiagnosticsModel):
    """``verification_report.json``, schema 1.

    ``build_commit`` is the commit the build was made at, and
    ``verification_commit`` the commit of the code that verified it.
    ``release_candidate`` is true exactly when the release's deciding part ran
    as a release candidate and no part is reduced:
    :func:`~microcosm.diagnostics.check_constants.report_release_candidate`
    gives it, and names each release's deciding part. Parts that never run as
    a release candidate, such as the US national build's ``pool``, don't
    decide it. ``reduced_parts`` gives each reduced part's reduction, and is
    empty when no part is reduced.
    """

    schema_version: Literal[1]
    kind: Literal["microcosm_verification_report"]
    country: NonBlankText
    release: NonBlankText
    build: NonBlankText
    build_commit: GitCommit
    verification_commit: GitCommit
    verified_at: UtcSecond
    verdict: Verdict
    release_candidate: bool
    reduced_parts: dict[NonBlankText, ReducedBuildV1]
    groups: ReportGroupsV1
    check_results: ReportFileV1
    data_files: list[ReportFileV1]

    @model_validator(mode="after")
    def verdict_matches_groups(self) -> VerificationReportV1:
        groups_passed = (
            self.groups.build.verdict == "passed"
            and self.groups.promotion.verdict == "passed"
        )
        if (self.verdict == "passed") != groups_passed:
            raise ValueError("a report passes exactly when both of its groups pass")
        return self

    @model_validator(mode="after")
    def release_candidate_has_no_reduced_part(self) -> VerificationReportV1:
        if self.release_candidate and self.reduced_parts:
            raise ValueError(
                "a release candidate has no reduced part, but "
                f"{sorted(self.reduced_parts)} are reduced"
            )
        return self

    @model_validator(mode="after")
    def data_file_paths_are_unique(self) -> VerificationReportV1:
        repeated = repeated_values(data_file.path for data_file in self.data_files)
        if repeated:
            raise ValueError(f"data_files paths {repeated} are repeated")
        return self


__all__ = [
    "VERIFICATION_REPORT_KIND",
    "VERIFICATION_REPORT_MAX_BYTES",
    "VERIFICATION_REPORT_SCHEMA_VERSION",
    "ReportFileV1",
    "ReportGroupV1",
    "ReportGroupsV1",
    "VerificationReportV1",
]
