"""Publish a release build into its own folder through the emitter.

A release whose builds can publish into their own folders (the UK national
and dense releases, each UK local-area release that the dataset registry
names, the US releases and BE's releases, which
``microcosm.data.contract.publishes_to_build_folder`` names) is handed to the
separately installed emitter with the interface's ``publish_release`` call.
Microcosm decides what the build contains and checks it with the release
contract; the emitter's release writer puts the files in
``releases/<release>/<build>/`` and records the build in the repository's
``releases.json`` in one commit, refusing a change that breaks the shared
rules in ``microcosm_emitter_interface.releases``. Nothing here commits,
tags or writes a pointer file.

Each repository's switch to ``releases.json`` deleted its ``latest*.json``
pointer files, and Microcosm neither reads nor writes them; the emitter
writes none and changes no current build while one exists. So the command
lists the repository's files first and refuses, before any emitter starts,
while any pointer file is there, whether or not the repository has
``releases.json`` yet, and says to remove it. No other command publishes a
release: the tagged publisher, which committed, tagged and wrote pointer
files on the Hub directly, is gone.

``microcosm-withdraw-release-build`` (:func:`withdraw_release_build`) names a
published build by its repository, release and build and hands its
withdrawal to the same writer, which sets the build's ``withdrawn`` flag in
``releases.json`` and leaves its folder as published. The writer refuses the
current build (make another build current first) and a build the record does
not list, and never makes a withdrawn build current. The loader loads a
withdrawn build only when ``build=`` pins it, with a warning.

A build is current only when the emitter's receipt says so: ``status`` is
``published`` and ``current`` is the build. A publication with
``make_current`` can land without making its build current, when a change to
the release's current build requested after it landed first.

A publication names its build for the collector (:func:`collector_provenance`),
so the emitter, whose collector submissions are on, submits the build's
calibration diagnostics, with its build and release manifests and, when the
release has them, its ``parent_build_manifest.json``,
``reform_validation.json`` and ``verification_report.json``, to the collector
after the release commit, under the build's folder
``releases/<release>/<build>``. Once the publication has landed, the command
waits for the collector to accept them before it closes its emitter, which
starts no new submission once it is closing, and prints the collector's
status; a collector that receives nothing or turns them down is a warning,
and never fails the publication.

A promotion (``--promote``) and a withdrawal name their own release and
build for the collector too, as the interface requires. Once the change has
landed, the emitter submits ``releases.json`` at the commit its receipt
reports (for a change that writes nothing, such as a promotion of the build
already current or a withdrawal of a withdrawn build, the commit that last
changed it) to the collector as a
``releases-record`` submission naming the release's current build after the
change: the promoted build, or, for a withdrawal, the current build it left
in place. The collector then reads ``releases.json`` at the repository's
head and points the country's latest calibration tree at its default
release's current build, an older build as well as a newer one, when it has
that build's tree. The command waits for the collector to accept the
submission, as for a publication, and says nothing of the collector for a
change that has not landed: a refused change submits nothing, and a pending
one is submitted by the emitter that lands it later. A release with
no current build after the change sends nothing (``NO_CURRENT_BUILD``). A
publication that made its build current submits the ``releases.json`` of its
commit too, beside the build's calibration diagnostics. Each
``releases-record`` submission says what the change was
(``provenance.promotion``): the kind of change, the build current before it,
the withdrawn build, the verification report's SHA-256 and the forced reason.

A build of a release whose builds are verified
(``microcosm.build.build_verification.release_is_verified``: the US national
and local-area releases and the UK national and dense releases) is uploaded
only from a folder that
``microcosm-verify-release-build`` verified: its ``release_manifest.json``
lists ``verification_report.json`` and ``check_results.json``, the report
names the folder's release and build, its digests match
``check_results.json`` and every data file, and its groups say what the
check results record (:func:`verified_build`). The report must be a release
candidate's, and its build group must have passed.
The upload makes the build current in the same change exactly when the
report passed, neither group lists a waived outcome, and ``releases.json``
still names the current build the report's promotion part compared the
build with; otherwise the build is uploaded without becoming current, and
the outcome says which rule kept it (``not_current_reason``).
``--make-current`` is refused where the report does not allow it. A
promotion of such a build downloads its report and check results from its
folder, names the report by its SHA-256 in the change, and, without
``--forced-reason``, refuses a build without a report and one its report
would not have made current at upload. A forced reason passes those, and
never a build whose build group failed or was skipped, or one compared with
a pinned build (``<country>_national_reference_is_current_build`` failed, or
the national build's ``release_certification.json`` says so, which also
covers promotion checks that were skipped). Builds of every other release are
uploaded and promoted as before.

Before an upload or a promotion is handed over, the command runs a baseline
on a fixed sample of each of the build's dataset files, in a throwaway
environment with the build's own model and policyengine-core versions and its
recorded Python (or, when it records none, this command's;
:mod:`microcosm.build.release_simulation`), and refuses the build when the
simulation finds an error, a missing value or a zero or negative total.
``--preflight-only`` runs it too. No option skips it. A BE build is not
simulated, and the reason is printed. The result is the ``simulation`` block
of the command's JSON output and a line on stderr.

A promotion is of a build already on the Hub, so it reads the build from
there, not from a local directory: ``microcosm-promote-release-build
<repository> <release> <build>`` names the build as the withdraw command does,
and ``--promote`` with a release directory reads only those three names from
its manifest. It refuses a build ``releases.json`` does not list or lists as
withdrawn, downloads the build's manifests from its folder, refuses a
compatibility recertification, then downloads the build's dataset files,
refuses a file whose SHA-256 differs from the release manifest, and simulates
them; a BE build downloads no dataset file. A build whose release manifest
lists a verification report has the report and its check results downloaded
too, and checked against the release manifest's digests.

Once the emitter reports the change landed, the command checks it
(``check_after_hand_over`` in its output): an upload compares the SHA-256
values the Hub reports for the build's files with the files it handed over
(for a file the Hub keeps out of LFS, its git blob SHA-1), and a promotion
checks that ``microcosm.data.load``, run with no build named in a throwaway
environment with the build's versions, returns the promoted build (for the
releases the dataset registry names) or that ``releases.json`` names it as
the release's current build (for every other release). An upload that made
its build current runs that check too, after the hash check. A failed check exits
1, says what differs and what to do (withdraw the build, or make the
previous current build current again), and undoes nothing.

The emitter finds its Hugging Face credential the way a build's emitter
does: it is this command's child process and inherits its environment
(``HF_TOKEN``, then ``HUGGINGFACE_TOKEN``, then the token saved by
``hf auth login``). It inherits ``HF_HUB_OFFLINE`` and
``TRANSFORMERS_OFFLINE`` too, so with either set the command refuses before
it starts one, and it hands nothing over until the emitter's write-access
check passes, as the staged-bundle hand-over does: otherwise the change
would wait, pending, until the emitter dropped it an hour later. The
command's own listing of the repository's files uses ``huggingface_hub`` in
this process, with the credential the emitter reads. Publication sends no Slack alert;
the dashboard announces changes to ``releases.json``.

Both build drivers (``tools/route_a/route_a.sh`` and ``tools/run_uk_cut.py``)
stage, upload and promote with the builder's own token, so each stops at its
start, before any long step, when that token cannot write a repository the
run will use: :func:`release_write_access_checks`, which Route A runs as
``microcosm-check-release-write-access`` (:func:`check_write_access_main`).
It asks one emitter the write-access check above for each release and staging
repository the registry names for the run's releases, each once, and writes
nothing; unlike that check, it refuses a write scope the Hub doesn't
describe, since no upload has proved it yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from microcosm_emitter_interface import (
    CollectorProvenance,
    PromoteBuild,
    PublishRelease,
    ReleaseFile,
    WithdrawBuild,
)
from microcosm_emitter_interface.publication import (
    ReleaseChange,
    ReleaseReceipt,
    unavailable_release_receipt,
)
from microcosm_emitter_interface.releases import is_pointer_file
from microcosm_emitter_interface.verification_reports import (
    VERIFICATION_REPORT_ROLE,
    check_forced_reason,
)

from microcosm.build import release_simulation, telemetry_emitter
from microcosm.build.build_verification import PROMOTION_PARTS, release_is_verified
from microcosm.build.collector_submissions import (
    BE_COLLECTOR_COUNTRY_CODE,
    COLLECTOR_RECEIPT_POLL_SECONDS,
    COLLECTOR_SUBMISSION_WAIT_SECONDS,
    UK_COLLECTOR_COUNTRY_CODE,
    US_COLLECTOR_COUNTRY_CODE,
    CollectorReceipts,
    follow_collector_submissions,
    releases_record_problem,
)
from microcosm.build.release_simulation import SimulationRefusedError, SimulationReport
from microcosm.build.staging_dataset import hub_offline, write_access_problem
from microcosm.build.telemetry_emitter import start_bundle_emitter
from microcosm.data.contract import (
    US_RELEASES,
    is_be_release,
    publishes_to_build_folder,
)
from microcosm.data.release import (
    TAGGED_RELEASE_ADVICE,
    BuildFolderRelease,
    _is_absent_entry_error,
    build_folder_files,
    build_folder_identity,
    complete_build_checks_at_upload,
    not_a_build_folder_release_reason,
    prepare_build_folder_release,
    publication_refusal,
)
from microcosm.data.release_certification import RELEASE_CERTIFICATION_FILENAME
from microcosm.data.releases_record import (
    RELEASES_RECORD_PATH,
    ReleasesRecord,
    build_folder,
    parse_releases_record,
)
from microcosm.diagnostics import (
    CheckResultsV1,
    VerificationReportV1,
    least_strict_check_group_mode,
    report_release_candidate,
)

if TYPE_CHECKING:
    from microcosm_emitter_interface import EmitterStartupError, RequestFailure
    from microcosm_emitter_interface.bundles import WriteAccess
    from microcosm_emitter_interface.submissions import CollectorSubmissionReceipt

    from microcosm.data.registry import DatasetSpec
    from microcosm.diagnostics import ReportGroupV1

__all__ = [
    "COLLECTOR_RECORD_MISSING_EXIT",
    "PROMOTION_WAIT_SECONDS",
    "PUBLICATION_WAIT_SECONDS",
    "CheckAfterHandOver",
    "PublishedBuild",
    "ReleaseEmitter",
    "ReleasePublication",
    "VerifiedBuild",
    "WriteAccessCheck",
    "check_write_access_main",
    "collector_provenance",
    "main",
    "promote_build",
    "promote_main",
    "promote_release_build",
    "publication_request",
    "publish_release_build",
    "release_write_access_checks",
    "verified_build",
    "withdraw_main",
    "withdraw_release_build",
]

#: How long the command waits for a publication to land or be refused. The
#: emitter uploads a build's files in its one commit: the largest UK build
#: recorded (about 2.4 GB) takes about 16 minutes at 20 Mbit/s, and a US ACS
#: local-area build (about 10 GB) about 67 minutes. The emitter refuses a
#: change still pending an hour after it was handed over
#: (``REQUEST_EXPIRED``), so the wait covers that hour and the longest
#: upload.
PUBLICATION_WAIT_SECONDS = 3 * 3600.0
#: How long the command waits for a promotion, which changes only
#: ``releases.json``.
PROMOTION_WAIT_SECONDS = 300.0
#: How long the withdraw command waits; a withdrawal also changes only
#: ``releases.json``.
WITHDRAWAL_WAIT_SECONDS = PROMOTION_WAIT_SECONDS
#: The exit status of ``microcosm-publish-release-build
#: --require-collector-record`` when the change made its build current and
#: the collector had not accepted its ``releases-record`` submission when the
#: wait ended.
COLLECTOR_RECORD_MISSING_EXIT = 3
#: The three release changes a command hands to the emitter.
type ReleaseChangeKind = Literal["publish", "promote", "withdraw"]
#: What the emitter's refusal codes mean for the operator, where its own
#: message does not say what to do next.
_REFUSAL_ADVICE = {
    "POINTER_FILES_PRESENT": (
        "A latest*.json pointer file appeared in the repository after this "
        "command checked it. Nothing writes those files once a repository "
        "records its builds in releases.json, and the emitter changes no "
        "current build while one exists, so find the commit that added it, "
        "remove it, then run the command again; nothing was changed."
    ),
    "BUILD_FOLDER_EXISTS": (
        "Another build with this name was published already, with a different "
        "release manifest; builds are never changed after publishing."
    ),
    "NEWER_CHANGE_LANDED": (
        "A change to the release's current build requested after this one "
        "landed first; run the command again if this build should still be "
        "current."
    ),
    "WITHDRAWING_CURRENT_BUILD": (
        "A release's current build cannot be withdrawn: make another build "
        "current first (microcosm-promote-release-build <repository> <release> "
        "<that build>, adding --forced-reason '<why>' when that build's "
        "verification report does not allow it), then withdraw this one."
    ),
    "CURRENT_WITHDRAWN": (
        "The build has been withdrawn, so it cannot be made current."
    ),
    "REQUEST_EXPIRED": (
        "The change was still waiting an hour after it was handed over, so "
        "the emitter dropped it; run the command again."
    ),
}
#: Advice that depends on the change as well as the code.
_CHANGE_ADVICE: dict[tuple[str, str], str] = {
    ("withdraw", "BUILD_NOT_LISTED"): (
        "The repository's releases.json does not list that build of that "
        "release; check the names, which are its folder releases/<release>/"
        "<build>/."
    ),
    ("promote", "CURRENT_BUILD_CHANGED"): (
        "Another build became the release's current build after this command "
        "read releases.json, so the emitter changed nothing. If this build "
        "should still become current, verify the build again against the "
        "build now current (microcosm-verify-release-build), then promote it; "
        "for a forced promotion, or a release whose builds are not verified, "
        "run the command again."
    ),
    ("promote", "BUILD_NOT_LISTED"): (
        "The repository's releases.json does not list this build: it has not "
        "been published, or its publication has not landed yet. Publish it "
        "first, or run the publish command again to see whether it landed."
    ),
}
#: Why the command refuses with ``HF_HUB_OFFLINE`` or ``TRANSFORMERS_OFFLINE``
#: set: the emitter it starts inherits the variable.
_OFFLINE_REFUSAL = (
    "HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE is set, so the emitter this command "
    "starts could not reach the Hugging Face Hub, and the change would stay "
    "pending until the emitter dropped it an hour later; unset it and run the "
    "command again"
)
#: The role of ``check_results.json`` in a verified build's release manifest,
#: beside its ``verification_report.json`` (``VERIFICATION_REPORT_ROLE``).
CHECK_RESULTS_ROLE = "check_results"
#: The promotion part of the national releases, whose builds' certification
#: compares them with another build and records which
#: (``release_certification.json``).
_NATIONAL_PROMOTION_PART = "national_promotion"
#: The ``comparison.reference.selection`` of a certification that compared the
#: build with the release's current build; ``--reference-build`` records
#: ``pinned``.
_CURRENT_BUILD_SELECTION = "current"


class ReleaseEmitter(CollectorReceipts, Protocol):
    """The interface ``EmitterClient``'s release calls and state.

    Its collector receipts come from ``CollectorReceipts``.
    """

    startup_error: EmitterStartupError | None
    last_failure: RequestFailure | None

    @property
    def available(self) -> bool: ...

    @property
    def modules(self) -> frozenset[str]: ...

    def check_write_access(self, repository: str) -> WriteAccess: ...

    def publish_release(
        self, request: PublishRelease, *, wait_seconds: float = 300.0
    ) -> ReleaseReceipt: ...

    def promote_build(
        self, request: PromoteBuild, *, wait_seconds: float = 60.0
    ) -> ReleaseReceipt: ...

    def withdraw_build(
        self, request: WithdrawBuild, *, wait_seconds: float = 60.0
    ) -> ReleaseReceipt: ...

    def close(self) -> None: ...


#: The shape of an emitter's hand-over ID.
_HANDOVER_ID = re.compile(r"^[0-9a-f]{32}$")
#: Starts the short-lived emitter a publication uses (only its Hugging Face
#: module); tests replace it.
_start_release_emitter = start_bundle_emitter
#: The clock and sleep of the wait for the collector; tests replace them.
_clock = time.monotonic
_sleep = time.sleep


def collector_provenance(release: str, build: str) -> CollectorProvenance | None:
    """The collector's provenance of a build of ``release``, or None.

    It names the publication's, promotion's or withdrawal's own release and
    build, as the interface requires, since the collector refuses a build
    folder whose provenance names another. A UK build (the national and
    dense releases, and each local-area release that the dataset registry
    names) used licensed microdata, so the collector keeps its Orrery outputs
    private; a US build is published in the public US repository, so it used
    none whose licence keeps its outputs private. A BE build is named with
    BE's own country code. Its inputs carry no restricting licence, but it
    is published in BE's private repository and making any of it public is
    Max's decision, so it too is reported with ``licensed_data`` true: here
    the flag keeps the collector's Orrery outputs of the build private, as
    for a UK build. Under the collector's rules a build's calibration tree
    may be public either way. None for a release whose builds do not publish into
    their own folders, a UK local-area release that the registry does not
    name among them. The interface raises ``ValueError`` for a build ID it
    does not accept.
    """
    if not publishes_to_build_folder(release):
        return None
    if release in US_RELEASES:
        country_code, licensed_data = US_COLLECTOR_COUNTRY_CODE, False
    elif is_be_release(release):
        country_code, licensed_data = BE_COLLECTOR_COUNTRY_CODE, True
    else:
        country_code, licensed_data = UK_COLLECTOR_COUNTRY_CODE, True
    return CollectorProvenance(
        country_code=country_code,
        build_id=build,
        licensed_data=licensed_data,
        release=release,
    )


@dataclass(frozen=True)
class CheckAfterHandOver:
    """A check the command runs once the emitter reports a change landed.

    ``check`` is ``hub_sha256`` for an upload (the SHA-256 values the Hub
    reports for the build's files, against the files handed over), ``load``
    for a promotion of a release the dataset registry names (the build
    ``microcosm.data.load`` returns) and ``releases_json`` for any other
    promotion (the current build ``releases.json`` names); an upload that
    makes a verified build current runs the promotion's check once
    ``hub_sha256`` passed, and reports it with both details. ``detail`` says
    what was compared, or what differs. ``compared`` is false when the check
    could not run (the Hub or the environment failed), so nothing is known
    to differ; ``stderr`` keeps the tail of a failed environment's stderr.
    """

    check: Literal["hub_sha256", "load", "releases_json"]
    passed: bool
    detail: str
    compared: bool = True
    stderr: str | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "passed": self.passed,
            "compared": self.compared,
            "detail": self.detail,
            "stderr": self.stderr,
        }


@dataclass(frozen=True)
class PublishedBuild:
    """A published build's manifests, downloaded from its build folder.

    ``folder`` is the local folder the release manifest was downloaded to.
    """

    repository: str
    release: str
    build: str
    folder: Path
    release_manifest: Mapping[str, Any]
    build_manifest: Mapping[str, Any]


@dataclass(frozen=True)
class ReleasePublication:
    """What became of one release change: the emitter's receipt, read.

    ``wanted_current`` says whether the change asked for the build to become
    current: a promotion, or a publication with ``make_current``. ``change``
    is ``publish``, ``promote`` or ``withdraw``. ``problem`` says why nothing
    was handed over, when the emitter could not take the change or its
    write-access check refused it.
    ``collector_receipt`` is the emitter's last collector receipt of the
    change (a publication's calibration diagnostics, or the ``releases.json``
    a promotion or withdrawal submits), or None for a change handed nothing,
    one that names no build for the collector, a promotion or withdrawal that
    has not landed, or one the emitter has no collector row for.
    ``simulation`` is what the build's simulation found before an upload or a
    promotion was handed over, and ``check_after_hand_over`` the check run
    once it landed. ``previous_current`` is the release's current build
    before a promotion or an upload with ``make_current``, as
    ``releases.json`` named it, for the advice when that check fails.
    ``not_current_reason`` says why an upload of a verified build did not
    make it current, as its verification report decides, or is None.
    ``verified_release`` says the release's builds are verified, so the
    advice to make another build current names ``--forced-reason``: that
    build's report compared it with a build that is no longer current.
    """

    repository: str
    release: str
    build: str
    wanted_current: bool
    receipt: ReleaseReceipt
    problem: str | None = None
    change: ReleaseChangeKind = "publish"
    collector_receipt: CollectorSubmissionReceipt | None = None
    simulation: SimulationReport | None = None
    check_after_hand_over: CheckAfterHandOver | None = None
    previous_current: str | None = None
    not_current_reason: str | None = None
    verified_release: bool = False

    @property
    def withdrawn(self) -> bool:
        """Whether this change was a withdrawal that landed.

        A publication or promotion says nothing about whether the build was
        withdrawn since; :meth:`as_json` reports that as unknown.
        """
        return self.change == "withdraw" and self.published

    @property
    def published(self) -> bool:
        """Whether the build is listed: the change landed, or had already."""
        return self.receipt["status"] == "published"

    @property
    def current(self) -> bool:
        """Whether the build is the release's current build after the change."""
        return self.published and self.receipt.get("current") == self.build

    @property
    def succeeded(self) -> bool:
        """Published, current when that was asked for, and the check after
        the hand-over passed."""
        return (
            self.published
            and (self.current or not self.wanted_current)
            and (
                self.check_after_hand_over is None or self.check_after_hand_over.passed
            )
        )

    def explanation(self) -> str:
        """A sentence or two on the outcome, for the operator."""
        check = self.check_after_hand_over
        if check is None or check.passed:
            return self._receipt_explanation()
        return (
            f"{self._receipt_explanation()} The check after the hand-over failed: "
            f"{check.detail}. Nothing was undone; {self._failed_check_advice()}."
        )

    def _failed_check_advice(self) -> str:
        """What to do about a build whose check after the hand-over failed.

        A withdrawal cannot be undone, so a check that could not run advises
        repeating it, never a withdrawal.
        """
        check = self.check_after_hand_over
        if check is not None and not check.compared:
            then = (
                "make another build current before withdrawing this one"
                if self.current
                else "withdraw the build"
            )
            return (
                "the check could not run, so nothing is known to differ; repeat "
                "it once the cause above is fixed, and only if it then finds a "
                f"difference {then}"
            )
        withdraw = (
            f"microcosm-withdraw-release-build {self.repository} {self.release} "
            f"{self.build}"
        )
        if not self.current:
            return f"withdraw the build ({withdraw})"
        reason = " --forced-reason '<why>'" if self.verified_release else ""
        previous = self.previous_current
        if previous is None or previous == self.build:
            return (
                "make another build current (microcosm-promote-release-build "
                f"{self.repository} {self.release} <build>{reason}), then "
                f"withdraw this one ({withdraw})"
            )
        return (
            f"if this build is at fault, make the previous current build "
            f"{previous} current again (microcosm-promote-release-build "
            f"{self.repository} {self.release} {previous}{reason}), then "
            f"withdraw this one ({withdraw})"
        )

    def _receipt_explanation(self) -> str:
        status, code = self.receipt["status"], self.receipt.get("error_code")
        if self.problem is not None:
            return f"Nothing was handed over: {self.problem}."
        if status == "unavailable":
            return "The emitter did not answer; nothing was handed over."
        if status == "pending":
            return (
                f"The emitter is still trying ({code}); it keeps the change "
                "queued for an hour after the hand-over. Run the same command "
                "again later to see whether it landed."
            )
        if status == "refused":
            advice = _CHANGE_ADVICE.get(
                (self.change, str(code)), _REFUSAL_ADVICE.get(str(code))
            )
            reason = self.receipt.get("message") or code
            return f"The emitter refused it ({code}): {reason}" + (
                f" {advice}" if advice else ""
            )
        if self.withdrawn:
            return (
                f"Build {self.build} of {self.release} is withdrawn: its folder "
                "stays, it can no longer be made current, and it loads only "
                "when build= pins it."
            )
        if self.wanted_current and not self.current:
            current = self.receipt.get("current")
            note = self.receipt.get("message")
            if self.not_current_reason is not None:
                return (
                    f"Build {self.build} of {self.release} is published but is not "
                    f"current: {self.not_current_reason}."
                    + (f" {note}" if note else "")
                )
            return (
                f"Build {self.build} is published but is not current: the "
                f"release's current build is {current}." + (f" {note}" if note else "")
            )
        if self.not_current_reason is not None and not self.current:
            return (
                f"Build {self.build} of {self.release} is published but not made "
                f"current: {self.not_current_reason}."
            )
        return f"Build {self.build} of {self.release} is published" + (
            " and current." if self.current else "."
        )

    def as_json(self) -> dict[str, Any]:
        """The outcome as the command prints it."""
        return {
            "change": self.change,
            "repository": self.repository,
            "release": self.release,
            "build": self.build,
            "status": self.receipt["status"],
            "withdrawn": self.withdrawn if self.change == "withdraw" else None,
            "current": self.current,
            "current_build": self.receipt.get("current"),
            "error_code": self.receipt.get("error_code"),
            "message": self.receipt.get("message"),
            "commit": self.receipt.get("commit"),
            "handover_id": self.receipt.get("handover_id"),
            "collector_submission": (
                None
                if self.collector_receipt is None
                else {
                    "status": self.collector_receipt.get("status"),
                    "error_code": self.collector_receipt.get("error_code"),
                }
            ),
            "simulation": None
            if self.simulation is None
            else self.simulation.as_json(),
            "check_after_hand_over": (
                None
                if self.check_after_hand_over is None
                else self.check_after_hand_over.as_json()
            ),
            "not_current_reason": self.not_current_reason,
        }


def _hand_over(
    change: ReleaseChange,
    *,
    client: ReleaseEmitter | None,
    wait_seconds: float,
    wanted_current: bool,
    collector_wait_seconds: float = COLLECTOR_SUBMISSION_WAIT_SECONDS,
) -> ReleasePublication:
    owned = client is None
    emitter: ReleaseEmitter = _start_release_emitter() if owned else client
    collector_receipt: CollectorSubmissionReceipt | None = None
    try:
        # The staged-bundle hand-over's check: the emitter is running with its
        # Hugging Face module, and its credential can write the repository.
        problem = write_access_problem(
            emitter,
            change.repository,
            action="the release change",
            emitter_task="the emitter, which commits it",
            proof="the change itself",
        )
        kind: ReleaseChangeKind
        if isinstance(change, PublishRelease):
            kind = "publish"
        elif isinstance(change, WithdrawBuild):
            kind = "withdraw"
        else:
            kind = "promote"
        if problem is not None:
            receipt = unavailable_release_receipt(change)
        else:
            if isinstance(change, PublishRelease):
                receipt = emitter.publish_release(change, wait_seconds=wait_seconds)
            elif isinstance(change, WithdrawBuild):
                receipt = emitter.withdraw_build(change, wait_seconds=wait_seconds)
            else:
                receipt = emitter.promote_build(change, wait_seconds=wait_seconds)
            landed = receipt["status"] == "published"
            # A publication is asked about once even before it lands, so a
            # collector that will receive nothing is said at once. A promotion
            # or withdrawal is asked about only once it has landed: a refused
            # one submits nothing, a pending one is submitted by the emitter
            # that lands it after this command ends, and before it lands a
            # warning would name a releases.json change the writer may never
            # make. The emitter's own startup warning still says when it
            # refused its collector settings.
            asks_collector = (
                receipt["status"] != "unavailable" if kind == "publish" else landed
            )
            if change.collector is not None and asks_collector:
                # Before the emitter closes: a closing emitter starts no new
                # submission. The emitter keeps the collector row under the
                # hand-over ID its receipt names.
                collector_receipt = follow_collector_submissions(
                    emitter,
                    _receipt_handover_id(receipt) or change.handover_id(),
                    subject=_collector_subject(kind, change.release, change.build),
                    wait_seconds=collector_wait_seconds if landed else None,
                    poll_seconds=COLLECTOR_RECEIPT_POLL_SECONDS,
                    clock=_clock,
                    sleep=_sleep,
                    reads_local_files=kind == "publish",
                )
    finally:
        if owned:
            emitter.close()
    return ReleasePublication(
        repository=change.repository,
        release=change.release,
        build=change.build,
        wanted_current=wanted_current,
        receipt=receipt,
        problem=problem,
        change=kind,
        collector_receipt=collector_receipt,
    )


def _collector_subject(kind: ReleaseChangeKind, release: str, build: str) -> str:
    """What the command calls a change's collector submission in its messages."""
    if kind == "promote":
        return f"releases.json with build {build} current in {release}"
    if kind == "withdraw":
        return f"releases.json with build {build} of {release} withdrawn"
    return f"build {build} of {release}"


def _described[RecordChange: (PromoteBuild, WithdrawBuild)](
    change: RecordChange,
) -> RecordChange:
    """``change`` naming its own release and build for the collector.

    The change is built first without it, so a name the interface refuses is
    reported as the change's own (``build``), not the provenance's
    (``build_id``).
    """
    return replace(change, collector=collector_provenance(change.release, change.build))


def _receipt_handover_id(receipt: ReleaseReceipt) -> str | None:
    """The hand-over ID a release receipt names, when it has the emitter's shape."""
    handover_id = receipt.get("handover_id")
    return (
        handover_id
        if isinstance(handover_id, str) and _HANDOVER_ID.fullmatch(handover_id)
        else None
    )


def _refuse_offline() -> None:
    """Refuse before an emitter starts when it could not reach the Hub."""
    if hub_offline():
        raise ValueError(_OFFLINE_REFUSAL)


def _repository_files(repository: str) -> list[str]:
    """Every file path on the dataset repository's ``main`` (test seam).

    It reads with the credential the emitter uses: ``HF_TOKEN``, then
    ``HUGGINGFACE_TOKEN``, then (``huggingface_hub``'s own order) the saved
    login. ``huggingface_hub`` does not read ``HUGGINGFACE_TOKEN`` itself.
    """
    import huggingface_hub

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None
    api = huggingface_hub.HfApi(token=token)
    return list(api.list_repo_files(repository, repo_type="dataset"))


def _hub_api() -> Any:
    """A Hub client with the credential :func:`_repository_files` uses (test
    seam), for the annual base check and the hash check after an upload."""
    import huggingface_hub

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None
    return huggingface_hub.HfApi(token=token)


def _listing_errors() -> tuple[type[BaseException], ...]:
    """The failures a listing raises: the Hub's, offline mode's and httpx's.

    huggingface_hub's HTTP and offline errors are ``OSError``; httpx's
    transport errors, such as a refused connection, are not.
    """
    try:
        import httpx
    except ImportError:  # pragma: no cover - huggingface_hub 1.x requires it
        return (OSError, ValueError)
    return (OSError, ValueError, httpx.HTTPError)


def _refuse_pointer_files(repository: str) -> None:
    """Refuse a repository that has any ``latest*.json`` pointer file.

    The interface's ``is_pointer_file`` rule says which files those are, and
    the emitter applies it too. Each repository's switch to ``releases.json``
    deleted them, and Microcosm neither reads nor writes them, so a pointer
    file in any repository, with ``releases.json`` or without it, appeared
    later, and the refusal says to remove it. The emitter refuses only a
    change of a release's current build while one exists, so this is the one
    refusal of a publication without ``--make-current``. A repository whose
    files cannot be listed is refused too.
    """
    try:
        paths = _repository_files(repository)
    except _listing_errors() as error:
        raise ValueError(
            f"could not list the files of {repository} to check for "
            f"latest*.json pointer files ({type(error).__name__}: {error}); "
            "check the Hugging Face credential (HF_TOKEN or `hf auth login`) "
            "and run the command again"
        ) from error
    pointer_files = sorted(path for path in paths if is_pointer_file(path))
    if pointer_files:
        raise ValueError(
            f"{repository} has the pointer file(s) {', '.join(pointer_files)}. "
            "Microcosm neither reads nor writes latest*.json pointer files, and "
            "builds publish only into a repository without them, so remove the "
            "file(s) that appeared, then run the command again"
        )


#: The largest file whose git blob SHA-1 the check after an upload computes:
#: the Hub keeps larger files in LFS, where it reports their SHA-256.
_LARGEST_GIT_BLOB_BYTES = 10 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} is not a JSON object")
    return value


def _download_build_file(repository: str, release: str, build: str, name: str) -> Path:
    """Download one file of a published build's folder (test seam).

    It uses the Hub's local cache, which keeps the file for the loader too.
    """
    path_in_repo = f"{build_folder(release, build)}/{name}"
    try:
        return Path(
            _hub_api().hf_hub_download(
                repo_id=repository, filename=path_in_repo, repo_type="dataset"
            )
        )
    except _listing_errors() as error:
        raise ValueError(
            f"could not download {path_in_repo} from {repository} "
            f"({type(error).__name__}: {error}); check the names and the Hugging "
            "Face credential, then run the command again"
        ) from error


class _ReleasesRecordReadError(ValueError):
    """``releases.json`` could not be read from the Hub, as opposed to read
    and found invalid."""


def _releases_record(repository: str) -> ReleasesRecord | None:
    """The repository's ``releases.json`` at ``main``, read afresh from the
    Hub and never from the local cache, or None when it has none (test seam).

    Raises:
        ValueError: If it cannot be read or is not a valid record.
    """
    try:
        path = _hub_api().hf_hub_download(
            repo_id=repository,
            filename=RELEASES_RECORD_PATH,
            repo_type="dataset",
            force_download=True,
        )
    except _listing_errors() as error:
        if _is_absent_entry_error(error):
            return None
        raise _ReleasesRecordReadError(
            f"could not read {RELEASES_RECORD_PATH} from {repository} "
            f"({type(error).__name__}: {error})"
        ) from error
    return parse_releases_record(Path(path).read_bytes())


def _current_build(repository: str, release: str) -> str | None:
    """The release's current build as ``releases.json`` names it, or None
    when it cannot be read; it serves only the advice after a failed check."""
    try:
        record = _releases_record(repository)
    except ValueError:
        return None
    entry = None if record is None else record.releases.get(release)
    return None if entry is None else entry.current


def _previous_current_build(repository: str, release: str, build: str) -> str | None:
    """The release's current build before a promotion of ``build``.

    A promotion of a verified build reads it again after the downloads and
    the simulation, just before the hand-over.

    Raises:
        ValueError: If ``releases.json`` does not list the build or lists it
            as withdrawn, which the emitter would refuse; on the first read,
            before anything is downloaded for it.
    """
    record = _releases_record(repository)
    entry = None if record is None else record.releases.get(release)
    if entry is None:
        return None
    listed = entry.builds.get(build)
    if listed is None:
        raise ValueError(
            f"{RELEASES_RECORD_PATH} in {repository} does not list build {build} "
            f"of {release}. " + _CHANGE_ADVICE[("promote", "BUILD_NOT_LISTED")]
        )
    if listed.withdrawn:
        raise ValueError(
            f"build {build} of {release} has been withdrawn, so it cannot be made "
            "current"
        )
    return entry.current


def _published_build(repository: str, release: str, build: str) -> PublishedBuild:
    """Download a published build's release and build manifests (test seam).

    Raises:
        ValueError: If they cannot be downloaded, or the release manifest
            names another release or build.
    """
    release_manifest_path = _download_build_file(
        repository, release, build, "release_manifest.json"
    )
    release_manifest = _read_json(release_manifest_path)
    build_manifest = _read_json(
        _download_build_file(repository, release, build, "build_manifest.json")
    )
    named = (release_manifest.get("release"), release_manifest.get("build"))
    if named != (release, build):
        raise ValueError(
            f"{build_folder(release, build)}/release_manifest.json in {repository} "
            f"names release {named[0]!r} and build {named[1]!r}"
        )
    return PublishedBuild(
        repository=repository,
        release=release,
        build=build,
        folder=release_manifest_path.parent,
        release_manifest=release_manifest,
        build_manifest=build_manifest,
    )


def _group_state(group: ReportGroupV1) -> str:
    """How a report's group that did not pass ended, for a refusal: skipped,
    or failed with the entries that block it."""
    if group.mode == "skip":
        return "skipped"
    return f"failed (blocking: {', '.join(group.blocking) or 'none'})"


@dataclass(frozen=True)
class VerifiedBuild:
    """A build's verification report and check results, checked against
    its files.

    ``report_sha256`` is the SHA-256 of ``verification_report.json``'s bytes,
    which a promotion names. ``compared_current_build`` is the current build
    the report's promotion part compared the build with: the
    ``details.current_build`` of the ``*_current_build_comparison`` outcome
    in its ``<part>.current_build`` stage, or None when the release had no
    current build to compare with (``evidence_absent``) or the comparison
    did not run. ``certified_against`` is the ``comparison.reference.selection``
    a national build's ``release_certification.json`` records (``current`` or
    ``pinned``), or None when it records none or the build isn't national.
    """

    report: VerificationReportV1
    report_sha256: str
    check_results: CheckResultsV1
    compared_current_build: str | None
    certified_against: str | None

    @property
    def waived(self) -> tuple[str, ...]:
        """The ids of the waived outcomes of both groups, build group first."""
        groups = self.report.groups
        return (*groups.build.waived, *groups.promotion.waived)

    def upload_refusal(self) -> str | None:
        """Why the build is never uploaded, or None: only a release
        candidate's build whose build group passed is."""
        not_candidate = self._not_release_candidate()
        if not_candidate is not None:
            return not_candidate
        build_group = self.report.groups.build
        if build_group.verdict != "passed":
            return f"its verification report's build group {_group_state(build_group)}"
        return None

    def promotion_refusal(self) -> str | None:
        """Why the build does not become current without a forced reason, or
        None: a report that is not a release candidate's, a group that did
        not pass, a waived outcome, or a comparison with a pinned build."""
        not_candidate = self._not_release_candidate()
        if not_candidate is not None:
            return not_candidate
        groups = self.report.groups
        for name, group in (("build", groups.build), ("promotion", groups.promotion)):
            if group.verdict != "passed":
                return f"its verification report's {name} group {_group_state(group)}"
        if self.waived:
            return (
                "its verification report lists waived outcomes "
                f"({', '.join(self.waived)})"
            )
        return self._compared_with_pinned_build()

    def forced_refusal(self) -> str | None:
        """Why no forced reason makes the build current, or None: a build
        group that failed or was skipped, or a comparison with a pinned
        build, which is never promoted (Anthony, 2026-12-09)."""
        build_group = self.report.groups.build
        if build_group.verdict != "passed":
            return (
                f"its verification report's build group {_group_state(build_group)}, "
                "and a reason passes only promotion checks"
            )
        return self._compared_with_pinned_build()

    def _not_release_candidate(self) -> str | None:
        """That the report is not a release candidate's, or None."""
        if self.report.release_candidate:
            return None
        reduced = ", ".join(sorted(self.report.reduced_parts)) or "none"
        return (
            "its verification report is not a release candidate's (reduced "
            f"parts: {reduced})"
        )

    def _compared_with_pinned_build(self) -> str | None:
        """That certification compared the build with a build other than its
        release's current one, or None.

        The promotion part's entry says so when it ran. A skipped promotion
        part records no outcome, so the certification record is read too.
        """
        pinned = [
            outcome.entry
            for part in self.check_results.parts
            for stage in part.stages
            for outcome in stage.outcomes
            if outcome.entry.endswith("_reference_is_current_build")
            and outcome.status == "failed"
        ]
        if pinned:
            return (
                f"its check results' {pinned[0]} failed: the build was compared "
                "with a pinned build (--reference-build), and such a build is "
                "never made current"
            )
        if self.certified_against not in (None, _CURRENT_BUILD_SELECTION):
            return (
                f"its {RELEASE_CERTIFICATION_FILENAME} records the comparison "
                f"selection {self.certified_against!r}, not "
                f"{_CURRENT_BUILD_SELECTION!r}: the build was not compared with "
                "the release's current build (--reference-build), and such a "
                "build is never made current"
            )
        return None


def _artifact_with_role(
    manifest: Mapping[str, Any], role: str
) -> Mapping[str, Any] | None:
    """The release manifest's one artifact with ``role``, or None.

    Raises:
        ValueError: If it lists more than one.
    """
    artifacts = manifest.get("artifacts")
    entries = [
        entry
        for entry in (artifacts.values() if isinstance(artifacts, Mapping) else ())
        if isinstance(entry, Mapping) and entry.get("role") == role
    ]
    if len(entries) > 1:
        raise ValueError(
            f"release_manifest.json lists {len(entries)} artifacts with the role "
            f"{role}; a build has one"
        )
    return entries[0] if entries else None


def _artifact_digests(manifest: Mapping[str, Any]) -> dict[str, str]:
    """Each artifact's path and SHA-256 as the release manifest records them,
    except the verification report and the check results, which the
    report's ``data_files`` leave out."""
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError("release_manifest.json lists no artifacts")
    digests: dict[str, str] = {}
    for key, entry in artifacts.items():
        if not (
            isinstance(entry, Mapping)
            and isinstance(entry.get("path"), str)
            and isinstance(entry.get("sha256"), str)
        ):
            raise ValueError(
                f"release_manifest.json's artifact {key!r} has no path or sha256"
            )
        if entry.get("role") not in (VERIFICATION_REPORT_ROLE, CHECK_RESULTS_ROLE):
            digests[entry["path"]] = entry["sha256"]
    return digests


def _report_disagreements(
    report: VerificationReportV1, check_results: CheckResultsV1
) -> list[str]:
    """How the report differs from the check results it sums up.

    The promotion group covers the release's promotion part
    (:data:`~microcosm.build.build_verification.PROMOTION_PARTS`), and the
    build group every other part, as ``microcosm-verify-release-build`` writes
    them. Each group needs a part, and every part must have finished. The
    group's mode must be the least strict of its parts' modes, and its
    blocking and waived entries those whose outcomes block and are waived.
    ``release_candidate`` must be what the parts give
    (:func:`~microcosm.diagnostics.report_release_candidate`). A report that
    passes the two together can't make a build current that its checks
    stopped.
    """
    promotion_part = PROMOTION_PARTS[report.release]
    build_parts = [part for part in check_results.parts if part.part != promotion_part]
    promotion_parts = [
        part for part in check_results.parts if part.part == promotion_part
    ]
    disagreements = []
    for name, group, parts, wanted in (
        ("build", report.groups.build, build_parts, "build"),
        ("promotion", report.groups.promotion, promotion_parts, promotion_part),
    ):
        if not parts:
            disagreements.append(f"the check results hold no {wanted} part")
            continue
        disagreements += [
            f"the check results' part {part.part} is not finished"
            for part in parts
            if not part.finished
        ]
        mode = least_strict_check_group_mode(part.run.mode for part in parts)
        if group.mode != mode:
            disagreements.append(
                f"the report's {name} group has mode {group.mode}, but its parts "
                f"ran in {mode}"
            )
        outcomes = [
            outcome
            for part in parts
            for stage in part.stages
            for outcome in stage.outcomes
        ]
        for kind, reported, recorded in (
            (
                "blocking",
                group.blocking,
                [outcome.entry for outcome in outcomes if outcome.blocking],
            ),
            (
                "waived",
                group.waived,
                [outcome.entry for outcome in outcomes if outcome.waived],
            ),
        ):
            if sorted(reported) != sorted(recorded):
                disagreements.append(
                    f"the report's {name} group lists {kind} entries "
                    f"{', '.join(sorted(reported)) or 'none'}, but the check "
                    f"results record {', '.join(sorted(recorded)) or 'none'}"
                )
    release_candidate = report_release_candidate(report.release, check_results.parts)
    if report.release_candidate != release_candidate:
        disagreements.append(
            f"the report's release_candidate is {report.release_candidate}, but "
            f"the check results' parts make it {release_candidate}"
        )
    return disagreements


def _certification_selection(certification: Path) -> str | None:
    """Which build certification compared the build with, as its
    ``release_certification.json`` records it
    (``comparison.reference.selection``), or None when it records none."""
    comparison = _read_json(certification).get("comparison")
    reference = comparison.get("reference") if isinstance(comparison, Mapping) else None
    selection = reference.get("selection") if isinstance(reference, Mapping) else None
    return selection if isinstance(selection, str) else None


def _compared_current_build(
    check_results: CheckResultsV1, *, promotion_part: str, where: str
) -> str | None:
    """The current build the promotion part's comparison read, from its
    outcome's ``details.current_build``, or None when it read none (for
    example ``evidence_absent``, for a release with no current build) or the
    part's mode is ``skip``.

    Raises:
        ValueError: If a comparison that passed names no current build, or a
            promotion part that ran records no comparison outcome in its
            ``<part>.current_build`` stage or one marked ``not_applicable``,
            so a report that doesn't say what it was compared with is never
            read as one compared with no current build (task 3.1 · 6).
    """
    for part in check_results.parts:
        if part.part != promotion_part or part.run.mode == "skip":
            continue
        for stage in part.stages:
            if stage.stage != f"{part.part}.current_build":
                continue
            for outcome in stage.outcomes:
                if not outcome.entry.endswith("_current_build_comparison"):
                    continue
                if outcome.status == "not_applicable":
                    raise ValueError(
                        f"{where}check_results.json's {outcome.entry} is "
                        f"not_applicable, but its part {part.part} ran in mode "
                        f"{part.run.mode}, so the report doesn't say which "
                        "current build the build was compared with; verify the "
                        "build again"
                    )
                current = outcome.details.get("current_build")
                if isinstance(current, str) and current:
                    return current
                if outcome.status == "passed":
                    raise ValueError(
                        f"{where}check_results.json's {outcome.entry} passed, but "
                        "its details name no current_build (the build it was "
                        "compared with); verify the build again with a "
                        "microcosm-verify-release-build that records it"
                    )
                return None
        raise ValueError(
            f"{where}check_results.json's {part.part} part ran in mode "
            f"{part.run.mode}, but its {part.part}.current_build stage records "
            "no *_current_build_comparison outcome, so the report doesn't say "
            "which current build the build was compared with; verify the build "
            "again"
        )
    return None


def _checked_verification(
    *,
    release: str,
    build: str,
    report_path: Path,
    check_results_path: Path,
    check_results_name: str,
    certification_path: Path | None,
    artifacts: Mapping[str, str],
    other_files: Mapping[str, str] | None,
    where: str,
) -> VerifiedBuild:
    """Read a build's report and check results and check them against the
    build.

    The report must name ``release`` and ``build``, record the check
    results' SHA-256, record every artifact in ``artifacts`` (path to
    SHA-256) with its SHA-256, and agree with the check results
    (:func:`_report_disagreements`). A ``data_files`` entry naming another
    file must match ``other_files`` (the build folder's other files, on
    upload); with ``other_files`` None (a promotion, which reads the release
    manifest's digests only) such entries are not checked.
    ``certification_path`` is a national build's ``release_certification.json``,
    or None. ``where`` names the folder in messages.

    Raises:
        ValueError: If a file is not a valid report or check results, or
            anything differs.
    """
    report_bytes = report_path.read_bytes()
    report = VerificationReportV1.model_validate_json(report_bytes)
    if (report.release, report.build) != (release, build):
        raise ValueError(
            f"{where}verification_report.json is the report of build "
            f"{report.build} of {report.release}, not of build {build} of {release}"
        )
    check_results_bytes = check_results_path.read_bytes()
    check_results_sha256 = hashlib.sha256(check_results_bytes).hexdigest()
    recorded = report.check_results
    if (recorded.path, recorded.sha256) != (check_results_name, check_results_sha256):
        raise ValueError(
            f"{where}verification_report.json records {recorded.path} with sha256 "
            f"{recorded.sha256}, but the build's {check_results_name} has sha256 "
            f"{check_results_sha256}; verify the build again"
        )
    covered = {item.path: item.sha256 for item in report.data_files}
    differences = []
    for name, digest in sorted(artifacts.items()):
        if name not in covered:
            differences.append(f"{name} is not in the report's data_files")
        elif covered[name] != digest:
            differences.append(
                f"{name} has sha256 {digest}, but the report records {covered[name]}"
            )
    for name in sorted(set(covered) - set(artifacts)):
        if other_files is None:
            continue
        if name not in other_files:
            differences.append(f"{name} is in the report's data_files, not the build")
        elif other_files[name] != covered[name]:
            differences.append(
                f"{name} has sha256 {other_files[name]}, but the report records "
                f"{covered[name]}"
            )
    if differences:
        raise ValueError(
            f"{where}verification_report.json does not match the build's files: "
            f"{'; '.join(differences)}; verify the build again"
        )
    check_results = CheckResultsV1.model_validate_json(check_results_bytes)
    disagreements = _report_disagreements(report, check_results)
    if disagreements:
        raise ValueError(
            f"{where}verification_report.json disagrees with {check_results_name}: "
            f"{'; '.join(disagreements)}; verify the build again"
        )
    return VerifiedBuild(
        report=report,
        report_sha256=hashlib.sha256(report_bytes).hexdigest(),
        check_results=check_results,
        compared_current_build=_compared_current_build(
            check_results, promotion_part=PROMOTION_PARTS[release], where=where
        ),
        certified_against=(
            None
            if certification_path is None
            else _certification_selection(certification_path)
        ),
    )


def verified_build(
    release_dir: Path | str, *, artifact_root: Path | str | None = None
) -> VerifiedBuild:
    """Read and check a local build folder's verification report.

    ``release_manifest.json`` must list ``verification_report.json`` (role
    ``verification_report``) and ``check_results.json`` (role
    ``check_results``), as ``microcosm-verify-release-build`` writes them.
    Every artifact is read from the folder, or else from ``artifact_root``
    (the H5), and must match the release manifest's SHA-256
    (:func:`~microcosm.data.release.build_folder_files`). The report must
    name the folder's release and build, and record the SHA-256 of the check
    results and of every other artifact; a ``data_files`` entry naming
    another file of the folder must match it too. Its groups must say what
    the check results record (:func:`_report_disagreements`). A national
    folder's ``release_certification.json`` says which build certification
    compared it with.

    Raises:
        ValueError: If the folder is not verified, a file is not valid, a
            digest differs, or the report disagrees with the check results.
        FileNotFoundError: If an artifact is in neither directory.
    """
    release_dir = Path(release_dir)
    _, release, build = build_folder_identity(release_dir)
    manifest = _read_json(release_dir / "release_manifest.json")
    report_entry = _artifact_with_role(manifest, VERIFICATION_REPORT_ROLE)
    check_results_entry = _artifact_with_role(manifest, CHECK_RESULTS_ROLE)
    if report_entry is None or check_results_entry is None:
        missing = " or ".join(
            role
            for role, entry in (
                (VERIFICATION_REPORT_ROLE, report_entry),
                (CHECK_RESULTS_ROLE, check_results_entry),
            )
            if entry is None
        )
        raise ValueError(
            f"build {build} of {release} has not been verified: "
            f"{release_dir}/release_manifest.json lists no {missing}; run "
            "microcosm-verify-release-build on the folder, then upload it"
        )
    files = {
        item.name: item
        for item in build_folder_files(release_dir, artifact_root=artifact_root)
    }
    artifacts = _artifact_digests(manifest)
    certification = (
        files.get(RELEASE_CERTIFICATION_FILENAME)
        if PROMOTION_PARTS[release] == _NATIONAL_PROMOTION_PART
        else None
    )
    return _checked_verification(
        release=release,
        build=build,
        report_path=files[str(report_entry["path"])].path,
        check_results_path=files[str(check_results_entry["path"])].path,
        check_results_name=str(check_results_entry["path"]),
        certification_path=None if certification is None else certification.path,
        artifacts={name: files[name].sha256 for name in artifacts},
        other_files={
            name: item.sha256
            for name, item in files.items()
            if name not in artifacts
            and item.role not in (VERIFICATION_REPORT_ROLE, CHECK_RESULTS_ROLE)
        },
        where=f"{release_dir}/",
    )


def _published_verification(published: PublishedBuild) -> VerifiedBuild | None:
    """Download and check a published build's verification report, or None
    when its release manifest lists none.

    The report, the check results and a national build's
    ``release_certification.json`` (when the manifest lists it) must match
    the release manifest's SHA-256 values; the report must record every other
    artifact as the release manifest does, and agree with the check results.
    The dataset files' own bytes are checked against the release manifest
    before the simulation.

    Raises:
        ValueError: If the manifest lists a report without check results, a
            file cannot be downloaded or is not valid, a digest differs, or
            the report disagrees with the check results.
    """
    manifest = published.release_manifest
    report_entry = _artifact_with_role(manifest, VERIFICATION_REPORT_ROLE)
    if report_entry is None:
        return None
    folder = build_folder(published.release, published.build)
    check_results_entry = _artifact_with_role(manifest, CHECK_RESULTS_ROLE)
    if check_results_entry is None:
        raise ValueError(
            f"{folder}/release_manifest.json in {published.repository} lists a "
            "verification report but no check results"
        )
    artifacts = _artifact_digests(manifest)
    recorded = {
        str(entry["path"]): entry.get("sha256")
        for entry in (report_entry, check_results_entry)
    }
    if (
        PROMOTION_PARTS[published.release] == _NATIONAL_PROMOTION_PART
        and RELEASE_CERTIFICATION_FILENAME in artifacts
    ):
        recorded[RELEASE_CERTIFICATION_FILENAME] = artifacts[
            RELEASE_CERTIFICATION_FILENAME
        ]
    local: dict[str, Path] = {}
    for name, sha256 in recorded.items():
        path = _download_build_file(
            published.repository, published.release, published.build, name
        )
        digest = _sha256_file(path)
        if digest != sha256:
            raise ValueError(
                f"{name} downloaded from {published.repository} has sha256 "
                f"{digest}, but the build's release manifest records {sha256}"
            )
        local[name] = path
    return _checked_verification(
        release=published.release,
        build=published.build,
        report_path=local[str(report_entry["path"])],
        check_results_path=local[str(check_results_entry["path"])],
        check_results_name=str(check_results_entry["path"]),
        certification_path=local.get(RELEASE_CERTIFICATION_FILENAME),
        artifacts=artifacts,
        other_files=None,
        where=f"{folder}/ in {published.repository}: ",
    )


def _published_release_is_verified(published: PublishedBuild) -> bool:
    """Whether the published build's release is one whose builds are verified.

    :func:`release_is_verified` reads a local release folder, named after its
    release, by its ``release_manifest.json``; a downloaded build sits in a
    folder named after its build, so its release manifest is copied into a
    temporary folder named after its release.
    """
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch) / published.release
        folder.mkdir()
        (folder / "release_manifest.json").write_text(
            json.dumps(dict(published.release_manifest))
        )
        return release_is_verified(folder)


def _current_build_changed(
    *, build: str, release: str, compared: str | None, current: str | None
) -> str | None:
    """Why a verified build may not become current because the release's
    current build is no longer the one its report compared it with, or
    None. The build that is current already passes, whatever its report
    compared it with: promoting it again changes nothing on the Hub and sends
    its ``releases-record`` to the collector again (task 3.1 · 6), and upload
    keeps such a build current before it asks."""
    if compared == current or current == build:
        return None
    compared_text = "no current build" if compared is None else compared
    current_text = (
        f"{release} now has no current build"
        if current is None
        else f"the current build of {release} is now {current}"
    )
    return (
        f"build {build} was compared with {compared_text}, but {current_text}; "
        "verify it again, or give --forced-reason"
    )


def _forced_promotion_command(repository: str, release: str, build: str) -> str:
    """The command that makes an uploaded build current despite its report."""
    return (
        f"microcosm-promote-release-build {repository} {release} {build} "
        "--forced-reason '<why>'"
    )


def _changed_before_commit(
    *, repository: str, release: str, build: str, read: str | None, now: str | None
) -> str:
    """Why an upload asked to make its build current left another build
    current: that build became current after the command read
    ``releases.json`` and before the emitter's commit."""
    now_text = now if now is not None else "no build"
    read_text = read if read is not None else "no current build"
    return (
        f"{now_text} became the current build of {release} after this command "
        f"read releases.json ({read_text}) and before the emitter's commit, so "
        "the emitter left it current; verify the build again against it, then "
        f"make it current with microcosm-promote-release-build {repository} "
        f"{release} {build}"
    )


def _keeping_advice(verification: VerifiedBuild, command: str) -> str:
    """What makes current a build its report keeps from becoming current:
    ``command`` (a forced promotion), unless no reason passes the report."""
    never = verification.forced_refusal()
    if never is not None:
        return (
            f"no --forced-reason makes it current: {never}; verify it again "
            "against the release's current build"
        )
    return f"make it current only with {command}"


@dataclass(frozen=True)
class _UploadDecision:
    """Whether an upload of a verified build makes it current.

    ``previous_current`` is the release's current build that
    ``releases.json`` named before the hand-over (None when it names none or
    could not be read). ``not_current_reason`` says why the upload does not
    make the build current, for the outcome; ``make_current_refusal`` says
    why ``--make-current`` is refused and what to do instead. Both are None
    when the upload makes the build current, or when the build is current
    already.
    """

    previous_current: str | None
    make_current: bool
    not_current_reason: str | None = None
    make_current_refusal: str | None = None


def _upload_current_decision(
    verification: VerifiedBuild, prepared: BuildFolderRelease
) -> _UploadDecision:
    """Decide whether an upload of a verified build makes it current.

    ``releases.json`` is read last before the hand-over. One that cannot be
    read keeps the build from becoming current: the release's current build
    is then not known to be the one the report compared it with. A build
    that is current already (an upload run again after one that was pending
    or expired landed, or after a forced promotion) stays current: the
    upload asks to make it current only when its report allows it, and
    gives no reason it isn't current.
    """
    command = _forced_promotion_command(
        prepared.repository, prepared.release, prepared.build
    )
    upload_first = (
        "Nothing was uploaded; upload the build without --make-current, then "
        f"make it current with {command}"
    )
    kept = verification.promotion_refusal()
    try:
        record = _releases_record(prepared.repository)
    except ValueError as error:
        if kept is not None:
            return _UploadDecision(
                None,
                False,
                f"{kept}; {_keeping_advice(verification, command)}",
                f"{kept}. Nothing was uploaded; "
                f"{_keeping_advice(verification, command)}",
            )
        unknown = (
            f"{RELEASES_RECORD_PATH} could not be read ({error}), so the "
            "release's current build is not known to be the one its "
            "verification report compared it with"
        )
        return _UploadDecision(
            None,
            False,
            f"{unknown}; once it can be read, make the build current with "
            f"microcosm-promote-release-build {prepared.repository} "
            f"{prepared.release} {prepared.build}",
            f"{unknown}. Nothing was uploaded; run the command again once "
            f"{RELEASES_RECORD_PATH} can be read",
        )
    entry = None if record is None else record.releases.get(prepared.release)
    current = None if entry is None else entry.current
    if current == prepared.build:
        return _UploadDecision(current, kept is None)
    if kept is not None:
        return _UploadDecision(
            current,
            False,
            f"{kept}; {_keeping_advice(verification, command)}",
            f"{kept}. Nothing was uploaded; {_keeping_advice(verification, command)}",
        )
    changed = _current_build_changed(
        build=prepared.build,
        release=prepared.release,
        compared=verification.compared_current_build,
        current=current,
    )
    if changed is not None:
        return _UploadDecision(current, False, changed, f"{changed}. {upload_first}")
    return _UploadDecision(current, True)


def _refuse_promotion(
    verification: VerifiedBuild | None,
    *,
    release: str,
    build: str,
    current: str | None,
    forced_reason: str | None,
) -> None:
    """Refuse a promotion of a verified release's build that its report does
    not allow, or that no reason makes current. ``current`` is the release's
    current build as ``releases.json`` names it now.

    Raises:
        ValueError: Naming the rule that refuses it.
    """
    refusal = None if verification is None else verification.forced_refusal()
    if refusal is not None:
        raise ValueError(
            f"build {build} of {release} is never promoted, with "
            f"--forced-reason or without: {refusal}"
        )
    if forced_reason is not None:
        return
    if verification is None:
        raise ValueError(
            f"build {build} of {release} has no verification report (its "
            "release_manifest.json lists none), so it is promoted only with "
            "--forced-reason"
        )
    kept = verification.promotion_refusal()
    if kept is not None:
        raise ValueError(
            f"build {build} of {release} is not promoted: {kept}; give "
            "--forced-reason to promote it anyway"
        )
    changed = _current_build_changed(
        build=build,
        release=release,
        compared=verification.compared_current_build,
        current=current,
    )
    if changed is not None:
        raise ValueError(changed)


def _simulate_upload(prepared: BuildFolderRelease) -> SimulationReport:
    """Simulate a checked build's dataset files from their local copies.

    Raises:
        SimulationRefusedError: If the simulation refuses the build.
        ValueError: If its manifests lack what the simulation needs.
    """
    files = {item.name: item.path for item in prepared.files}
    plan = release_simulation.plan_simulation(
        _read_json(files["release_manifest.json"]),
        _read_json(files["build_manifest.json"]),
    )
    return release_simulation.require_passed(release_simulation.simulate(plan, files))


def _simulate_published(published: PublishedBuild) -> SimulationReport:
    """Download a published build's dataset files, check their SHA-256 values
    against its release manifest, and simulate them.

    Raises:
        SimulationRefusedError: If the simulation refuses the build.
        ValueError: If a file cannot be downloaded or its SHA-256 differs.
    """
    plan = release_simulation.plan_simulation(
        published.release_manifest, published.build_manifest
    )
    recorded = {
        str(entry.get("path")): entry.get("sha256")
        for entry in published.release_manifest["artifacts"].values()
        if isinstance(entry, Mapping)
    }
    files: dict[str, Path] = {}
    for name in plan.datasets:
        local = _download_build_file(
            published.repository, published.release, published.build, name
        )
        digest = _sha256_file(local)
        if digest != recorded.get(name):
            raise ValueError(
                f"{name} downloaded from {published.repository} has sha256 "
                f"{digest}, but the build's release manifest records "
                f"{recorded.get(name)}; nothing was handed over"
            )
        files[name] = local
    return release_simulation.require_passed(release_simulation.simulate(plan, files))


def _check_hub_copies(
    prepared: BuildFolderRelease, receipt: ReleaseReceipt
) -> CheckAfterHandOver:
    """Compare the hashes the Hub reports for an uploaded build's files with
    the files handed over, at the commit the emitter's receipt names.

    The Hub reports a file kept in LFS by its SHA-256, which is compared with
    the file's; for any other file it reports the git blob SHA-1, which is
    compared with the handed-over file's own.
    """
    from microcosm.data.build_folder_manifests import git_blob_sha1

    folder = build_folder(prepared.release, prepared.build)
    handed_over = {f"{folder}/{item.name}": item for item in prepared.files}
    revision = receipt.get("commit") or "main"
    try:
        reported = {
            getattr(info, "path", None): info
            for info in _hub_api().get_paths_info(
                repo_id=prepared.repository,
                paths=sorted(handed_over),
                revision=revision,
                repo_type="dataset",
            )
        }
    except (*_listing_errors(), AttributeError, TypeError) as error:
        return CheckAfterHandOver(
            "hub_sha256",
            False,
            f"the Hub's hashes of the build's files could not be read at {revision} "
            f"({type(error).__name__}: {error})",
            compared=False,
        )
    differences = []
    for path, item in sorted(handed_over.items()):
        info = reported.get(path)
        lfs = getattr(info, "lfs", None)
        if info is None:
            differences.append(f"{path} is not on the Hub at {revision}")
        elif lfs is not None:
            if getattr(lfs, "sha256", None) != item.sha256:
                differences.append(
                    f"the Hub reports sha256 {getattr(lfs, 'sha256', None)} for "
                    f"{path}, not {item.sha256}"
                )
        elif item.bytes > _LARGEST_GIT_BLOB_BYTES:
            differences.append(f"the Hub reports no LFS sha256 for {path}")
        elif getattr(info, "blob_id", None) != (
            local_blob := git_blob_sha1(item.path.read_bytes())
        ):
            differences.append(
                f"the Hub reports git blob {getattr(info, 'blob_id', None)} for "
                f"{path}, not {local_blob}"
            )
    if differences:
        return CheckAfterHandOver("hub_sha256", False, "; ".join(differences))
    return CheckAfterHandOver(
        "hub_sha256",
        True,
        f"the Hub reports the handed-over hashes of all {len(handed_over)} files "
        f"at {revision}",
    )


def _registry_spec(repository: str, release: str) -> DatasetSpec | None:
    """The dataset registry's entry for ``release`` in ``repository``, if any."""
    from microcosm.data.registry import REGISTRY

    return next(
        (
            spec
            for spec in REGISTRY.values()
            if spec.release == release and spec.hf_repo == repository
        ),
        None,
    )


def _check_promotion(
    repository: str,
    release: str,
    build: str,
    *,
    environment: release_simulation.SimulationEnvironment | None,
) -> CheckAfterHandOver:
    """Check that a landed promotion gives the promoted build.

    For a release the dataset registry names, ``microcosm.data.load`` with no
    build named, in a throwaway environment with ``environment``'s versions,
    must return it; for any other, ``releases.json`` must name it as current.
    A promotion of a registry release always passes the environment its
    simulation used; only a BE build, which is not simulated, comes without
    one, and the registry names no BE release.
    """
    spec = _registry_spec(repository, release)
    # The load check reads the promoted build's dataset file three times: the
    # loader hashes it, the engine's dataset class reads every table into
    # memory, and download_certified hashes it again to name the build. A US
    # local-area file is 9.8 GB to 13.3 GB (the build current on 2026-12-16
    # and the build published on 2026-12-07). It still runs for every release
    # the registry names, so that a build the loader cannot load never stays
    # current unnoticed (Anthony, 2026-12-16).
    if spec is not None and environment is not None:
        call = f"microcosm.data.load({spec.country!r}, {spec.year}, variant={spec.variant!r})"
        try:
            loaded = release_simulation.loaded_build(
                environment, country=spec.country, year=spec.year, variant=spec.variant
            )
        except (ValueError, OSError) as error:
            if isinstance(error, release_simulation.LoadCheckError) and error.ran:
                # The load ran and refused the build, which is now current.
                return CheckAfterHandOver(
                    "load",
                    False,
                    f"{error} (the promoted build {build} is current)",
                    stderr=error.stderr,
                )
            return CheckAfterHandOver(
                "load",
                False,
                f"{call} could not run: {error}",
                compared=False,
                stderr=getattr(error, "stderr", None),
            )
        if loaded != build:
            return CheckAfterHandOver(
                "load",
                False,
                f"{call} returns build {loaded}, not the promoted build {build}",
            )
        return CheckAfterHandOver("load", True, f"{call} returns build {build}")
    try:
        record = _releases_record(repository)
    except (ValueError, OSError) as error:
        # Read but invalid is a difference; not read at all, a check that
        # could not run.
        return CheckAfterHandOver(
            "releases_json",
            False,
            str(error),
            compared=not isinstance(error, (_ReleasesRecordReadError, OSError)),
        )
    entry = None if record is None else record.releases.get(release)
    current = None if entry is None else entry.current
    if current != build:
        return CheckAfterHandOver(
            "releases_json",
            False,
            f"{RELEASES_RECORD_PATH} in {repository} names {current} as the current "
            f"build of {release}, not the promoted build {build}",
        )
    return CheckAfterHandOver(
        "releases_json",
        True,
        f"{RELEASES_RECORD_PATH} in {repository} names {build} as the current "
        f"build of {release}",
    )


def publication_request(
    prepared: BuildFolderRelease,
    *,
    make_current: bool,
    expected_current_build: str | None = None,
) -> PublishRelease:
    """The ``publish_release`` request for a checked build.

    It names the build for the collector (:func:`collector_provenance`), and
    ``expected_current_build``: the release's current build as the command
    read it just before the hand-over (None when it has none, or when the
    upload doesn't make its build current and read none). The emitter makes
    the build current only while ``releases.json`` still names that build.
    """
    return PublishRelease(
        repository=prepared.repository,
        release=prepared.release,
        build=prepared.build,
        release_role=prepared.release_role,
        make_current=make_current,
        expected_current_build=expected_current_build,
        files=[
            ReleaseFile(
                name=item.name,
                role=item.role,
                local_path=item.path,
                sha256=item.sha256,
                bytes=item.bytes,
            )
            for item in prepared.files
        ],
        collector=collector_provenance(prepared.release, prepared.build),
    )


def _refuse_recertification(release_dir: Path | str) -> None:
    """Refuse a US compatibility recertification, which Microcosm no longer
    publishes; policyengine.py's compatibility check replaces them."""
    from microcosm.data import compatibility_recertification

    if compatibility_recertification.is_recertification(release_dir):
        raise ValueError(compatibility_recertification.NO_LONGER_PUBLISHED)


def publish_release_build(
    release_dir: Path | str,
    *,
    repository: str | None = None,
    artifact_root: Path | str | None = None,
    make_current: bool = False,
    client: ReleaseEmitter | None = None,
    wait_seconds: float = PUBLICATION_WAIT_SECONDS,
    parent_h5: Path | str | None = None,
    compatibility_wheels: tuple[Path | str, ...] = (),
    collector_wait_seconds: float = COLLECTOR_SUBMISSION_WAIT_SECONDS,
    allow_incomplete_reform_validation: bool = False,
    allow_missing_staging: bool = False,
) -> ReleasePublication:
    """Check a build and hand it to the emitter to publish into its folder.

    A US compatibility recertification is refused before anything else:
    Microcosm no longer publishes them, and policyengine.py's
    ``scripts/bundle.py check-compatibility`` replaces them. The build is
    checked first (:func:`prepare_build_folder_release`), so a
    build that breaks its release contract is never handed over. Before
    that, a build whose certification record certifies it but whose build
    manifest records no checks (a US certification its final checks refused
    after scoring) gets those checks and their record
    (:func:`~microcosm.data.release.complete_build_checks_at_upload`), with
    ``allow_incomplete_reform_validation`` and ``allow_missing_staging`` as
    their overrides, so the build manifest handed over lists every override
    the build was given. Without a
    ``client``, a short-lived emitter is started and closed afterwards; its
    queue is the one builds on this machine share, so a change still pending
    when it closes is retried by the next emitter started here. After the
    recertification check it refuses (``ValueError``) when ``HF_HUB_OFFLINE``
    or ``TRANSFORMERS_OFFLINE`` is set, then, before the build is checked or any
    emitter starts, when the repository still has ``latest*.json`` pointer
    files; it hands nothing over unless the emitter's write-access check
    passes. The build's simulation runs last before the hand-over
    (:func:`~microcosm.build.release_simulation.simulate`) and raises
    ``SimulationRefusedError`` for a build it refuses. Once the publication has
    landed, it waits at most ``collector_wait_seconds`` for the collector to
    accept the build's submissions, and compares the hashes the Hub reports
    for the build's files with the files handed over. A publication that
    makes its build current names the current build read just before the
    hand-over (``PublishRelease.expected_current_build``); when another build
    became current before the emitter's commit, the emitter publishes the
    build without making it current, and a verified build's outcome names
    that build and says to verify it again (``not_current_reason``).
    """
    _refuse_recertification(release_dir)
    if client is None:
        _refuse_offline()
    named_repository, release, build = build_folder_identity(release_dir)
    _refuse_pointer_files(named_repository)
    verification = (
        verified_build(release_dir, artifact_root=artifact_root)
        if release_is_verified(Path(release_dir))
        else None
    )
    if verification is not None:
        refusal = verification.upload_refusal()
        if refusal is not None:
            raise ValueError(f"build {build} of {release} is not uploaded: {refusal}")
        kept = verification.promotion_refusal()
        if make_current and kept is not None:
            command = _forced_promotion_command(named_repository, release, build)
            then = (
                f"then make it current with {command}"
                if verification.forced_refusal() is None
                else _keeping_advice(verification, command)
            )
            raise ValueError(
                f"--make-current is refused: {kept}. Upload the build without it; "
                f"{then}"
            )
    complete_build_checks_at_upload(
        release_dir,
        artifact_root=artifact_root,
        allow_incomplete_reform_validation=allow_incomplete_reform_validation,
        allow_missing_staging=allow_missing_staging,
    )
    prepared = prepare_build_folder_release(
        release_dir,
        artifact_root=artifact_root,
        repository=repository,
        parent_h5=parent_h5,
        compatibility_wheels=tuple(compatibility_wheels),
    )
    from microcosm.data import annual_projections

    if annual_projections.is_annual_build(prepared.release_dir):
        # An annual build projects a published national build, and a
        # local-annual build a published local-area build: the Hub must show
        # that build with the same base-year H5 before anything is handed
        # over.
        annual_projections.require_base_publication(
            _hub_api(),
            prepared.release_dir,
            repo_id=prepared.repository,
            artifact_root=artifact_root,
        )
    simulation = _simulate_upload(prepared)
    not_current_reason: str | None = None
    if verification is None:
        wanted = make_current
        previous = (
            _current_build(prepared.repository, prepared.release)
            if make_current
            else None
        )
    else:
        decision = _upload_current_decision(verification, prepared)
        if make_current and decision.make_current_refusal is not None:
            raise ValueError(
                f"--make-current is refused: {decision.make_current_refusal}"
            )
        previous = decision.previous_current
        not_current_reason = decision.not_current_reason
        wanted = decision.make_current
    outcome = _hand_over(
        publication_request(
            prepared, make_current=wanted, expected_current_build=previous
        ),
        client=client,
        wait_seconds=wait_seconds,
        wanted_current=wanted,
        collector_wait_seconds=collector_wait_seconds,
    )
    if (
        verification is not None
        and wanted
        and outcome.published
        and not outcome.current
        and outcome.receipt.get("current") != previous
    ):
        not_current_reason = _changed_before_commit(
            repository=prepared.repository,
            release=prepared.release,
            build=prepared.build,
            read=previous,
            now=outcome.receipt.get("current"),
        )
    outcome = replace(
        outcome,
        simulation=simulation,
        previous_current=previous,
        # A build the receipt names as current (current already, while
        # releases.json could not be read) has no reason it isn't.
        not_current_reason=None if outcome.current else not_current_reason,
        verified_release=verification is not None,
    )
    if outcome.published:
        check = _check_hub_copies(prepared, outcome.receipt)
        if verification is not None and wanted and outcome.current and check.passed:
            # An upload that made a verified build current gets the load
            # check a promotion gets, once the Hub's hashes match.
            load = _check_promotion(
                prepared.repository,
                prepared.release,
                prepared.build,
                environment=(
                    simulation.plan.environment if simulation.plan is not None else None
                ),
            )
            check = replace(load, detail=f"{check.detail}; {load.detail}")
        outcome = replace(outcome, check_after_hand_over=check)
    return outcome


def promote_release_build(
    release_dir: Path | str,
    *,
    repository: str | None = None,
    client: ReleaseEmitter | None = None,
    wait_seconds: float = PROMOTION_WAIT_SECONDS,
    collector_wait_seconds: float = COLLECTOR_SUBMISSION_WAIT_SECONDS,
    forced_reason: str | None = None,
) -> ReleasePublication:
    """Make a published build, named by its local manifest, the current build.

    Only the repository, release and build names are read from the
    directory's release manifest; :func:`promote_build` reads the build
    itself from the Hub.
    """
    if client is None:
        _refuse_offline()
    named_repository, release, build = build_folder_identity(release_dir)
    if repository is not None and repository != named_repository:
        raise ValueError(
            f"release {release!r} names {named_repository} in its artifacts, not "
            f"{repository}."
        )
    return promote_build(
        named_repository,
        release,
        build,
        client=client,
        wait_seconds=wait_seconds,
        collector_wait_seconds=collector_wait_seconds,
        forced_reason=forced_reason,
    )


def promote_build(
    repository: str,
    release: str,
    build: str,
    *,
    client: ReleaseEmitter | None = None,
    wait_seconds: float = PROMOTION_WAIT_SECONDS,
    collector_wait_seconds: float = COLLECTOR_SUBMISSION_WAIT_SECONDS,
    forced_reason: str | None = None,
) -> ReleasePublication:
    """Make a published build the release's current build.

    It refuses and checks write access as :func:`publish_release_build` does.
    Before the hand-over it refuses a build ``releases.json`` does not list
    or lists as withdrawn, downloads the build's manifests, refuses a
    compatibility recertification, which is never current, and downloads,
    checks and simulates the build's dataset files (:func:`_simulate_published`).
    The promotion names
    the build for the collector, so the emitter submits ``releases.json`` once
    the promotion has landed; it then waits at most ``collector_wait_seconds``
    for the collector to accept it, and checks that the promotion gives the
    promoted build (:func:`_check_promotion`).

    For a release whose builds are verified (:func:`release_is_verified`),
    the build's ``verification_report.json`` and ``check_results.json`` are
    downloaded from its folder when its release manifest lists them, and
    checked against it and against each other, as is a national build's
    ``release_certification.json``; the promotion names the report by its
    SHA-256. Without ``forced_reason`` it promotes only a build whose report
    is a release candidate's, passed, lists no waived outcome, and compared
    the build with the current build ``releases.json`` names, read again
    after the simulation, just before the hand-over, or that ``releases.json``
    names as current already: promoting it again changes nothing on the Hub
    and resends its ``releases-record`` to the collector. ``forced_reason``, one
    line of at most 500 characters, is sent with the promotion; it passes a
    build without a report, a report that is not a release candidate's, a
    promotion group that failed or was skipped, a waived outcome and a
    changed current build, never a build group that failed or was skipped, a
    comparison with a pinned build, or a report that disagrees with its check
    results. Every promotion names the
    current build read just before the hand-over
    (``PromoteBuild.expected_current_build``); the emitter refuses it with
    ``CURRENT_BUILD_CHANGED`` when another build became current before its
    commit.
    """
    from microcosm.data import compatibility_recertification

    if forced_reason is not None:
        check_forced_reason(forced_reason)
    if client is None:
        _refuse_offline()
    if not publishes_to_build_folder(release):
        raise ValueError(not_a_build_folder_release_reason(release))
    request = _described(
        PromoteBuild(
            repository=repository,
            release=release,
            build=build,
            # Named once releases.json is read again before the hand-over.
            expected_current_build=None,
        )
    )
    _refuse_pointer_files(repository)
    previous = _previous_current_build(repository, release, build)
    published = _published_build(repository, release, build)
    if compatibility_recertification.is_recertification(published.folder):
        raise ValueError(
            f"build {build} of {release} is a compatibility recertification, "
            "which never becomes its release's current build; load it with "
            "build=."
        )
    verified_release = _published_release_is_verified(published)
    verification: VerifiedBuild | None = None
    if verified_release:
        verification = _published_verification(published)
        _refuse_promotion(
            verification,
            release=release,
            build=build,
            current=previous,
            forced_reason=forced_reason,
        )
        request = replace(
            request,
            verification_report_sha256=(
                None if verification is None else verification.report_sha256
            ),
            forced_reason=forced_reason,
        )
    elif forced_reason is not None:
        request = replace(request, forced_reason=forced_reason)
    if not is_be_release(release):
        # The simulation needs uv, and a registry release's load check after
        # the hand-over this checkout's project folders too; refuse now,
        # before downloading the dataset files (about 10 GB for a US
        # local-area build), simulating them (up to an hour a file) or
        # changing anything.
        release_simulation.find_uv()
        if _registry_spec(repository, release) is not None:
            release_simulation.microcosm_data_projects()
    simulation = _simulate_published(published)
    # The download and the simulation can take an hour a file; another build
    # may have become current meanwhile, so releases.json is read again just
    # before the hand-over. The request names that build, which the emitter
    # checks again when it commits, and a verified build's report is checked
    # against it, as an upload reads it.
    previous = _previous_current_build(repository, release, build)
    request = replace(request, expected_current_build=previous)
    if verified_release:
        if forced_reason is None and verification is not None:
            changed = _current_build_changed(
                build=build,
                release=release,
                compared=verification.compared_current_build,
                current=previous,
            )
            if changed is not None:
                raise ValueError(changed)
    outcome = _hand_over(
        request,
        client=client,
        wait_seconds=wait_seconds,
        wanted_current=True,
        collector_wait_seconds=collector_wait_seconds,
    )
    outcome = replace(
        outcome,
        simulation=simulation,
        previous_current=previous,
        verified_release=verified_release,
    )
    if outcome.current:
        outcome = replace(
            outcome,
            check_after_hand_over=_check_promotion(
                repository,
                release,
                build,
                environment=(
                    simulation.plan.environment if simulation.plan is not None else None
                ),
            ),
        )
    return outcome


def withdraw_release_build(
    repository: str,
    release: str,
    build: str,
    *,
    client: ReleaseEmitter | None = None,
    wait_seconds: float = WITHDRAWAL_WAIT_SECONDS,
    collector_wait_seconds: float = COLLECTOR_SUBMISSION_WAIT_SECONDS,
) -> ReleasePublication:
    """Withdraw a published build: set its ``withdrawn`` flag in ``releases.json``.

    The emitter's release writer makes the change and runs its checks: it
    refuses the release's current build (``WITHDRAWING_CURRENT_BUILD``) and a
    build the record does not list (``BUILD_NOT_LISTED``). The build's folder
    and files stay as published. It refuses (``ValueError``) offline and while
    the repository has ``latest*.json`` pointer files, before any emitter
    starts, and hands nothing over unless the emitter's write-access check
    passes, as :func:`publish_release_build` does. The withdrawal names the
    build for the collector, so the emitter submits ``releases.json``, naming
    the release's current build, once the withdrawal has landed; it then
    waits at most ``collector_wait_seconds`` for the collector to accept it.
    """
    request = _described(
        WithdrawBuild(repository=repository, release=release, build=build)
    )
    if client is None:
        _refuse_offline()
    _refuse_pointer_files(repository)
    return _hand_over(
        request,
        client=client,
        wait_seconds=wait_seconds,
        wanted_current=False,
        collector_wait_seconds=collector_wait_seconds,
    )


def _print_outcome(outcome: ReleasePublication) -> None:
    """Print an outcome: its JSON on stdout; its simulation and explanation
    on stderr."""
    print(json.dumps(outcome.as_json(), indent=2))
    if outcome.simulation is not None:
        print(outcome.simulation.summary(), file=sys.stderr)
    print(outcome.explanation(), file=sys.stderr)


def _print_refused_simulation(refusal: SimulationRefusedError, action: str) -> None:
    """Print a simulation that refused a build: its JSON on stdout and the
    refusal on stderr."""
    print(json.dumps({"simulation": refusal.report.as_json()}, indent=2))
    print(f"refusing to {action}: {refusal}", file=sys.stderr)


def _promote_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="microcosm-promote-release-build",
        description=(
            "Make a published build of a release its current build through the "
            "emitter. The build is read from its folder on the Hub: its dataset "
            "files are downloaded, checked against its release manifest and "
            "simulated first. Once the change lands, the command checks that "
            "the loader (for a release the dataset registry names) or "
            "releases.json gives the build. A build of a release whose builds "
            "are verified is promoted only when its verification report "
            "passed, lists no waived outcome, and compared it with the "
            "release's current build, unless --forced-reason is given."
        ),
    )
    parser.add_argument("repository", help="The Hugging Face dataset repository.")
    parser.add_argument("release", help="The release, as releases.json names it.")
    parser.add_argument("build", help="The build to promote: its folder's name.")
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=PROMOTION_WAIT_SECONDS,
        help=(
            "How long to wait for the change to land or be refused (default "
            f"{PROMOTION_WAIT_SECONDS:.0f})."
        ),
    )
    parser.add_argument(
        "--forced-reason",
        help=(
            "Why the build is made current although its verification report "
            "does not allow it: it has no report, its promotion checks failed "
            "or were skipped, it lists a waived outcome, or the release's "
            "current build changed since it was verified. One line, at most "
            "500 characters, sent with the promotion: when the promotion "
            "changes releases.json, the emitter writes it into the description "
            "of the release commit on the Hugging Face Hub, which anyone who "
            "can read the repository sees. Never passes "
            "failed or skipped build checks, or a comparison with a pinned "
            "build (--reference-build)."
        ),
    )
    return parser


def promote_main(argv: list[str] | None = None) -> int:
    """``microcosm-promote-release-build``: 0 when the build is current and
    the check after the promotion passed.

    A promotion refused before the hand-over (offline, pointer files, a build
    ``releases.json`` does not list, a file whose SHA-256 differs, a
    recertification, a refused simulation, a bad ``--forced-reason``, or a
    verified build whose report does not allow it: :func:`promote_build`)
    prints the reason and returns 1; so does one the emitter refuses, or
    whose check after the hand-over fails, which undoes nothing.
    """
    args = _promote_parser().parse_args(argv)
    try:
        outcome = promote_build(
            args.repository,
            args.release,
            args.build,
            wait_seconds=args.wait_seconds,
            forced_reason=args.forced_reason,
        )
    except SimulationRefusedError as refusal:
        _print_refused_simulation(refusal, "promote")
        return 1
    except (ValueError, FileNotFoundError) as error:
        print(f"refusing to promote: {error}", file=sys.stderr)
        return 1
    _print_outcome(outcome)
    return 0 if outcome.succeeded else 1


def _withdraw_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="microcosm-withdraw-release-build",
        description=(
            "Withdraw a published build of a release through the emitter: set "
            "its withdrawn flag in the repository's releases.json. Its folder "
            "stays; it can no longer be made current, and the loader loads it "
            "only when build= pins it. The current build cannot be withdrawn: "
            "make another build current first."
        ),
    )
    parser.add_argument("repository", help="The Hugging Face dataset repository.")
    parser.add_argument("release", help="The release, as releases.json names it.")
    parser.add_argument("build", help="The build to withdraw: its folder's name.")
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=WITHDRAWAL_WAIT_SECONDS,
        help=(
            "How long to wait for the change to land or be refused (default "
            f"{WITHDRAWAL_WAIT_SECONDS:.0f})."
        ),
    )
    return parser


def withdraw_main(argv: list[str] | None = None) -> int:
    """``microcosm-withdraw-release-build``: 0 when the build is withdrawn.

    A withdrawal refused before any emitter starts (offline, pointer files,
    a name the interface refuses) prints the reason and returns 1, as does
    one the write-access check or the release writer refuses.
    """
    args = _withdraw_parser().parse_args(argv)
    try:
        outcome = withdraw_release_build(
            args.repository,
            args.release,
            args.build,
            wait_seconds=args.wait_seconds,
        )
    except (ValueError, FileNotFoundError) as error:
        print(f"refusing to withdraw: {error}", file=sys.stderr)
        return 1
    print(json.dumps(outcome.as_json(), indent=2))
    print(outcome.explanation(), file=sys.stderr)
    return 0 if outcome.withdrawn else 1


@dataclass(frozen=True)
class WriteAccessCheck:
    """One result of the drivers' start check: its name, whether it passed,
    and what it found."""

    name: str
    ok: bool
    detail: str


def _error_detail(error: BaseException) -> str:
    message = " ".join(str(error).split())
    return (
        f"{type(error).__name__}: {message[:300]}" if message else type(error).__name__
    )


def _release_repository(release: str) -> str:
    """The repository a release's builds upload to: its registry entry's
    ``hf_repo``, and the US national release's for the reported-receipt donor
    release, which has no registry entry."""

    from microcosm.data import registry
    from microcosm.data.contract import (
        US_NATIONAL_RELEASE_ID,
        US_RECEIPT_DONOR_RELEASE_ID,
    )

    if release == US_RECEIPT_DONOR_RELEASE_ID:
        release = US_NATIONAL_RELEASE_ID
    return registry.spec_for_release(release).hf_repo


def _run_repositories(
    releases: tuple[str, ...], *, staging: bool, upload: bool
) -> list[str]:
    """The repositories a run of ``releases`` writes, each once: for each
    release, its release repository when it uploads
    (:func:`_release_repository`), then its staging repository when it
    stages (``build_folder_staging.staging_repository``)."""

    # build_folder_staging imports this module.
    from microcosm.build.build_folder_staging import staging_repository

    repositories: list[str] = []
    for release in releases:
        for used, repository_of in (
            (upload, _release_repository),
            (staging, staging_repository),
        ):
            if not used:
                continue
            repository = repository_of(release)
            if repository not in repositories:
                repositories.append(repository)
    return repositories


def release_write_access_checks(
    releases: tuple[str, ...] | list[str], *, staging: bool, upload: bool
) -> list[WriteAccessCheck]:
    """Whether the builder's own token writes each repository a run uses.

    The repositories are, for each release, its registry entry's ``hf_repo``
    when the run uploads and its staging repository when it stages
    (``build_folder_staging.staging_repository``), each checked once, in that
    order; the reported-receipt donor release, which has no registry entry,
    uses the US national release's repositories; with none, this returns no check and starts
    nothing. ``HF_TOKEN`` unset fails ``HF_TOKEN``, naming the repositories;
    an offline Hub (``HF_HUB_OFFLINE`` or ``TRANSFORMERS_OFFLINE``) fails
    ``Hugging Face online`` before any emitter starts. Otherwise one emitter
    (``telemetry_emitter.start_bundle_emitter``, looked up when called) runs
    the emitter's write-access check for each repository, as check
    ``write <repository>``, refusing a write scope the Hub doesn't describe,
    and is closed; an emitter older than the minimum fails each, naming the
    upgrade command, and an exception fails ``Hugging Face reachable``.
    Nothing is written: the emitter reads the repository's head and the
    token's description. Starting it does resume hand-overs that earlier
    commands on this machine left queued, as every emitter start does.
    """

    repositories = _run_repositories(tuple(releases), staging=staging, upload=upload)
    if not repositories:
        return []
    if not os.environ.get("HF_TOKEN"):
        return [
            WriteAccessCheck(
                "HF_TOKEN",
                False,
                "export HF_TOKEN, the builder's own Hugging Face token, which "
                "stages, uploads and promotes the build: it must write "
                + ", ".join(repositories),
            )
        ]
    if hub_offline():
        return [
            WriteAccessCheck(
                "Hugging Face online",
                False,
                "unset HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE: the emitter "
                "could not upload",
            )
        ]
    checks: list[WriteAccessCheck] = []
    try:
        emitter = telemetry_emitter.start_bundle_emitter()
        try:
            for repository in repositories:
                problem = write_access_problem(
                    emitter,
                    repository,
                    action="the build's staging and upload",
                    unread_scope="refuse",
                )
                checks.append(
                    WriteAccessCheck(
                        f"write {repository}",
                        problem is None,
                        problem or "the emitter's write-access check passed",
                    )
                )
        finally:
            emitter.close()
    except Exception as error:  # noqa: BLE001 - every failure is a refusal
        checks.append(
            WriteAccessCheck("Hugging Face reachable", False, _error_detail(error))
        )
    return checks


def _check_write_access_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="microcosm-check-release-write-access",
        description=(
            "Check, before a build starts, that the builder's own Hugging Face "
            "token (HF_TOKEN) writes each release and staging repository the "
            "dataset registry names for the given releases. Writes nothing. "
            "Exits 0 when every check passed and 1 otherwise."
        ),
    )
    parser.add_argument(
        "--release",
        action="append",
        required=True,
        help="A release the run builds, as the dataset registry names it.",
    )
    parser.add_argument(
        "--no-staging",
        action="store_true",
        help="The run stages nothing: don't check the staging repositories.",
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="The run uploads nothing: don't check the release repositories.",
    )
    return parser


def check_write_access_main(argv: list[str] | None = None) -> int:
    """``microcosm-check-release-write-access``: one line per check (``ok`` or
    ``refused``, its name and what it found); 0 when every check passed."""

    args = _check_write_access_parser().parse_args(argv)
    try:
        checks = release_write_access_checks(
            tuple(args.release), staging=not args.no_staging, upload=not args.no_upload
        )
    except ValueError as error:
        print(f"refused release: {error}")
        return 1
    for check in checks:
        print(f"{'ok' if check.ok else 'refused'} {check.name}: {check.detail}")
    return 0 if all(check.ok for check in checks) else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="microcosm-publish-release-build",
        description=(
            "Publish a build of a release whose builds publish into their own "
            "folders (the UK national and dense releases, each UK local-area "
            "release the dataset registry names, the US releases and BE's "
            "releases) through the emitter, or make a published build current. "
            + TAGGED_RELEASE_ADVICE
        ),
    )
    parser.add_argument("release_dir", type=Path, help="The local release directory.")
    parser.add_argument(
        "--repo-id",
        help=(
            "The Hugging Face dataset repository; it must be the one the "
            "release manifest's artifacts name, which is the default."
        ),
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help="Where artifacts not in the release directory are, such as the H5.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--make-current",
        action="store_true",
        help=(
            "Make the build the release's current build when it is published. "
            "A build of a release whose builds are verified is made current "
            "without it when its verification report allows it, and is "
            "refused with it when the report does not."
        ),
    )
    action.add_argument(
        "--promote",
        action="store_true",
        help=(
            "Make the build this directory's release manifest names the "
            "release's current build, as microcosm-promote-release-build "
            "<repository> <release> <build> does; only those names are read "
            "from the directory (refused for a compatibility recertification)."
        ),
    )
    parser.add_argument(
        "--forced-reason",
        help=(
            "With --promote only: why the build is made current although its "
            "verification report does not allow it, as "
            "microcosm-promote-release-build --forced-reason takes it; it is "
            "written into the release commit's description on the Hub."
        ),
    )
    action.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Check and simulate the build and list what would be published; "
            "start no emitter."
        ),
    )
    parser.add_argument(
        "--wait-seconds",
        type=float,
        help=(
            "How long to wait for the change to land or be refused (default "
            f"{PUBLICATION_WAIT_SECONDS:.0f} for a publication, "
            f"{PROMOTION_WAIT_SECONDS:.0f} for a promotion)."
        ),
    )
    parser.add_argument(
        "--parent-h5",
        type=Path,
        help="A source enrichment's exact parent H5, which its contract replays.",
    )
    parser.add_argument(
        "--compatibility-wheel",
        action="append",
        type=Path,
        default=[],
        help=(
            "An exact tested wheel a source enrichment's contract replays its "
            "loader under; repeat for each package."
        ),
    )
    parser.add_argument(
        "--allow-incomplete-reform-validation",
        action="store_true",
        help=(
            "Publish a build without a record of its own checks (one made "
            "before builds ran them, or a US certification its final checks "
            "refused) even if reform_validation.json records that its "
            "out-of-sample reforms were skipped, or is missing from a US "
            "national or evidence calibration build. Refused for a build "
            "whose checks ran when it finished, which recorded its "
            "overrides. For a US certification its final checks refused, "
            "publication records the checks with the overrides given."
        ),
    )
    parser.add_argument(
        "--require-collector-record",
        action="store_true",
        help=(
            "When the change makes the build current, exit "
            f"{COLLECTOR_RECORD_MISSING_EXIT} unless the collector accepted its "
            "releases-record submission within the wait, naming the command "
            "that sends the record again from a build machine. For a run whose "
            "emitter's event queue file is deleted when the run ends, such as "
            "a UK run on Modal; the build stays uploaded and current."
        ),
    )
    parser.add_argument(
        "--allow-missing-staging",
        action="store_true",
        help=(
            "Publish a build without a record of its own checks even if it "
            "recorded progress uploads, or its certification's, that never "
            "reached the staging repository. Refused for a build whose checks "
            "ran when it finished. For a US certification its final checks "
            "refused, publication records the checks with the overrides "
            "given. A build that declared --no-staging publishes without the "
            "flag."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """``microcosm-publish-release-build``: 0 when the change did what it asked.

    A build that fails its checks (the release contract, a file whose bytes
    differ, another repository) is refused with the reason and status 1,
    before any emitter starts. A build whose manifest records its own checks
    (``microcosm.data.build_checks``) refused an incomplete reform
    validation and progress uploads that never arrived, and ran the
    contract's data checks, when it finished, so only the contract's upload
    checks run here. A build without that record (one made before builds
    recorded their own checks, or a US certification its final checks
    refused, which keeps its manifests) gets all of them here, and
    ``--allow-incomplete-reform-validation`` and ``--allow-missing-staging``
    lift the reform-validation and staging refusals for it; they are refused
    for a build whose checks ran. For the US certification, publication
    (not the preflight) then writes the record of those checks into its
    build manifest, with every override certification and this command were
    given, before it lists the files, and a retry after a failed hand-over
    may be given the overrides that record lists. A change is refused, too, while
    ``HF_HUB_OFFLINE`` or ``TRANSFORMERS_OFFLINE`` is set or while the
    repository still has ``latest*.json`` pointer files. A change the
    emitter's write-access check refuses is handed nothing and exits 1 with
    the reason. A build its simulation refuses prints the simulation and
    exits 1 before anything is handed over, and a change whose check after
    the hand-over fails exits 1 and undoes nothing. For a release whose builds
    are verified, a folder whose verification report is missing, differs from
    its files, disagrees with its check results, is not a release candidate's
    or failed its build group is refused with status 1 before anything is
    handed over, as is a
    ``--make-current`` the report does not allow; an upload the report keeps
    from making its build current exits 0 with ``not_current_reason``
    (:func:`publish_release_build`). With
    ``--require-collector-record``, a change that made its build current
    exits ``COLLECTOR_RECORD_MISSING_EXIT`` (3) when the collector had not
    accepted its ``releases-record`` submission when the wait ended, naming
    ``microcosm-promote-release-build <repository> <release> <build>``, which
    sends the record again from a build machine while ``releases.json`` still
    names the build as current; the build stays uploaded and current.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    release_dir: Path = args.release_dir
    if not publishes_to_build_folder(release_dir.name):
        parser.error(not_a_build_folder_release_reason(release_dir.name))
    if args.forced_reason is not None and not args.promote:
        parser.error("--forced-reason is given only with --promote")
    try:
        return _run(args)
    except SimulationRefusedError as refusal:
        _print_refused_simulation(refusal, "publish")
        return 1
    except (ValueError, FileNotFoundError) as error:
        print(f"refusing to publish: {error}", file=sys.stderr)
        return 1


def _claim_records(release_dir: Path) -> dict[str, Any]:
    """The compatibility records a build carries for whoever publishes it.

    ``narrowed_claims`` is a compatibility range an earlier certification
    narrowed back to an exact pin; ``claim_measurement`` is the model
    versions a declared compatibility range was measured against (a source
    enrichment's). Only records the build has are returned. Reading them
    refuses nothing: the release contract has already accepted or refused
    them.
    """
    from microcosm.data import source_enrichment

    narrowed = source_enrichment.recorded_narrowed_claims(release_dir)
    measurement = source_enrichment.recorded_claim_measurement(release_dir)
    records: dict[str, Any] = {}
    if narrowed:
        records["narrowed_claims"] = narrowed
    if measurement:
        records["claim_measurement"] = measurement
    return records


def _print_claim_records(records: Mapping[str, Any]) -> None:
    """Say a build's compatibility records on stderr, on the preflight and
    on publication, which needs no preflight first; the preflight's verdict
    on stdout carries them too."""
    if "narrowed_claims" in records:
        print(
            "note: this build records a compatibility narrowing from an "
            f"earlier certification: {json.dumps(records['narrowed_claims'])}",
            file=sys.stderr,
        )
    if "claim_measurement" in records:
        print(
            "note: this build declares a publisher compatibility range that "
            "certification measured against only the versions recorded here: "
            f"{json.dumps(records['claim_measurement'], sort_keys=True)}",
            file=sys.stderr,
        )


def _run(args: argparse.Namespace) -> int:
    release_dir: Path = args.release_dir
    if args.promote:
        outcome = promote_release_build(
            release_dir,
            repository=args.repo_id,
            wait_seconds=(
                PROMOTION_WAIT_SECONDS
                if args.wait_seconds is None
                else args.wait_seconds
            ),
            forced_reason=args.forced_reason,
        )
    else:
        refusal = publication_refusal(
            release_dir,
            allow_incomplete_reform_validation=args.allow_incomplete_reform_validation,
            allow_missing_staging=args.allow_missing_staging,
        )
        if refusal is not None:
            print(refusal, file=sys.stderr)
            return 1
        claim_records = _claim_records(release_dir)
        _print_claim_records(claim_records)
        if args.preflight_only:
            prepared = prepare_build_folder_release(
                release_dir,
                artifact_root=args.artifact_root,
                repository=args.repo_id,
                parent_h5=args.parent_h5,
                compatibility_wheels=tuple(args.compatibility_wheel),
            )
            verdict: dict[str, Any] = {
                "valid": True,
                "published": False,
                "release": prepared.release,
                "build": prepared.build,
                "repository": prepared.repository,
                "release_role": prepared.release_role,
                **claim_records,
            }
            if prepared.contract_warnings:
                verdict["contract_warnings"] = list(prepared.contract_warnings)
            simulation = _simulate_upload(prepared)
            verdict["simulation"] = simulation.as_json()
            print(json.dumps(verdict))
            print(simulation.summary(), file=sys.stderr)
            return 0
        outcome = publish_release_build(
            release_dir,
            repository=args.repo_id,
            artifact_root=args.artifact_root,
            make_current=args.make_current,
            parent_h5=args.parent_h5,
            compatibility_wheels=tuple(args.compatibility_wheel),
            wait_seconds=(
                PUBLICATION_WAIT_SECONDS
                if args.wait_seconds is None
                else args.wait_seconds
            ),
            allow_incomplete_reform_validation=args.allow_incomplete_reform_validation,
            allow_missing_staging=args.allow_missing_staging,
        )
    _print_outcome(outcome)
    if not outcome.succeeded:
        return 1
    if args.require_collector_record and outcome.wanted_current and outcome.current:
        problem = releases_record_problem(outcome.collector_receipt)
        if problem is not None:
            resend = shlex.join(
                [
                    "microcosm-promote-release-build",
                    outcome.repository,
                    outcome.release,
                    outcome.build,
                ]
            )
            print(
                f"error: build {outcome.build} of {outcome.release} is uploaded "
                "and current, but the collector has no record of it: "
                f"{problem}. Send the record again from a build machine, with the "
                "Hugging Face account that uploaded it (the collector refuses a "
                "copy another account sends), while releases.json still names "
                f"the build as current: {resend}",
                file=sys.stderr,
            )
            return COLLECTOR_RECORD_MISSING_EXIT
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
