"""Delete expired staged bundles from the staging repositories through the emitter.

Every ``staged_manifest.json`` Microcosm writes records when its bundle
expires (``expires_at``, :data:`microcosm.build.staging_dataset.STAGED_BUNDLE_RETENTION`
after it was staged). :func:`delete_expired_bundles` lists ``staged/<run ID>/``
in each staging repository, reads each bundle's ``expires_at``, and asks the
emitter to delete the folders whose time has passed
(``DeleteStagedBundle``). A bundle without a readable ``expires_at``, such as
one staged before bundles recorded it, is listed and kept: it is never
deleted by age. Each manifest is fetched from the Hub, never from the local
cache; one that is there but cannot be read is kept too, and makes the run
fail. With ``run_ids``, exactly the named bundles of one repository are
deleted, whatever their expiry.

The emitter deletes each folder in one commit, so a deletion can be undone
by reverting that commit; ``releases/`` cannot be reached, since a deletion
names only ``staged/``. The command checks that the emitter can write each
repository before it lists or deletes anything there, and waits for every
deletion to settle, up to a limit; a deletion still pending then counts as a
failure, and the next run asks for it again.

``microcosm-delete-expired-bundles`` (:func:`main`) starts a short-lived
emitter with only its Hugging Face module, deletes, prints one line per
bundle and exits 0 only when every selected bundle was deleted or was
already gone. The scheduled workflow ``.github/workflows/staged-bundle-cleanup.yml``
runs it every day.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from microcosm_emitter_interface import DeleteStagedBundle

from microcosm.build.country_spec import load_country_spec
from microcosm.build.staging_dataset import (
    RECEIPT_POLL_SECONDS,
    hub_offline,
    write_access_problem,
)
from microcosm.build.staging_storage import (
    STAGED_BUNDLE_INVENTORY,
    STAGED_BUNDLE_PREFIX,
    HuggingFaceDatasetStorage,
    StagedBundleListing,
)
from microcosm.build.telemetry_emitter import emitter_problem, start_bundle_emitter
from microcosm.data.registry import REGISTRY

__all__ = [
    "DEFAULT_WAIT_SECONDS",
    "DELETING_EMITTER_VERSION",
    "BundleOutcome",
    "CleanupOutcome",
    "default_repositories",
    "delete_expired_bundles",
    "main",
]

#: How long the command waits for deletions to settle: the emitter spaces
#: commits to one repository about 10 seconds apart, so 100 expired bundles
#: take about 17 minutes.
DEFAULT_WAIT_SECONDS = 1800.0
#: The first ``microcosm-emitter`` release that deletes staged bundles; an
#: older one answers every deletion ``unavailable``.
DELETING_EMITTER_VERSION = "0.24.0"
#: The countries whose staging repositories, as the dataset registry names
#: them, the job cleans by default, beside Belgium's.
_DEFAULT_COUNTRIES = frozenset({"us", "uk"})
#: Receipt statuses after which a deletion changes no more.
_FINAL = frozenset({"deleted", "already_absent", "refused", "failed"})
#: Outcomes a successful run may end with.
_SUCCESSFUL = frozenset({"kept", "deleted", "already_absent"})
_RELEASE_NUMBER = re.compile(r"^(\d+)\.(\d+)\.(\d+)")

type Outcome = Literal[
    "kept",
    "pending",
    "unavailable",
    "deleted",
    "already_absent",
    "refused",
    "failed",
]


@dataclass(frozen=True)
class BundleOutcome:
    """What became of one bundle the command listed or was asked to delete.

    ``outcome`` is ``kept`` for a bundle not selected for deletion, else the
    status of its deletion's latest receipt; ``detail`` says why a bundle was
    kept, or holds the receipt's error code.
    """

    repository: str
    run_id: str
    expires_at: str | None
    outcome: Outcome
    detail: str | None = None

    def line(self) -> str:
        expiry = self.expires_at or "no expires_at"
        detail = "" if self.detail is None else f" ({self.detail})"
        return (
            f"{self.repository} {STAGED_BUNDLE_PREFIX}/{self.run_id}/ "
            f"expires {expiry}: {self.outcome}{detail}"
        )


@dataclass(frozen=True)
class CleanupOutcome:
    """Every bundle's outcome, and the problems that stopped a repository."""

    bundles: tuple[BundleOutcome, ...]
    problems: tuple[str, ...]

    @property
    def succeeded(self) -> bool:
        """No problem, and every bundle kept, deleted or already gone."""
        return not self.problems and all(
            bundle.outcome in _SUCCESSFUL for bundle in self.bundles
        )


@dataclass
class _Deletion:
    repository: str
    run_id: str
    expires_at: str | None
    handover_id: str | None
    receipt: Mapping[str, Any] | None

    @property
    def status(self) -> str:
        return "unavailable" if self.receipt is None else str(self.receipt["status"])

    @property
    def settled(self) -> bool:
        return self.status in _FINAL

    def outcome(self) -> BundleOutcome:
        code = None if self.receipt is None else self.receipt.get("error_code")
        return BundleOutcome(
            repository=self.repository,
            run_id=self.run_id,
            expires_at=self.expires_at,
            outcome=self.status,  # type: ignore[arg-type]
            detail=code if isinstance(code, str) else None,
        )


def default_repositories() -> list[str]:
    """The US and UK staging repositories, as the dataset registry names them,
    and Belgium's, which its release contract names: the registry has no
    entry for a Belgian release."""

    return sorted(
        {
            spec.staged_bundle_repo
            for spec in REGISTRY.values()
            if spec.country in _DEFAULT_COUNTRIES
        }
        | {load_country_spec("be").release_contract.staging_repo}
    )


def _hub_api() -> Any:
    """The Hugging Face API the listing reads with (test seam; None: ``HfApi()``)."""

    return None


def _start_bundle_emitter() -> Any:
    """This command's own short-lived emitter (test seam)."""

    return start_bundle_emitter()


def _now() -> datetime:
    """The time expiries are compared with (test seam)."""

    return datetime.now(UTC)


def _version_problem(emitter: Any) -> str | None:
    version = getattr(emitter, "emitter_version", None)
    found = _RELEASE_NUMBER.match(version) if isinstance(version, str) else None
    minimum = tuple(int(part) for part in DELETING_EMITTER_VERSION.split("."))
    if found is not None and tuple(int(part) for part in found.groups()) >= minimum:
        return None
    reported = "no version" if version is None else f"version {version}"
    return (
        f"the running emitter reports {reported}, and deleting staged bundles "
        f"needs microcosm-emitter {DELETING_EMITTER_VERSION} or later; upgrade it "
        f"with `uv tool install --upgrade 'microcosm-emitter>={DELETING_EMITTER_VERSION}'`"
    )


def _selected(
    listings: Sequence[StagedBundleListing],
    *,
    now: datetime,
    run_ids: Sequence[str] | None,
) -> tuple[list[tuple[str, str | None]], list[tuple[StagedBundleListing, str]]]:
    """The bundles to delete, by run ID and expiry, and those kept, with why."""

    if run_ids is not None:
        expiries = {listing.run_id: listing.expires_at for listing in listings}
        return [(run_id, expiries.get(run_id)) for run_id in run_ids], []
    doomed: list[tuple[str, str | None]] = []
    kept: list[tuple[StagedBundleListing, str]] = []
    for listing in listings:
        expiry = listing.expiry
        if expiry is None:
            if listing.manifest_read:
                reason = "no expires_at in its staged manifest"
            elif listing.read_error is None:
                reason = "no staged manifest"
            else:
                reason = "its staged manifest cannot be read"
            kept.append((listing, reason))
        elif expiry < now:
            doomed.append((listing.run_id, listing.expires_at))
        else:
            kept.append((listing, "not expired"))
    return doomed, kept


def _queue(emitter: Any, repository: str, run_id: str, expires_at: str | None):
    try:
        request = DeleteStagedBundle(repository=repository, run_id=run_id)
    except ValueError as error:
        return _Deletion(
            repository=repository,
            run_id=run_id,
            expires_at=expires_at,
            handover_id=None,
            receipt={"status": "refused", "error_code": str(error)},
        )
    return _Deletion(
        repository=repository,
        run_id=run_id,
        expires_at=expires_at,
        handover_id=request.handover_id(),
        receipt=emitter.delete_staged_bundle(request, wait_seconds=0),
    )


def _settle(
    deletions: Iterable[_Deletion],
    emitter: Any,
    *,
    wait_seconds: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> None:
    """Read each unsettled deletion's receipt until all settle or the wait ends.

    Every unsettled deletion is read at least once, so an ``unavailable``
    answer to the deletion itself is followed by its receipt even with no
    wait.
    """

    waiting = [deletion for deletion in deletions if not deletion.settled]
    deadline = clock() + wait_seconds
    while waiting:
        for deletion in waiting:
            if deletion.handover_id is None:
                continue
            receipt = emitter.staged_bundle_deletion_receipt(deletion.handover_id)
            if receipt is not None:
                deletion.receipt = receipt
        waiting = [deletion for deletion in waiting if not deletion.settled]
        remaining = deadline - clock()
        if not waiting or remaining <= 0:
            return
        sleep(min(RECEIPT_POLL_SECONDS, remaining))


def delete_expired_bundles(
    repositories: Sequence[str],
    *,
    emitter: Any,
    now: datetime,
    run_ids: Sequence[str] | None = None,
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> CleanupOutcome:
    """Delete the staged bundles of ``repositories`` whose expiry is before ``now``.

    For each repository: checks that ``emitter`` can write it
    (:func:`~microcosm.build.staging_dataset.write_access_problem`), lists
    ``staged/<run ID>/`` with each bundle's ``expires_at``, and asks the
    emitter to delete those that have expired, or, with ``run_ids`` (one
    repository only), exactly the named bundles. Then it reads every
    deletion's receipt until each is ``deleted``, ``already_absent``,
    ``refused`` or ``failed``, or ``wait_seconds`` pass. Prints one line per
    bundle; a repository it cannot check or list, and a staged manifest that
    is there but cannot be read (its bundle is kept), are problems, printed
    to standard error, and the other bundles and repositories are still
    cleaned.

    Raises:
        ValueError: If ``now`` has no time zone, or ``run_ids`` names bundles
            in other than exactly one repository.
    """

    if now.tzinfo is None:
        raise ValueError("now must carry its time zone.")
    if run_ids is not None and len(repositories) != 1:
        raise ValueError("named bundles are deleted from exactly one repository.")
    clock = time.monotonic if clock is None else clock
    sleep = time.sleep if sleep is None else sleep
    problems: list[str] = []
    kept: list[BundleOutcome] = []
    deletions: list[_Deletion] = []

    problem = emitter_problem(emitter) or _version_problem(emitter)
    if problem is not None:
        problems.append(f"staged bundle deletion needs the emitter, but {problem}")
    else:
        for repository in repositories:
            problem = write_access_problem(
                emitter,
                repository,
                action="staged bundle deletion",
                emitter_task="the emitter, which deletes the bundles",
                proof="the first deletion",
            )
            if problem is not None:
                problems.append(problem)
                continue
            storage = HuggingFaceDatasetStorage(repository, api=_hub_api())
            try:
                listings = storage.list_staged_bundles()
            except Exception as error:  # any failure stops only this repository
                problems.append(
                    f"could not list {STAGED_BUNDLE_PREFIX}/ in {repository} "
                    f"({type(error).__name__}: {error})"
                )
                continue
            doomed, kept_here = _selected(listings, now=now, run_ids=run_ids)
            problems.extend(
                f"could not read {STAGED_BUNDLE_PREFIX}/{listing.run_id}/"
                f"{STAGED_BUNDLE_INVENTORY} in {repository} ({listing.read_error}), "
                "so its bundle's expiry is unknown and the bundle is kept"
                for listing, _reason in kept_here
                if listing.read_error is not None
            )
            kept.extend(
                BundleOutcome(
                    repository=repository,
                    run_id=listing.run_id,
                    expires_at=listing.expires_at,
                    outcome="kept",
                    detail=reason,
                )
                for listing, reason in kept_here
            )
            deletions.extend(
                _queue(emitter, repository, run_id, expires_at)
                for run_id, expires_at in doomed
            )
        _settle(deletions, emitter, wait_seconds=wait_seconds, clock=clock, sleep=sleep)

    bundles = sorted(
        [*kept, *(deletion.outcome() for deletion in deletions)],
        key=lambda bundle: (repositories.index(bundle.repository), bundle.run_id),
    )
    for bundle in bundles:
        print(bundle.line(), flush=True)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr, flush=True)
    return CleanupOutcome(bundles=tuple(bundles), problems=tuple(problems))


def _wait_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number of seconds") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("must be a finite, nonnegative number")
    return seconds


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="microcosm-delete-expired-bundles",
        description=(
            "Delete the staged bundles (staged/<run ID>/) whose staged manifest's "
            "expires_at has passed, through a short-lived emitter. A bundle "
            "without an expiry is listed and kept."
        ),
    )
    parser.add_argument(
        "--repository",
        action="append",
        dest="repositories",
        metavar="OWNER/NAME",
        help=(
            "A Hugging Face dataset repository to clean; repeat for more "
            "(default: the US, UK and BE staging repositories)."
        ),
    )
    parser.add_argument(
        "--run-id",
        action="append",
        dest="run_ids",
        metavar="RUN_ID",
        help=(
            "Delete exactly this bundle, whatever its expiry; repeat for more. "
            "Needs exactly one --repository."
        ),
    )
    parser.add_argument(
        "--wait-seconds",
        type=_wait_seconds,
        default=DEFAULT_WAIT_SECONDS,
        help=(
            "How long to wait for the deletions to settle "
            f"(default {DEFAULT_WAIT_SECONDS:g}). A deletion still pending then "
            "counts as a failure."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """``microcosm-delete-expired-bundles``: 0 once every selected bundle is gone.

    Exits 0 when every bundle it selected was deleted or was already absent
    (bundles it keeps don't count), and 1 when a repository could not be
    checked or listed, a staged manifest that is there could not be read, a
    deletion was refused or failed, or one had not settled when the wait
    ended. With ``HF_HUB_OFFLINE`` or
    ``TRANSFORMERS_OFFLINE`` set it exits 1 before starting an emitter.
    """

    parser = _parser()
    args = parser.parse_args(argv)
    repositories = list(dict.fromkeys(args.repositories or default_repositories()))
    run_ids = None if args.run_ids is None else list(dict.fromkeys(args.run_ids))
    if run_ids is not None and (args.repositories is None or len(repositories) != 1):
        parser.error("--run-id needs exactly one --repository")
    if hub_offline():
        print(
            "error: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE is set, so the emitter "
            "cannot reach the Hub; unset it.",
            file=sys.stderr,
        )
        return 1
    emitter = _start_bundle_emitter()
    try:
        outcome = delete_expired_bundles(
            repositories,
            emitter=emitter,
            now=_now(),
            run_ids=run_ids,
            wait_seconds=args.wait_seconds,
        )
    finally:
        emitter.close()
    return 0 if outcome.succeeded else 1
