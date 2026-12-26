"""Stage a finished UK rowwise candidate run, by default where its release names.

The build driver stages its bundle at the end of every run; this command
covers the other cases: a run whose upload failed or was still queued
(recorded as ``staged_dataset.status == "failed"`` in its manifest), a run
that kept its bundle local, and a run built before the staged-dataset lane
existed. It hands over exactly what the driver would have: every file the
manifest registers as an output, the manifest itself, ``staged_manifest.json``
and ``sha256sums.txt``, which the emitter commits in one commit under
``staged/<run_id>/``. The command starts a short-lived emitter of its own,
with only its Hugging Face module, and waits for its first upload attempt,
for up to three hours by default (``--wait-seconds``). Once the upload has
landed it waits up to ten more minutes for the collector to accept the
bundle's submissions. When it stops waiting it closes its emitter, which
abandons an upload still running; the next emitter started on the machine
retries it.

When the manifest names the build's own hand-over
(``staged_dataset_handover``) and this machine's emitter still holds it, the
command records that hand-over's outcome instead of handing over a second
bundle: a national build rewrites its build record after the hand-over, so a
bundle built again from the directory would differ from the one on the Hub.
It reads that hand-over's receipt first: one that landed is recorded wherever
the directory is now. It hands the directory over as a new job instead only
when a hand-over that has not landed can never finish: its files changed, or a
file it reads is gone from the paths its job names (the directory moved). The
emitter keeps retrying the abandoned job; Microcosm cannot cancel it.

A record that says the bundle landed is never replaced by a failure: a
manifest that records the outputs as handed over is left untouched. Where the
emitter does not hold the build's hand-over (another machine, or another user
or cache directory), a national directory's new hand-over comes back
``REMOTE_DIFFERS`` once the build's bundle is on the Hub, and the emitter
cannot say whether the folder holds this build's bundle; the command then
keeps the manifest's records and says so. A directory whose bytes differ from
the remote bundle is otherwise refused.

No UK program is registered with the Modal runner yet. A UK build run there
would stage nothing from its container: the runner sets ``HF_HUB_OFFLINE``, so
the build would record its bundle as ``local_only``. Once ``modal volume get``
has copied such a run back, ``--modal-receipt`` names the stage's receipt. The
receipt must be of a stage that finished, and the run directory must be inside
the run's copied-back state directory; both are checked before any output is
read. The receipt must list the build manifest and every output it registers,
at their paths under the state directory. Every output must have the receipt's
SHA-256 and size. So must the build manifest, unless its ``staged_dataset``
record is ``local_and_remote``, as an attempt to hand the directory over from
the workstation leaves it whenever it records its outcome in the manifest. The
command reads that mode from the manifest itself, so an edit that sets it also
ends the manifest's comparison. Edits to the manifest's other fields,
including which files the stage wrote it registers as outputs and under which
roles, are then not caught; an output whose bytes differ from the receipt's is
still refused. Every refusal comes before the command starts an emitter, and a
directory that passes is staged as above. The staged manifest and the checksum
file are not compared, because staging writes them again. With
``--local-only`` the command checks the directory and writes those two files
but leaves the build manifest as it is, so a manifest that still holds the
build's record is still compared by later runs with the receipt. Without
``--modal-receipt``, ``--local-only`` writes a ``local_only`` record into the
build manifest, which on a copied-back directory can make every later run with
the receipt refuse it; pass the receipt with ``--local-only`` there.

The hand-over names the build for the collector, as the build's own does
(``rowwise_staging.collector_provenance``). The build ID is the manifest's
``build_id`` (a national build's), else the ``release_id`` its local gate
report records (a dense build's), else ``--build-id``, which may not
contradict either, else the one build its Logbook rows name. Rows naming
more than one build stop the command before it starts an emitter, and a
directory with none of these is named by the run ID. Without ``--run-id``,
the bundle is staged under the run ID of the manifest's staged record, else
the one ``staged_manifest.json`` records, else the same build ID; so
``--local-only`` stops on those rows too. The release is the manifest's
``release_id``. The bundle goes to the repository the dataset registry names
for that release (``DatasetSpec.staged_bundle_repo``), unless ``--repo-id``
names another, or the manifest records a staging of this run ID that the
command reuses: a landed staged record, or the build's hand-over record. A
run staged in the UK release repository before UK bundles moved to the UK
staging repository is then recorded or resumed there, not uploaded again. A
manifest with no ``release_id``, or one whose ``release_id``
names no UK release in the registry, stops the command before it starts an
emitter unless ``--repo-id`` is given, so a UK bundle never goes to another
country's repository by default.
The emitter, whose collector submissions are on, then submits the bundle's
calibration diagnostics and Orrery inputs to the collector once the commit
lands, and the command waits up to ten minutes for the collector to accept
them before it closes the emitter. A hand-over the command resumes keeps what
the build named, and its collector receipt is followed the same way.

Staging is not publication: ``releases/`` and ``releases.json`` are untouched.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import sys
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from microcosm.build.staging_dataset import (
    AT_BUILD_RECORD_KEY,
    DEFAULT_STAGED_DATASET_PREFIX,
    HANDOVER_RECORD_KEY,
    RESTAGE_WAIT_SECONDS,
    RETRYING_ERROR_CODES,
    SHA256SUMS_FILENAME,
    STAGED_MANIFEST_SCHEMA,
    StagedBundleHandOver,
    StagedDatasetBundle,
    StagedDatasetDelivery,
    StagedDatasetError,
    at_build_record,
    delivery_covers_bundle,
    handover_record,
    hub_offline,
    local_only_staged_dataset,
    recorded_handover,
    refresh_sha256sums_entry,
    resume_hand_over,
    stage_bundle,
    validate_staged_dataset_delivery,
    write_access_problem,
    write_sidecars,
)
from microcosm.build.telemetry_emitter import BundleEmitter, start_bundle_emitter
from microcosm.build.uk_runtime.national_build_folder import (
    national_artifacts_directory,
    national_build_files_directory,
)
from microcosm.build.uk_runtime.rowwise_cli import (
    BUILD_RECORD_FILENAME,
    SCORE_RECEIPT_FILENAME,
)
from microcosm.build.uk_runtime.rowwise_staging import (
    STAGED_DATASET_PHASES,
    collector_provenance,
)
from microcosm.data.registry import spec_for_release

# The Modal runner's receipt format lives beside this command, in tools/.
_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import modal_us_stage_plan as modal_plan  # noqa: E402

MANIFEST_FILENAME = "rowwise_candidate_manifest.json"


def _start_bundle_emitter() -> BundleEmitter:
    """This command's own emitter (test seam)."""

    return start_bundle_emitter()


def _wait_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number of seconds") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("must be a finite, nonnegative number")
    return seconds


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help=(
            "A finished build_uk_rowwise_candidate.py output directory (--out): "
            "a national build's folder, with its manifest in build/, or a "
            "dense build's directory."
        ),
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help=(
            "Hugging Face dataset repository that receives the bundle (default: "
            "the staged_bundle_repo the dataset registry names for the "
            "manifest's release_id, which must be a UK release, or the "
            "repository of a landed staged record or hand-over record of this "
            "run ID in the manifest)."
        ),
    )
    parser.add_argument(
        "--run-id",
        help=(
            "Staged run id; defaults to the manifest's staged_dataset.run_id, "
            "then the run_id staged_manifest.json records, then the build ID "
            "(see --build-id), then the directory name."
        ),
    )
    parser.add_argument(
        "--build-id",
        help=(
            "The build's attempt ID, which names the build for the collector "
            "and, without --run-id or a staged record, the run it is staged "
            "under. Defaults to the manifest's build_id, then the release_id "
            "its local gate report records, then the one build the Logbook "
            "rows name, then the run ID. Needed when the rows name more than "
            "one build and nothing else records one (it is not compared with "
            "the rows); refused when it differs from the one the directory "
            "records."
        ),
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help=(
            "Verify the bundle and write the sidecars (staged_manifest.json and "
            "sha256sums.txt) without uploading. Without --modal-receipt, also "
            "record the bundle as local_only in the build manifest; with it, "
            "leave the build manifest as it is. A directory whose manifest "
            "records a landed bundle is left unchanged. On a directory copied "
            "back from Modal, pass --modal-receipt too: the local_only record "
            "can make every later run with the receipt refuse the directory."
        ),
    )
    parser.add_argument(
        "--wait-seconds",
        type=_wait_seconds,
        default=RESTAGE_WAIT_SECONDS,
        help=(
            "How long to wait for the emitter's upload attempt before closing it "
            f"(default {RESTAGE_WAIT_SECONDS:g}: a 2.4 GB bundle at 2 Mbit/s). "
            "Closing the emitter abandons an upload still running; the next "
            "emitter started on this machine retries it. After an upload lands, "
            "the command also waits up to ten minutes for the collector."
        ),
    )
    parser.add_argument(
        "--modal-receipt",
        type=Path,
        help=(
            "The receipt of the Modal stage that wrote --run-dir, as "
            "`modal volume get` copies it back "
            "(modal-runs/<run_id>/receipts/<stage>-<utc>.json). Every output the "
            "manifest registers must be in it with the same SHA-256 and size, "
            "and so must the build manifest unless its staged_dataset record "
            "is local_and_remote. That mode is read from the manifest itself, "
            "so an edit that sets it is not caught; the outputs are still "
            "compared."
        ),
    )
    parser.add_argument(
        "--modal-state-root",
        type=Path,
        help=(
            "The copied-back state directory the receipt describes (default: "
            "the state directory beside the receipt's directory)."
        ),
    )
    args = parser.parse_args(argv)
    if args.modal_state_root is not None and args.modal_receipt is None:
        parser.error("--modal-state-root needs --modal-receipt")
    return args


def _logbook_build_ids(run_dir: Path) -> set[str]:
    """Every build ID the run directory's readable Logbook spool rows name."""

    named = set()
    for row_path in glob.glob(str(run_dir / "logbook-spool" / "*.json")):
        try:
            row = json.loads(Path(row_path).read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("build_id"):
            named.add(str(row["build_id"]))
    return named


def _gate_report_build_id(run_dir: Path, manifest: dict) -> str | None:
    """The attempt ID a dense build's local gate report records, if any.

    The report is a registered output of the bundle, and its ``release_id``
    is the build's attempt ID, which the dense release assembler checks
    against the Logbook row.
    """

    outputs = manifest.get("outputs")
    entry = outputs.get("local_gate_report") if isinstance(outputs, dict) else None
    if not isinstance(entry, dict) or not entry.get("path"):
        return None
    try:
        report = json.loads(
            (run_dir / PurePosixPath(str(entry["path"])).name).read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError):
        return None
    release_id = report.get("release_id") if isinstance(report, dict) else None
    return release_id if isinstance(release_id, str) and release_id else None


def _recorded_build_id(run_dir: Path, manifest: dict) -> str | None:
    """The build's attempt ID as the directory itself records it, if it does.

    A national manifest's ``build_id``, else the ``release_id`` a dense
    build's local gate report records.
    """

    recorded = manifest.get("build_id")
    if isinstance(recorded, str) and recorded:
        return recorded
    return _gate_report_build_id(run_dir, manifest)


def _build_id(run_dir: Path, manifest: dict, given: str | None = None) -> str | None:
    """The build's attempt ID, which names it for the collector, if anything does.

    ``--build-id`` where the directory records no build ID (it may not
    contradict one), else the recorded one, else the one build the Logbook
    rows name. A retried output directory keeps an earlier attempt's row
    beside the new one, and the spool names rows by digest, so rows that name
    more than one build stop the command. None when nothing names the build.
    """

    recorded = _recorded_build_id(run_dir, manifest)
    if given:
        if recorded is not None and given != recorded:
            raise SystemExit(
                f"error: --build-id {given} is not the build this directory "
                f"records ({recorded}); nothing was handed over."
            )
        return given
    if recorded is not None:
        return recorded
    named = _logbook_build_ids(run_dir)
    if len(named) > 1:
        raise SystemExit(
            f"error: the Logbook rows in {run_dir / 'logbook-spool'} name more "
            f"than one build ({', '.join(sorted(named))}) and nothing else in "
            "the directory records which built this bundle; pass --build-id "
            "with that build's attempt ID (with --local-only, --run-id also "
            "names the run). Nothing was handed over."
        )
    return next(iter(named), None)


def _sidecar_run_id(run_dir: Path) -> str | None:
    """The run ID the directory's ``staged_manifest.json`` records, if any.

    The build writes it before its hand-over, under the run ID it staged
    with (``--staging-run-id`` included), so it survives a build interrupted
    before the manifest gained its staged record.
    """

    try:
        sidecar = json.loads(
            (run_dir / "staged_manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if not isinstance(sidecar, dict) or sidecar.get("schema_name") != (
        STAGED_MANIFEST_SCHEMA
    ):
        return None
    run_id = sidecar.get("run_id")
    return run_id if isinstance(run_id, str) and run_id else None


def _default_run_id(
    run_dir: Path, manifest: dict, given_build: str | None, *, name: str | None = None
) -> str:
    """The run ID a bundle is staged under.

    The staged record's, else the one ``staged_manifest.json`` records, else
    the build's ID; a directory that names no build is staged under its own
    name (``name``, the build folder's for a national build).
    """

    staged = manifest.get("staged_dataset")
    if isinstance(staged, dict) and staged.get("run_id"):
        return str(staged["run_id"])
    return (
        _sidecar_run_id(run_dir)
        or _build_id(run_dir, manifest, given_build)
        or name
        or run_dir.name
    )


def _bundle_directories(run_dir: Path) -> tuple[Path, tuple[Path, ...]]:
    """The directory with the build manifest, and the others its outputs are in.

    A national build's ``--out`` is its build folder: the manifest and most
    outputs are in ``build/``, the dataset in ``artifacts/`` and the build
    record at the top (``national_build_folder``). A dense build's ``--out``
    holds them all.
    """

    files = national_build_files_directory(run_dir)
    if (files / MANIFEST_FILENAME).is_file():
        return files, (national_artifacts_directory(run_dir), run_dir)
    return run_dir, ()


def _located(
    name: str,
    run_dir: Path,
    elsewhere: tuple[Path, ...],
    *,
    in_receipt: Callable[[Path], bool] = lambda location: False,
) -> Path:
    """Where an output named ``name`` is: the first of the bundle's
    directories that holds it; else the first whose file ``in_receipt``
    accepts, which a copy-back check passes to accept the paths its receipt
    lists or marks as not copied back; else the manifest's own directory."""

    directories = (run_dir, *elsewhere)
    for directory in directories:
        if (directory / name).is_file():
            return directory / name
    for directory in directories:
        if in_receipt(directory / name):
            return directory / name
    return run_dir / name


def _rewrite_manifest(path: Path, manifest: dict) -> None:
    text = json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n"
    temporary = path.with_name(f".{path.name}.staging")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _destination(repo_id: str | None, manifest: Mapping[str, Any], run_id: str) -> str:
    """The repository a remote re-stage of ``run_id`` hands the bundle to.

    ``--repo-id`` when given (an empty value is refused). Otherwise the
    repository of a record of ``run_id`` the command reuses
    (:func:`_reused_repository`): a run handed over before UK bundles moved to
    the UK staging repository is recorded against the repository it went to,
    and staging it elsewhere would upload it again beside the build's own
    hand-over. Else the ``staged_bundle_repo`` the dataset registry names for
    the manifest's ``release_id``. A manifest
    that names no release, a release with no registry entry, or another
    country's release stops the command: a UK bundle is licensed data, and
    only ``--repo-id`` sends it elsewhere.
    """

    if repo_id is not None:
        repository = str(repo_id).strip()
        if not repository:
            raise SystemExit("error: --repo-id must be non-empty unless --local-only")
        return repository
    release = manifest.get("release_id")
    if not isinstance(release, str) or not release:
        raise SystemExit(
            f"error: {MANIFEST_FILENAME} records no release_id, so the dataset "
            "registry names no repository for the bundle; pass --repo-id"
        )
    try:
        spec = spec_for_release(release)
    except ValueError as exc:
        raise SystemExit(
            f"error: release_id {release!r} names no repository for the bundle "
            f"({exc}); pass --repo-id"
        ) from exc
    if spec.country != "uk":
        raise SystemExit(
            f"error: release_id {release!r} is a {spec.country.upper()} release, "
            "and a UK bundle is staged only where a UK release's registry entry "
            "names; pass --repo-id"
        )
    recorded = _reused_repository(manifest, run_id)
    if recorded is None:
        return spec.staged_bundle_repo
    if recorded != spec.staged_bundle_repo:
        print(
            f"note: {MANIFEST_FILENAME} records the bundle's staging in "
            f"{recorded}, so it is staged there; the dataset registry names "
            f"{spec.staged_bundle_repo} for release {release!r} now (pass "
            "--repo-id to stage it there instead).",
            file=sys.stderr,
            flush=True,
        )
    return recorded


def _reused_repository(manifest: Mapping[str, Any], run_id: str) -> str | None:
    """The repository of a record of ``run_id`` that a re-stage there reuses.

    A valid staged record of ``run_id`` that landed (the command keeps it),
    else a valid hand-over record of ``run_id`` (the command records or
    resumes that hand-over). None otherwise: a failed record, or one of
    another run ID, saves no upload, so the bundle goes where the registry
    names.
    """

    staged = _valid_record(manifest.get("staged_dataset"))
    if _landed(staged) and staged["run_id"] == run_id and staged["repository"]:
        return staged["repository"]
    handover = manifest.get(HANDOVER_RECORD_KEY)
    if isinstance(handover, Mapping) and isinstance(handover.get("repository"), str):
        if recorded_handover(
            manifest, repository=handover["repository"], run_id=run_id
        ):
            return handover["repository"]
    return None


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    folder = args.run_dir.expanduser().resolve()
    run_dir, elsewhere = _bundle_directories(folder)
    manifest_path = run_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise SystemExit(f"error: {manifest_path} is missing")
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes)
    except ValueError:
        raise SystemExit(f"error: {manifest_path} is not valid JSON") from None
    if not isinstance(manifest, dict):
        raise SystemExit(f"error: {manifest_path} must be a JSON object")
    run_id = args.run_id or _default_run_id(
        run_dir, manifest, args.build_id, name=folder.name
    )
    repository = (
        None if args.local_only else _destination(args.repo_id, manifest, run_id)
    )
    copied_back = (
        None
        if args.modal_receipt is None
        else _copied_back_stage(
            args.modal_receipt,
            state_root=args.modal_state_root,
            run_dir=run_dir,
            elsewhere=elsewhere,
            manifest=manifest,
            manifest_bytes=manifest_bytes,
        )
    )
    try:
        bundle = StagedDatasetBundle.from_manifest(
            run_dir,
            run_id=run_id,
            manifest_name=MANIFEST_FILENAME,
            output_directories=elsewhere,
            extra_summary={
                "dataset_households": (manifest.get("parameters") or {}).get(
                    "dataset_households"
                ),
                "release_posture": manifest.get("release_posture"),
            },
        )
    except StagedDatasetError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if copied_back is not None:
        problems = copied_back.output_problems(bundle)
        if problems:
            raise _copy_back_refusal(run_dir, problems)
    existing = _valid_record(manifest.get("staged_dataset"))
    handed_over = (
        None
        if repository is None
        else recorded_handover(manifest, repository=repository, run_id=run_id)
    )
    if delivery_covers_bundle(
        existing, bundle, repository=repository
    ) or _landed_as_handed_over(existing, handed_over, bundle):
        # Already on the Hub with these very outputs, or with the outputs the
        # build handed over: keep the record (its revision is the bundle's
        # commit) and touch nothing on disk.
        return _nothing_to_do(existing)
    # Whether the record is the outcome of the build's own hand-over.
    resumed = False
    if repository is None:
        if _landed(existing):
            return _keep_landed(existing, "--local-only does not replace it", 0)
        _write_sidecars(bundle, manifest, repository=None)
        local_only = local_only_staged_dataset(
            bundle, prefix=DEFAULT_STAGED_DATASET_PREFIX
        )
        if copied_back is not None:
            return _leave_the_copied_back_manifest(local_only)
        staged = StagedBundleHandOver(local_only)
    else:
        if hub_offline():
            raise SystemExit(
                "error: HF_HUB_OFFLINE is set, so the emitter cannot upload the "
                "bundle; unset it, or pass --local-only."
            )
        build_id = _build_id(run_dir, manifest, args.build_id)
        if build_id is None:
            print(
                f"note: nothing in {run_dir} records the build's attempt ID, so "
                f"the bundle names the build by its run ID, {run_id}; pass "
                "--build-id to name another.",
                file=sys.stderr,
                flush=True,
            )
            build_id = run_id
        try:
            provenance = collector_provenance(manifest, build_id=build_id)
        except ValueError as exc:
            raise SystemExit(
                f"error: the build ID {build_id!r} is not one the collector "
                f"accepts ({exc}); nothing was handed over."
            ) from exc
        print(
            f"staging {run_dir} to {repository} under "
            f"{bundle.remote_prefix(DEFAULT_STAGED_DATASET_PREFIX)}...",
            file=sys.stderr,
            flush=True,
        )
        emitter = _start_bundle_emitter()
        try:
            problem = write_access_problem(emitter, repository)
            if problem is not None:
                raise SystemExit(f"error: {problem}.")
            staged = None
            if handed_over is not None:
                staged = resume_hand_over(
                    bundle,
                    emitter=emitter,
                    record=handed_over,
                    repository=repository,
                    prefix=DEFAULT_STAGED_DATASET_PREFIX,
                    wait_seconds=args.wait_seconds,
                )
                resumed = staged is not None
            if staged is None:
                _write_sidecars(bundle, manifest, repository=repository)
                staged = stage_bundle(
                    bundle,
                    emitter=emitter,
                    repository=repository,
                    prefix=DEFAULT_STAGED_DATASET_PREFIX,
                    wait_seconds=args.wait_seconds,
                    earlier_files=None if handed_over is None else handed_over["files"],
                    collector=provenance,
                )
        finally:
            emitter.close()
    delivery = staged.delivery
    if _landed(existing) and not _landed(delivery):
        # The landed record stays; the attempt still failed.
        return _keep_landed(existing, f"this attempt ended {_describe(delivery)}", 1)
    if _landed(existing) and _same_bundle(existing, delivery):
        return _nothing_to_do(existing)
    if (
        not resumed
        and delivery["error_code"] == "REMOTE_DIFFERS"
        and handed_over is not None
        and handed_over["files"] != bundle.digests()
    ):
        # The folder may hold the build's own bundle; only the emitter that
        # holds the build's hand-over can say, so nothing here is replaced.
        print(
            f"the manifest keeps its staged dataset record "
            f"({_describe(existing)}) and the build's hand-over record.",
            file=sys.stderr,
            flush=True,
        )
        print(json.dumps(delivery, indent=2, sort_keys=True))
        return 1
    # Keep what the build recorded before replacing its record for the first
    # time (a manifest the build wrote already has it).
    if AT_BUILD_RECORD_KEY not in manifest and existing is not None:
        manifest[AT_BUILD_RECORD_KEY] = at_build_record(existing)
    manifest["staged_dataset"] = validate_staged_dataset_delivery(delivery)
    if _landed(delivery) or delivery["error_code"] in RETRYING_ERROR_CODES:
        # A hand-over the emitter holds replaces the record; one it settled
        # as a failure leaves the build's record for a later re-stage.
        record = handover_record(staged)
        if record is not None:
            manifest[HANDOVER_RECORD_KEY] = record
    # The emitter uploads an uncopied file from disk later; it keeps its bytes.
    if staged.may_rewrite(MANIFEST_FILENAME):
        _rewrite_manifest(manifest_path, manifest)
        if staged.may_rewrite(SHA256SUMS_FILENAME):
            refresh_sha256sums_entry(run_dir, MANIFEST_FILENAME)
    else:
        print(
            f"warning: {MANIFEST_FILENAME} stays as handed over: the emitter "
            "uploads it from disk; the delivery record is printed below.",
            file=sys.stderr,
            flush=True,
        )
    _note_unchanged_records(manifest.get(AT_BUILD_RECORD_KEY), delivery)
    print(json.dumps(delivery, indent=2, sort_keys=True))
    return 0 if delivery["status"] != "failed" else 1


class _CopiedBackStage:
    """A finished Modal stage's receipt, and where the run directory sits in it.

    ``root`` is the copied-back state directory, under which the receipt
    lists each file by its path. (A plain class: the tests load this command
    without registering it as a module, which a dataclass needs.)
    """

    def __init__(self, receipt: Mapping[str, Any], root: Path) -> None:
        self.receipt = receipt
        self.root = root

    def path(self, location: Path) -> str:
        """The receipt's path of the file at ``location``, under ``root``."""

        return PurePosixPath(*location.relative_to(self.root).parts).as_posix()

    def listed(self) -> dict[str, Mapping[str, Any]]:
        return {
            str(item.get("path")): item
            for item in self.receipt.get("outputs") or ()
            if isinstance(item, Mapping)
        }

    def output_problems(self, bundle: StagedDatasetBundle) -> list[str]:
        """Outputs whose measured SHA-256 or size differ from the receipt's.

        ``bundle`` has already measured each output; the receipt lists every
        one of them (``_copied_back_stage`` checked).
        """
        listed = self.listed()
        problems = []
        for output in bundle.files:
            path = self.path(output.path)
            entry = listed.get(path, {})
            if (
                entry.get("sha256") != output.sha256
                or entry.get("bytes") != output.bytes
            ):
                problems.append(
                    f"{path} is not the file the Modal stage wrote: its SHA-256 or "
                    "size differs from the receipt's"
                )
        return problems


def _copied_back_stage(
    receipt_path: Path,
    *,
    state_root: Path | None,
    run_dir: Path,
    elsewhere: tuple[Path, ...] = (),
    manifest: Mapping[str, Any],
    manifest_bytes: bytes,
) -> _CopiedBackStage:
    """Read the receipt and check what can be checked without reading outputs.

    The receipt must be of a stage that finished, and ``run_dir`` (resolved)
    must be inside the stage's state directory as copied back: by default
    ``state/`` beside the receipt's ``receipts/`` directory, as ``modal volume
    get`` leaves them, resolved as ``--modal-state-root`` is. The receipt must
    list the build manifest and every output it registers; the build manifest
    must also have the receipt's bytes unless its ``staged_dataset`` record is
    ``local_and_remote`` (:func:`_record_is_the_builds`). The command refuses
    otherwise, before any output is hashed.
    """

    receipt_path = receipt_path.expanduser()
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _copy_back_refusal(
            run_dir, [f"cannot read the Modal receipt {receipt_path}: {exc}"]
        ) from None
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("schema") != modal_plan.RECEIPT_SCHEMA
    ):
        raise _copy_back_refusal(
            run_dir, [f"{receipt_path} is not a {modal_plan.RECEIPT_SCHEMA} receipt"]
        )
    problems = modal_plan.receipt_status_problems(receipt)
    root = (
        receipt_path.resolve().parent.parent / "state"
        if state_root is None
        else state_root.expanduser()
    ).resolve()
    if not all(directory.is_relative_to(root) for directory in (run_dir, *elsewhere)):
        problems.append(
            f"{run_dir} is not inside the Modal run's state directory {root} "
            "(pass --modal-state-root)"
        )
        raise _copy_back_refusal(run_dir, problems) from None
    stage = _CopiedBackStage(receipt, root)
    listed = stage.listed()
    manifest_path = stage.path(run_dir / MANIFEST_FILENAME)
    manifest_entry = listed.get(manifest_path)
    if manifest_entry is None:
        problems.append(f"the receipt lists no {manifest_path}")
    elif _record_is_the_builds(manifest) and (
        manifest_entry.get("sha256") != hashlib.sha256(manifest_bytes).hexdigest()
        or manifest_entry.get("bytes") != len(manifest_bytes)
    ):
        problems.append(
            f"{manifest_path} is not the build manifest the Modal stage wrote: its "
            "SHA-256 or size differs from the receipt's"
        )
    not_mirrored = set(receipt.get("outputs_not_mirrored") or ())
    outputs = manifest.get("outputs")
    for entry in outputs.values() if isinstance(outputs, Mapping) else ():
        recorded = entry.get("path") if isinstance(entry, Mapping) else None
        name = PurePosixPath(str(recorded or "")).name
        if not name:
            continue  # The bundle refuses it.
        # A file no directory holds is named where the receipt records it:
        # a national build's dataset in artifacts/, not beside the manifest.
        location = _located(
            name,
            run_dir,
            elsewhere,
            in_receipt=lambda candidate: (
                stage.path(candidate) in listed or stage.path(candidate) in not_mirrored
            ),
        )
        path = stage.path(location)
        if path in not_mirrored and not location.is_file():
            problems.append(
                f"{path} was hashed in the Modal container but never copied to the "
                "runs volume (the receipt's outputs_not_mirrored), so no copy-back "
                "holds it"
            )
        elif path not in listed:
            problems.append(f"the receipt lists no {path}")
        elif not location.is_file():
            problems.append(
                f"the receipt lists {path}, which the copy-back does not hold: "
                f"{location} is missing"
            )
    if problems:
        raise _copy_back_refusal(run_dir, problems)
    return stage


def _record_is_the_builds(manifest: Mapping[str, Any]) -> bool:
    """Whether the build manifest is to be compared with the receipt.

    A build run with ``HF_HUB_OFFLINE``, as the Modal runner runs every build,
    records its bundle as ``local_only`` (``disabled`` with staging off), so
    any record but a ``local_and_remote`` one counts as the build's own. An
    attempt to hand the directory over from the workstation that records its
    outcome in the manifest writes a ``local_and_remote`` record, whether the
    bundle landed, failed or was refused. A bundle the emitter queued without
    copying the manifest leaves the manifest as handed over, with the
    receipt's bytes and the build's record. ``--local-only`` with
    ``--modal-receipt`` leaves the manifest as it is
    (:func:`_leave_the_copied_back_manifest`).

    This reads only ``staged_dataset.mode``, from the manifest itself, so a
    manifest edited to say ``local_and_remote`` is not compared either. No
    condition read from the manifest can tell such an edit from a record a
    hand-over wrote; every output it registers is still compared.
    """

    record = manifest.get("staged_dataset")
    return not isinstance(record, Mapping) or record.get("mode") != "local_and_remote"


def _leave_the_copied_back_manifest(local_only: Mapping[str, Any]) -> int:
    """``--local-only`` with ``--modal-receipt``: the sidecars are written, and
    the build manifest stays as it is.

    The ``local_only`` record differs from the manifest's whenever the build
    disabled its staged dataset, ``--run-id`` names another run id, a
    national build changed its outputs after recording its staged dataset,
    or a hand-over replaced the record. Writing it would leave a manifest
    that still counts as the build's (:func:`_record_is_the_builds`) without
    the receipt's bytes, which every later run with the receipt refuses.
    """
    print(
        "the build manifest is left unchanged for later runs with "
        "--modal-receipt; staged_manifest.json and "
        f"{SHA256SUMS_FILENAME} are written. The local_only record of the bundle, "
        "which the manifest does not get:",
        file=sys.stderr,
        flush=True,
    )
    print(json.dumps(local_only, indent=2, sort_keys=True))
    return 0


def _copy_back_refusal(run_dir: Path, problems: list[str]) -> SystemExit:
    return SystemExit(
        f"error: {run_dir} does not hold what the Modal stage wrote, so nothing is "
        "staged:\n" + "\n".join(f"  - {problem}" for problem in problems)
    )


def _write_sidecars(
    bundle: StagedDatasetBundle, manifest: dict, *, repository: str | None
) -> None:
    telemetry = manifest.get("staging_delivery")
    write_sidecars(
        bundle,
        repository=repository,
        prefix=DEFAULT_STAGED_DATASET_PREFIX,
        telemetry=(
            None
            if not isinstance(telemetry, dict)
            else {
                "repository": telemetry.get("configured_repository"),
                "prefix": (
                    None
                    if telemetry.get("run_id") is None
                    else f"runs/{telemetry['run_id']}"
                ),
                "mode": telemetry.get("mode"),
            }
        ),
    )


_LANDED = ("uploaded", "already_staged")


def _valid_record(value: Any) -> StagedDatasetDelivery | None:
    if not isinstance(value, Mapping):
        return None
    try:
        return validate_staged_dataset_delivery(value)
    except StagedDatasetError:
        return None


def _landed(record: Mapping[str, Any] | None) -> bool:
    return record is not None and record["status"] in _LANDED


def _same_bundle(existing: Mapping[str, Any], delivery: Mapping[str, Any]) -> bool:
    return all(
        existing[key] == delivery[key]
        for key in ("repository", "prefix", "run_id", "revision", "files")
    )


#: The outputs a national build changes after its hand-over: it rewrites the
#: build record and adds the score receipt.
_CHANGED_AFTER_HAND_OVER = frozenset({BUILD_RECORD_FILENAME, SCORE_RECEIPT_FILENAME})


def _landed_as_handed_over(
    existing: StagedDatasetDelivery | None,
    handed_over: Mapping[str, Any] | None,
    bundle: StagedDatasetBundle,
) -> bool:
    """Whether the record says the bundle the build handed over landed, and the
    directory still holds it.

    A national build rewrites its build record and adds its score receipt
    after the hand-over, so those may differ; every other output must still
    have the digest it was handed over with.
    """
    if (
        not _landed(existing)
        or handed_over is None
        or existing is None
        or existing["repository"] != handed_over["repository"]
        or existing["run_id"] != handed_over["run_id"]
        or existing["files"] != handed_over["files"]
    ):
        return False
    current = bundle.digests()
    names = (set(current) | set(handed_over["files"])) - _CHANGED_AFTER_HAND_OVER
    return all(
        (current.get(name) or {}).get("sha256")
        == (handed_over["files"].get(name) or {}).get("sha256")
        for name in names
    )


def _describe(record: Mapping[str, Any] | None) -> str:
    if record is None:
        return "none"
    code = record["error_code"]
    return record["status"] if code is None else f"{record['status']}, {code}"


def _nothing_to_do(existing: Mapping[str, Any]) -> int:
    print(
        f"already staged at {existing['repository']}/{existing['prefix']} "
        f"(revision {existing['revision']}); nothing to do.",
        file=sys.stderr,
        flush=True,
    )
    print(json.dumps(existing, indent=2, sort_keys=True))
    return 0


def _keep_landed(existing: Mapping[str, Any], why: str, status: int) -> int:
    """A landed record is never replaced by a failure or a local record.

    ``status`` is 0 when nothing was attempted (``--local-only``), and 1 when
    an attempt failed: the directory differs from the bundle that landed, or
    the stage went to another repository.
    """
    print(
        f"warning: the manifest says the bundle landed at {existing['repository']}/"
        f"{existing['prefix']} (revision {existing['revision']}); {why}, so the "
        "record stays.",
        file=sys.stderr,
        flush=True,
    )
    print(json.dumps(existing, indent=2, sort_keys=True))
    return status


def _note_unchanged_records(
    at_build: Mapping[str, Any] | None, delivery: Mapping[str, Any]
) -> None:
    """Say which of the build's records still say its bundle did not land.

    They hold what the build recorded (``staged_dataset_at_build``), never a
    re-stage's later code: the staging run's ``staged_dataset`` artifact and
    its ``dataset_staging`` event, unless the build disabled the staged
    dataset, and the Logbook row's phase.
    """
    if delivery["status"] not in _LANDED or not isinstance(at_build, Mapping):
        return
    status = at_build.get("status")
    if status in _LANDED or status not in STAGED_DATASET_PHASES:
        return
    code = at_build.get("error_code")
    recorded = status if code is None else f"{status} ({code})"
    phase = STAGED_DATASET_PHASES[status]
    staging_run = (
        ""
        if at_build.get("mode") == "disabled"
        else (
            "The build's staging run (its staged_dataset and fit_summary "
            "artifacts, which the dashboard reads, and its dataset_staging event) "
            f"still records {recorded}, and its "
        )
    )
    logbook = f"Logbook row still lists the phase {phase}"
    print(
        f"note: the manifest now records the bundle as {delivery['status']}. "
        + (staging_run + logbook if staging_run else f"The build's {logbook}")
        + ": a completed staging run accepts no changes, and a Logbook row is "
        "identified by the digest of its content and chained to the next row, so "
        "this command cannot change them.",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
