"""Stage a build folder of any release as one bundle through the emitter.

A build folder (``<out>/releases/<release>/``, as the US national, US
local-area and UK builders write it) lists every file it publishes in its
release manifest, with each file's role and SHA-256. :func:`stage_build_folder`
hands those files to the emitter as one staged bundle, with the build
manifest and two sidecars (``staged_manifest.json`` and ``sha256sums.txt``),
under ``staged/<run ID>/`` in the repository the release's dataset registry
entry names (``DatasetSpec.staged_bundle_repo``), or in the repository it is
given. It uses the same bundle, hand-over and delivery record as a UK build's
staging (:mod:`microcosm.build.staging_dataset`).

Staging is not publication: ``releases/`` and ``releases.json`` are never
written, so no release's current build changes. No release contract or check
runs: a build folder is staged whatever its checks found. The build folder is
never written: the sidecars and the delivery record (``staged_dataset.json``)
go into a sidecar folder outside it, by default ``<out>/staged/<run ID>/``.

``microcosm-stage-release-build`` (:func:`main`) starts a short-lived emitter
with only its Hugging Face module, stages the folder and prints the delivery
record. The hand-over names the build for the collector
(``release_publication.collector_provenance``), so the emitter submits the
bundle's calibration diagnostics there once its commit lands. The emitter
uploads with the machine's own Hugging Face credential, which must be able to
write the destination; the command checks that before it hands anything over.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from microcosm.build.release_publication import collector_provenance
from microcosm.build.staging_dataset import (
    DEFAULT_STAGED_DATASET_PREFIX,
    RESTAGE_WAIT_SECONDS,
    BundleEmitter,
    StagedDatasetBundle,
    StagedDatasetDelivery,
    hub_offline,
    local_only_staged_dataset,
    stage_bundle,
    write_access_problem,
    write_sidecars,
)
from microcosm.build.telemetry_emitter import start_bundle_emitter
from microcosm.data.registry import spec_for_release
from microcosm.data.release import build_folder_identity

__all__ = ["DELIVERY_RECORD_FILENAME", "main", "stage_build_folder"]

#: The delivery record written into the sidecar folder in every mode.
DELIVERY_RECORD_FILENAME = "staged_dataset.json"
#: The folder the builders write build folders in, under their output folder.
_RELEASES_FOLDER = "releases"


def _default_sidecar_dir(build_folder: Path | str, run_id: str) -> Path:
    """Where a build folder's sidecars go unless the caller names a folder.

    ``<out>/staged/<run ID>/`` for a build folder at ``<out>/releases/<release>/``,
    the layout every builder writes, else ``staged/<run ID>/`` beside the
    build folder. Never inside ``releases/``, whose every folder is read as a
    release.
    """

    folder = Path(build_folder).expanduser().resolve()
    parent = folder.parent
    out = parent.parent if parent.name == _RELEASES_FOLDER else parent
    return out / DEFAULT_STAGED_DATASET_PREFIX / run_id


def stage_build_folder(
    build_folder: Path | str,
    *,
    emitter: BundleEmitter | None,
    run_id: str | None = None,
    artifact_root: Path | str | None = None,
    sidecar_dir: Path | str | None = None,
    repository: str | None = None,
    local_only: bool = False,
    wait_seconds: float = RESTAGE_WAIT_SECONDS,
) -> StagedDatasetDelivery:
    """Stage ``build_folder`` as one bundle; return its delivery record.

    The run ID is ``run_id``, else the build's name; the sidecars go into
    ``sidecar_dir``, else ``<out>/staged/<run ID>/`` for a build folder at
    ``<out>/releases/<release>/`` (else ``staged/<run ID>/`` beside it). With ``local_only``,
    or while ``HF_HUB_OFFLINE`` or ``TRANSFORMERS_OFFLINE`` is set, the
    sidecars are written and the bundle is recorded as ``local_only``
    (``emitter`` may then be None). Otherwise the bundle goes to
    ``repository``, else the release's ``staged_bundle_repo``, once the
    emitter's write-access check passes, and the function waits at most
    ``wait_seconds`` for the emitter's first upload attempt. The delivery
    record is also written to ``staged_dataset.json`` in the sidecar folder.

    Raises:
        ValueError: For a problem found before the hand-over: a folder that
            is not a build-folder release named after its release, a file
            whose bytes differ from the release manifest, a repeated name, a
            file with one of the sidecar roles or a role the emitter refuses,
            an artifact entry without a bare file name, a role or a SHA-256,
            an unsafe run ID, an empty ``repository``, a sidecar folder inside
            the build folder or another build folder, directly under
            ``releases/`` or equal to the artifact root, a release with no
            registry entry when no ``repository`` is given, a build ID the
            collector interface refuses, or a destination the emitter cannot
            write. Every outcome of the hand-over is recorded in the
            delivery record instead.
        FileNotFoundError: If a file the release manifest lists is missing.
        OSError: If the sidecar folder or a file cannot be read or written.
    """

    if repository is not None and not repository.strip():
        raise ValueError("the repository named for the bundle is empty.")
    folder = Path(build_folder).expanduser().resolve()
    _repository, release, build = build_folder_identity(folder)
    staged_run_id = build if run_id is None else run_id
    sidecars = (
        _default_sidecar_dir(folder, staged_run_id)
        if sidecar_dir is None
        else Path(sidecar_dir).expanduser().resolve()
    )
    bundle = StagedDatasetBundle.from_build_folder(
        folder,
        run_id=staged_run_id,
        sidecar_dir=sidecars,
        artifact_root=artifact_root,
    )
    if local_only or hub_offline():
        if not local_only:
            print(
                "warning: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE is set, so the "
                f"bundle of {folder} stays on disk and is recorded as local_only.",
                file=sys.stderr,
                flush=True,
            )
        write_sidecars(
            bundle,
            repository=None,
            prefix=DEFAULT_STAGED_DATASET_PREFIX,
            telemetry=None,
        )
        delivery = local_only_staged_dataset(
            bundle, prefix=DEFAULT_STAGED_DATASET_PREFIX
        )
    else:
        try:
            provenance = collector_provenance(release, build)
        except ValueError as error:
            raise ValueError(
                f"the build ID {build!r} is not one the collector accepts "
                f"({error}); nothing was handed over."
            ) from error
        if repository is None:
            try:
                destination = spec_for_release(release).staged_bundle_repo
            except ValueError as error:
                raise ValueError(
                    f"{error} Name the bundle's repository (--repo-id)."
                ) from error
        else:
            destination = repository
        problem = write_access_problem(emitter, destination)
        if problem is not None:
            raise ValueError(problem)
        write_sidecars(
            bundle,
            repository=destination,
            prefix=DEFAULT_STAGED_DATASET_PREFIX,
            telemetry=None,
        )
        print(
            f"staging {folder} to {destination} under "
            f"{bundle.remote_prefix(DEFAULT_STAGED_DATASET_PREFIX)}...",
            file=sys.stderr,
            flush=True,
        )
        delivery = stage_bundle(
            bundle,
            emitter=emitter,
            repository=destination,
            prefix=DEFAULT_STAGED_DATASET_PREFIX,
            wait_seconds=wait_seconds,
            collector=provenance,
        ).delivery
    (sidecars / DELIVERY_RECORD_FILENAME).write_text(
        json.dumps(delivery, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return delivery


def _start_bundle_emitter() -> BundleEmitter:
    """This command's own short-lived emitter (test seam)."""

    return start_bundle_emitter()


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
        prog="microcosm-stage-release-build",
        description=(
            "Stage a build folder of any release as one bundle under "
            "staged/<run ID>/ in its release's staged-bundle repository, "
            "through a short-lived emitter. Nothing is published."
        ),
    )
    parser.add_argument(
        "build_folder",
        type=Path,
        help="The build folder, named after its release (<out>/releases/<release>).",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help=(
            "Where the artifacts the folder does not hold are read from, such "
            "as an H5 written beside the folder."
        ),
    )
    parser.add_argument(
        "--run-id",
        help="The staged run ID (default: the build's name).",
    )
    parser.add_argument(
        "--repo-id",
        help=(
            "The Hugging Face dataset repository that receives the bundle "
            "(default: the release's staged_bundle_repo in the dataset registry)."
        ),
    )
    parser.add_argument(
        "--sidecar-dir",
        type=Path,
        help=(
            "Where staged_manifest.json, sha256sums.txt and staged_dataset.json "
            "are written (default: <out>/staged/<run ID>/ for a folder at "
            "<out>/releases/<release>/). Never inside the build folder."
        ),
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help=(
            "Check the folder and write the sidecars without starting an "
            "emitter or uploading anything."
        ),
    )
    parser.add_argument(
        "--wait-seconds",
        type=_wait_seconds,
        default=RESTAGE_WAIT_SECONDS,
        help=(
            "How long to wait for the emitter's upload attempt before closing it "
            f"(default {RESTAGE_WAIT_SECONDS:g}: three hours). Closing the emitter "
            "abandons an upload still running; the next emitter started on this "
            "machine retries it."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """``microcosm-stage-release-build``: 0 once the bundle is staged or kept local.

    It prints the delivery record as JSON and exits 0 when the bundle was
    uploaded or already staged, or kept on disk with ``--local-only``, and 1
    otherwise. A problem found before the hand-over, or a file that cannot be
    read or written, prints ``error: <reason>`` and exits 1. With ``HF_HUB_OFFLINE`` or ``TRANSFORMERS_OFFLINE`` set and no
    ``--local-only``, it exits 1 before starting an emitter, which would
    inherit the setting and never upload.
    """

    args = _parser().parse_args(argv)
    if not args.local_only and hub_offline():
        print(
            "error: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE is set, so the emitter "
            "cannot upload the bundle; unset it, or pass --local-only.",
            file=sys.stderr,
        )
        return 1
    emitter = None if args.local_only else _start_bundle_emitter()
    try:
        delivery = stage_build_folder(
            args.build_folder,
            emitter=emitter,
            run_id=args.run_id,
            artifact_root=args.artifact_root,
            sidecar_dir=args.sidecar_dir,
            repository=args.repo_id,
            local_only=args.local_only,
            wait_seconds=args.wait_seconds,
        )
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if emitter is not None:
            emitter.close()
    print(json.dumps(delivery, indent=2, sort_keys=True))
    landed = delivery["status"] in ("uploaded", "already_staged")
    return 0 if landed or delivery["mode"] == "local_only" else 1
