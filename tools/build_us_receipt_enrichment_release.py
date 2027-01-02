#!/usr/bin/env python3
"""Package a qualified receipt child as a local source-enrichment candidate.

Takes the pinned national default (``populace-us-2024-spm-20260915``), its
reviewed release evidence, and the output of
``tools/build_us_acs_donor_receipt_qualification.py`` run on that parent, and
writes a ``source_enrichment`` release directory whose single microdata
artifact is the qualified child H5 (microcosm#978). It derives nothing: the
three receipt inputs, their preservation proof and their aggregate counts are
the qualification's, carried verbatim in its receipt, and the release contract
replays the exhaustive H5 comparison before this tool exposes anything.

The candidate is a new build of the receipt-qualified donor release
(``microcosm-us-2024-receipt-donor``), which is never the repository's
default: it is written to
``<output-dir>/releases/microcosm-us-2024-receipt-donor/`` with the child at
``<output-dir>/artifacts/microcosm_us_2024_receipt_qualified.h5``.
``--release-id`` is the new build's ID (``populace-us-2024-…``). Both
manifests name the release and the build, and the parent is named as a build
in the national release's folder.

It never calibrates. Without ``--compatibility-wheel`` it stops at the
candidate, whose compatibility is ``pending``; certification and publication
are then the existing ``python -m microcosm.data.source_enrichment --certify``
and ``microcosm-publish-release-build`` steps. Given the wheels, it certifies
the candidate, verifies, stages and uploads it, never making it current
(:mod:`microcosm.build.us_runtime.source_enrichment_publication`). See
``docs/us-reported-receipt-source-enrichment.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import inspect
import json
import os
import platform
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from microcosm.data import h5_boolean_append, h5_enrichment
from microcosm.data.build_folder_manifests import rewrite_release_dir
from microcosm.data.contract import ReleaseContractError
from microcosm.data.h5_enrichment import file_sha256
from microcosm.data.source_enrichment import (
    PARENT_BUILD_ID,
    RECEIPT_COLUMNS,
    RECEIPT_DATASET_FILENAME,
    RECEIPT_OPERATION,
    RECEIPT_PARENT_BUILD_ID,
    RECEIPT_PARENT_DATASET_SHA256,
    RECEIPT_PARENT_FILES,
    RECEIPT_QUALIFICATION_FILE,
    RECEIPT_RELEASE_ID,
    RECEIPT_RELEASE_PRODUCER_FILES,
    REPO_ID,
    SOURCE_ENRICHMENT_FILE,
    SOURCE_ENRICHMENT_RELEASE_TYPE,
    TAGGED_RECEIPT_DATASET_FILENAME,
    parent_reference,
    validate_source_enrichment_candidate,
)

#: The name the qualification gives the child of the pinned parent's
#: ``populace_us_2024.h5``. The builder reads the child under it and publishes
#: it as :data:`RECEIPT_DATASET_FILENAME`.
_QUALIFIED_CHILD_FILENAME = TAGGED_RECEIPT_DATASET_FILENAME
_ARTIFACT_KEY = RECEIPT_DATASET_FILENAME.removesuffix(".h5")
_PRODUCER_FILES = RECEIPT_RELEASE_PRODUCER_FILES


def _json_write(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    path.chmod(0o600)


def _producer_identity() -> dict:
    import h5py

    root = Path(__file__).resolve().parents[1]
    loaded = dict(
        zip(
            _PRODUCER_FILES,
            (
                __file__,
                h5_enrichment.__file__,
                h5_boolean_append.__file__,
                inspect.getsourcefile(validate_source_enrichment_candidate),
                inspect.getsourcefile(ReleaseContractError),
                inspect.getsourcefile(rewrite_release_dir),
            ),
            strict=True,
        )
    )
    for filename, actual in loaded.items():
        if actual is None or Path(actual).resolve() != (root / filename).resolve():
            raise ValueError(
                f"Producer must execute this checkout's {filename}; "
                "install this workspace's local shards first"
            )

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    return {
        "repository": "https://github.com/PolicyEngine/microcosm",
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "runtime": {
            "python": platform.python_version(),
            "hdf5": h5py.version.hdf5_version,
            **{
                package: metadata.version(package)
                for package in ("numpy", "h5py", "microcosm-data")
            },
        },
        "source_files_sha256": {
            filename: file_sha256(root / filename) for filename in _PRODUCER_FILES
        },
    }


def _read_qualification(qualification_dir: Path) -> tuple[bytes, dict, Path]:
    """Return the receipt's bytes, its parsed value and the child it names."""

    receipt_path = qualification_dir / RECEIPT_QUALIFICATION_FILE
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    if not isinstance(receipt, dict) or receipt.get("operation") != RECEIPT_OPERATION:
        raise ValueError(
            f"{RECEIPT_QUALIFICATION_FILE} is not a reported-receipt qualification"
        )
    parent = receipt.get("parent") if isinstance(receipt.get("parent"), dict) else {}
    if parent.get("sha256") != RECEIPT_PARENT_DATASET_SHA256:
        raise ValueError(
            "The qualification's parent is not the pinned national default "
            f"{RECEIPT_PARENT_BUILD_ID}"
        )
    dataset = receipt.get("dataset") if isinstance(receipt.get("dataset"), dict) else {}
    if dataset.get("filename") != _QUALIFIED_CHILD_FILENAME:
        raise ValueError(
            f"The qualified child must be named {_QUALIFIED_CHILD_FILENAME}: run "
            "the qualification on the parent as populace_us_2024.h5"
        )
    child = qualification_dir / _QUALIFIED_CHILD_FILENAME
    if not child.is_file() or file_sha256(child) != dataset.get("sha256"):
        raise ValueError("The qualified child H5 differs from its receipt")
    return receipt_bytes, receipt, child


def _place_artifact(child: Path, destination: Path) -> None:
    """Hard-link the child beside the release; copy only across devices.

    The qualified child is read-only and hundreds of megabytes, so a link
    avoids a second copy. The contract re-hashes the placed file either way.
    """

    try:
        os.link(child, destination)
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.ENOTSUP}:
            raise
        shutil.copyfile(child, destination)
        destination.chmod(0o400)


def _expose_without_overwrite(staging: Path, output_dir: Path) -> None:
    """Reserve ``output_dir`` with an exclusive mkdir, then rename onto it.

    ``rename(2)`` replaces a directory only while it is empty, so this never
    overwrites anything another process put there (the same exposure the
    qualification tool uses).
    """

    occupied = "Output appeared during the build; refusing to overwrite"
    try:
        os.mkdir(output_dir, 0o700)
    except FileExistsError:
        raise FileExistsError(occupied) from None
    try:
        os.rename(staging, output_dir)
    except OSError as exc:
        with contextlib.suppress(OSError):
            os.rmdir(output_dir)
        if exc.errno in {errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR}:
            raise FileExistsError(occupied) from exc
        raise


def build_candidate(
    *,
    parent_h5: Path,
    parent_release_dir: Path,
    qualification_dir: Path,
    output_dir: Path,
    release_id: str,
    built_at: str | None = None,
) -> dict:
    """Package, validate, then atomically expose a new local candidate.

    ``release_id`` is the new build's ID; the build is one of
    :data:`~microcosm.data.source_enrichment.RECEIPT_RELEASE_ID`.
    ``built_at`` is the time recorded as when the build was made, now unless
    given.
    """

    if built_at is None:
        built_at = datetime.now(UTC).isoformat()
    if (
        not release_id.startswith("populace-us-2024-")
        or Path(release_id).name != release_id
        or release_id in {PARENT_BUILD_ID, RECEIPT_PARENT_BUILD_ID}
        or "\\" in release_id
    ):
        raise ValueError("Choose a new bare US 2024 source-enrichment release ID")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError("Output directory already exists; choose a new candidate")
    if file_sha256(parent_h5) != RECEIPT_PARENT_DATASET_SHA256:
        raise ValueError(
            f"Only the exact pinned national default {RECEIPT_PARENT_BUILD_ID} "
            "can be the parent"
        )
    for destination, expected in RECEIPT_PARENT_FILES.items():
        source = parent_release_dir / destination.removeprefix("parent_")
        if file_sha256(source) != expected:
            raise ValueError(f"Parent evidence SHA-256 mismatch: {source.name}")
    receipt_bytes, receipt, child = _read_qualification(qualification_dir)
    producer_identity = _producer_identity()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".receipt-enrichment-", dir=output_dir.parent)
    )
    try:
        os.chmod(staging, 0o700)
        # Named after the release, as a build-folder release directory is.
        release_dir = staging / "releases" / RECEIPT_RELEASE_ID
        release_dir.mkdir(parents=True, mode=0o700)
        artifact_root = staging / "artifacts"
        artifact_root.mkdir(mode=0o700)
        candidate_h5 = artifact_root / RECEIPT_DATASET_FILENAME
        _place_artifact(child, candidate_h5)
        receipt_path = release_dir / RECEIPT_QUALIFICATION_FILE
        receipt_path.write_bytes(receipt_bytes)
        receipt_path.chmod(0o400)
        for destination in RECEIPT_PARENT_FILES:
            shutil.copyfile(
                parent_release_dir / destination.removeprefix("parent_"),
                release_dir / destination,
            )
            (release_dir / destination).chmod(0o400)
        dataset = {
            "filename": RECEIPT_DATASET_FILENAME,
            "sha256": receipt["dataset"]["sha256"],
        }
        report = {
            "schema_version": 1,
            "release_type": SOURCE_ENRICHMENT_RELEASE_TYPE,
            "operation": RECEIPT_OPERATION,
            # The national default is a build in the national release's folder.
            "parent": parent_reference(
                RECEIPT_PARENT_BUILD_ID,
                dataset_sha256=RECEIPT_PARENT_DATASET_SHA256,
                files=RECEIPT_PARENT_FILES,
            ),
            "dataset": dataset,
            "added_variables": [
                {"name": name, "entity": entity, "dtype": "bool"}
                for name, entity in RECEIPT_COLUMNS.items()
            ],
            # The qualification's own proof; the contract below recomputes it
            # from the actual parent and child H5 files and requires equality.
            "preservation": receipt["preservation"],
            "source": {
                "qualification_filename": RECEIPT_QUALIFICATION_FILE,
                "qualification_sha256": file_sha256(receipt_path),
            },
            "compatibility": {"status": "pending"},
        }
        _json_write(release_dir / SOURCE_ENRICHMENT_FILE, report)
        build = {
            "build_id": release_id,
            "release_type": SOURCE_ENRICHMENT_RELEASE_TYPE,
            "code": producer_identity,
            "dataset": dataset,
            "calibration": {
                "mode": "inherited",
                "parent_build_id": RECEIPT_PARENT_BUILD_ID,
                "diagnostics_sha256": RECEIPT_PARENT_FILES[
                    "calibration_diagnostics.json"
                ],
                "diagnostics_schema_version": 5,
            },
            "staging": {
                "enabled": False,
                "reason": "local source-enrichment candidate; no calibration",
            },
        }
        # Every evidence file is declared now, before the build manifest is
        # written: the build-folder publisher adds the build manifest itself
        # and refuses a file named twice.
        evidence = sorted(path for path in release_dir.iterdir() if path.is_file())
        _json_write(release_dir / "build_manifest.json", build)

        # Written in the tagged shape, then rewritten into the build-folder
        # layout below (no revision; each artifact gets its role).
        def artifact(path: Path, *, kind: str) -> dict:
            return {
                "repo_id": REPO_ID,
                "revision": release_id,
                "path": path.name,
                "sha256": file_sha256(path),
                "kind": kind,
            }

        manifest = {
            "schema_version": 1,
            "release_type": SOURCE_ENRICHMENT_RELEASE_TYPE,
            "data_package": {
                "name": "microcosm-data",
                "version": metadata.version("microcosm-data"),
            },
            "default_datasets": {"national": _ARTIFACT_KEY},
            "build": {"build_id": release_id, "built_at": built_at},
            "compatible_core_packages": [],
            "compatible_model_packages": [],
            "artifacts": {
                _ARTIFACT_KEY: artifact(candidate_h5, kind="microdata"),
                **{
                    path.name.removesuffix(".json"): artifact(path, kind="evidence")
                    for path in evidence
                },
            },
        }
        _json_write(release_dir / "release_manifest.json", manifest)
        rewrite_release_dir(release_dir, build=release_id)
        validate_source_enrichment_candidate(
            release_dir, parent_h5=parent_h5, artifact_root=artifact_root
        )
        if (
            _producer_identity()["source_files_sha256"]
            != producer_identity["source_files_sha256"]
        ):
            raise ValueError(
                "Producer source files changed while building the candidate"
            )
        _expose_without_overwrite(staging, output_dir)
        return report
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    from microcosm.build.us_runtime.source_enrichment_publication import (
        add_finish_options,
        tool_main,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent-h5",
        type=Path,
        required=True,
        help=f"The pinned national default H5 ({RECEIPT_PARENT_BUILD_ID})",
    )
    parser.add_argument(
        "--parent-release-dir",
        type=Path,
        required=True,
        help=(
            "Directory holding the parent's release_manifest.json, "
            "calibration_diagnostics.json and us_source_coverage.json"
        ),
    )
    parser.add_argument(
        "--qualification-dir",
        type=Path,
        required=True,
        help=(
            "Output directory of tools/build_us_acs_donor_receipt_qualification.py "
            "run on the same parent"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--release-id",
        required=True,
        help=f"The new build's ID (populace-us-2024-…), a build of {RECEIPT_RELEASE_ID}",
    )
    add_finish_options(parser)
    args = parser.parse_args(argv)
    return tool_main(
        parser,
        args,
        release=RECEIPT_RELEASE_ID,
        refusal="Reported-receipt enrichment candidate refused",
        build=lambda: build_candidate(
            parent_h5=args.parent_h5,
            parent_release_dir=args.parent_release_dir,
            qualification_dir=args.qualification_dir,
            output_dir=args.output_dir,
            release_id=args.release_id,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
