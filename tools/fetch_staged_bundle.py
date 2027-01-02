"""Fetch a staged bundle of any release and verify its digests.

Downloads ``staged/<run_id>/`` from the repository that holds the bundle into
a local directory, checking every file against the bundle's
``sha256sums.txt``, and prints one local path per line. ``--release`` finds
the repository the release's bundles are staged in
(``build_folder_staging.staging_repository``); ``--repo-id`` names it
directly. Scorecards, the
evaluation legs and the calibration dashboard's local-directory mode take
those paths as they take any run directory. ``--h5-only`` fetches just the
dataset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from microcosm.build.build_folder_staging import staging_repository
from microcosm.build.staging_dataset import (
    DEFAULT_STAGED_DATASET_PREFIX,
    StagedDatasetError,
    fetch_bundle,
)
from microcosm.build.staging_storage import HuggingFaceDatasetStorage


def _hub_api():
    from huggingface_hub import HfApi

    return HfApi()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="The staged run id.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--release",
        help="The release whose staged-bundle repository holds the bundle.",
    )
    source.add_argument(
        "--repo-id",
        help="The Hugging Face dataset repository that holds the bundle.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        help="Destination directory (default: ./staged/<run_id>).",
    )
    parser.add_argument(
        "--revision",
        help="Repository revision to fetch (default: the current main branch).",
    )
    parser.add_argument(
        "--h5-only",
        action="store_true",
        help="Fetch only the dataset file(s).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.release is not None:
        try:
            repo_id = staging_repository(args.release)
        except ValueError as error:
            raise SystemExit(f"error: {error}") from error
    else:
        repo_id = str(args.repo_id).strip()
        if not repo_id:
            raise SystemExit("error: --repo-id must be non-empty")
    dest = args.dest or Path("staged") / args.run_id
    storage = HuggingFaceDatasetStorage(repo_id, api=_hub_api())
    try:
        paths = fetch_bundle(
            storage=storage,
            run_id=args.run_id,
            dest=dest,
            prefix=DEFAULT_STAGED_DATASET_PREFIX,
            revision=args.revision,
            h5_only=args.h5_only,
        )
    except StagedDatasetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
