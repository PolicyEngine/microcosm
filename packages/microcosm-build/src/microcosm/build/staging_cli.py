"""Country-neutral command-line options for staging run bundles."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from microcosm.build.staging_storage import StagingRepositoryConfig

__all__ = [
    "add_staged_dataset_arguments",
    "add_staging_arguments",
    "validate_staged_dataset_arguments",
    "validate_staging_arguments",
]


def add_staging_arguments(
    parser: argparse.ArgumentParser,
    *,
    repository: StagingRepositoryConfig,
) -> None:
    """Add staging controls using defaults supplied by a country module.

    A remote run's files are committed when the run starts, when a result
    file is added and when it ends, so there is no upload interval to set.
    """

    parser.add_argument(
        "--staging-dir",
        type=Path,
        help="Local root for version 2 staging files; defaults beside the output.",
    )
    parser.add_argument(
        "--staging-repo-id",
        default=repository.repo_id(os.environ),
        help=(
            "Access-controlled Hugging Face dataset repository for best-effort "
            "staging run-bundle delivery."
        ),
    )
    parser.add_argument(
        "--staging-run-id",
        help="Override the staging run identifier.",
    )
    parser.add_argument(
        "--staging-candidate-id",
        help="Override the staging candidate identifier.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--staging-local-only",
        action="store_true",
        help="Write and validate staging files locally without a remote client.",
    )
    mode.add_argument(
        "--no-staging",
        action="store_true",
        help=(
            "Disable the staging run bundle for this build; hosted telemetry "
            "remains active."
        ),
    )
    parser.add_argument(
        "--staging-read-back",
        action="store_true",
        help=(
            "Fail the build if reading the final commit back fails, and record "
            "the read-back in the run's delivery summary. Without it, a remote "
            "run still reads its final commit back, but a failure only warns."
        ),
    )


def validate_staging_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Reject contradictory or incomplete staging configuration."""

    if args.staging_read_back and (args.staging_local_only or args.no_staging):
        parser.error("--staging-read-back requires remote staging.")
    if not args.staging_local_only and not args.no_staging:
        if (
            not isinstance(args.staging_repo_id, str)
            or not args.staging_repo_id.strip()
        ):
            parser.error("remote staging requires a non-empty --staging-repo-id.")


def add_staged_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the staged-dataset options beside the shared staging options.

    The finished bundle follows the staging mode switch: ``--no-staging``
    keeps nothing, ``--staging-local-only`` keeps the bundle and its sidecars
    on disk, and the default uploads it under ``staged/<run_id>/`` to
    ``--staged-dataset-repo-id``. The option has no default of its own: the
    caller fills an unset value with the release's ``staged_bundle_repo``
    from the dataset registry. ``--no-staged-dataset`` retains only the
    staging run files: the dataset bundle is neither inventoried nor
    uploaded.
    """

    parser.add_argument(
        "--staged-dataset-repo-id",
        default=None,
        help=(
            "Hugging Face dataset repository that receives the finished run "
            "bundle under staged/<run_id>/ (default: the release's "
            "staged_bundle_repo in the dataset registry)."
        ),
    )
    parser.add_argument(
        "--no-staged-dataset",
        action="store_true",
        help=(
            "Keep only the staging run files: the finished bundle is neither "
            "inventoried nor uploaded (--no-staging already disables both)."
        ),
    )


def validate_staged_dataset_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Reject staged-dataset options that contradict the staging mode."""

    if args.no_staged_dataset and args.no_staging:
        parser.error(
            "--no-staging already disables the staged dataset; "
            "drop --no-staged-dataset."
        )
    remote = not (args.no_staging or args.staging_local_only or args.no_staged_dataset)
    if remote and not str(args.staged_dataset_repo_id or "").strip():
        parser.error(
            "remote dataset staging requires a non-empty --staged-dataset-repo-id."
        )
