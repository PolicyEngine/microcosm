"""Build a processed CPS ASEC ``census_cps_YYYY.h5`` from its pinned Census archive.

    uv run python tools/build_us_asec_processed_source.py \\
        --income-year 2025 --output /tmp/census_cps_2025.h5 \\
        [--archive asecpub26csv.zip | --cache-dir DIR] \\
        [--compare-to REFERENCE.h5 | --compare-to-pinned] \\
        [--receipt receipt.json] [--overwrite]

The archive for survey year ``income_year + 1`` must match its pin in
``education_assistance_source.ASEC_EDUCATION_ASSISTANCE_ARCHIVES`` (byte
length, SHA-256 and person member). Without ``--archive`` it is taken from the
education-assistance cache, downloaded and verified there if absent. The
build itself is ``microcosm.build.us_runtime.asec_processed_source``.

``--compare-to`` compares the new store with a reference store, table by
table (``compare_asec_processed_stores``). ``--compare-to-pinned`` uses the
income year's pinned processed file from ``asec_sources.fetch_asec_source``,
which verifies its bytes first. A comparison that finds any difference exits
with status 1, after the receipt is written.

Rebuilds reproduce tables, not bytes: HDF5 files are not byte-deterministic.
Write rebuilds to a new path. Before it downloads or builds anything, it
refuses:

* an existing output without ``--overwrite``, and even with it one holding a
  pinned input's bytes (a processed file, a Census archive or its extracted
  person file);
* an output that is the archive, the comparison reference, or a file the
  archive cache keeps for any registered income year (each year's archive and
  person file, in ``--cache-dir`` or else the default cache, which is checked
  with ``--archive`` too);
* a receipt that is any of those or the output;
* a comparison reference that does not exist or is one of the cache's files.

A symlink at the output is an existing output, even if its target is missing,
and ``--overwrite`` replaces the link, not its target. A ``--compare-to-pinned``
reference is checked once it is fetched. Paths are compared after resolving
symlinks and ``..`` (a missing directory followed by ``..`` as it will be once
created): two that then exist are compared as files, so a hard link counts as
the file; otherwise they match if they are equal without regard to case, as on
a case-insensitive volume, or if their nearest existing directories are one
directory and the rest matches. The output is checked against the archive
again once the archive is resolved, the writer repeats its own checks, and the
receipt is checked again just before it is written, once the output exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

from microcosm.build.us_runtime import asec_processed_source
from microcosm.build.us_runtime.asec_processed_source import (
    asec_cache_files,
    asec_processed_archive_pins,
    build_asec_processed_source,
    compare_asec_processed_stores,
    names_one_file,
    refuse_overwriting_pinned_input,
    refuse_unsafe_output,
    resolve_asec_archive,
)
from microcosm.build.us_runtime.asec_sources import (
    asec_source_artifact,
    fetch_asec_source,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_SCHEMA = "microcosm.us.asec_processed_source.build.v1"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--income-year", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Local asecpubYYcsv.zip; verified against its pin before use.",
    )
    source.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Education-assistance archive cache to read or download into.",
    )
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument(
        "--compare-to",
        type=Path,
        default=None,
        help="Reference census_cps store to compare the new store with.",
    )
    reference.add_argument(
        "--compare-to-pinned",
        action="store_true",
        help="Compare with the income year's pinned processed file.",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="Write a JSON receipt of the build (and comparison) here.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output (never a pinned input's bytes).",
    )
    return parser.parse_args(argv)


def _display_path(path: str | Path) -> str:
    text = str(path)
    home = str(Path.home())
    return "~" + text[len(home) :] if text.startswith(home + "/") else text


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(ROOT), *args],
            capture_output=True,
            check=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def _environment() -> dict[str, Any]:
    versions = {}
    for package in ("pandas", "numpy", "tables", "microunit"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    status = _git("status", "--porcelain")
    return {
        "python": platform.python_version(),
        **versions,
        "microcosm_commit": _git("rev-parse", "HEAD"),
        "microcosm_tree_dirty": None if status is None else bool(status),
        # Content digests identify the code that ran even from a dirty tree.
        "builder_sha256": {
            _display_path(path.relative_to(ROOT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in (
                Path(asec_processed_source.__file__).resolve(),
                Path(__file__).resolve(),
            )
            if path.is_relative_to(ROOT)
        },
    }


def _comparison_summary(report: dict[str, Any]) -> dict[str, Any]:
    tables = {}
    for key, table in report["tables"].items():
        storage = table["hdf5"]
        tables[key] = {
            "equal": table["equal"],
            "frame_equal_exact": table["frame_equal_exact"],
            "detail": table["detail"],
            "shape": table["shape"],
            "column_order_equal": table["column_order_equal"],
            "only_candidate": table["only_candidate"],
            "only_reference": table["only_reference"],
            "dtype_mismatches": table["dtype_mismatches"],
            "value_mismatches": table["value_mismatches"],
            "frame_read_error": table["frame_read_error"],
            "hdf5_storage": {
                name: storage[name]
                for name in (
                    "equal",
                    "columns",
                    "mismatched_columns",
                    "only_candidate",
                    "only_reference",
                    "axes_equal",
                    "group_attrs_equal",
                    "duplicate_labels",
                    "labels_cover_axis",
                    "unexpected_nodes",
                    "block_layout_equal",
                )
            },
        }
        if not storage["block_layout_equal"]:
            tables[key]["hdf5_storage"]["block_layout"] = {
                side: [[atom.split("(")[0], len(items)] for atom, items in layout]
                for side, layout in storage["block_layout"].items()
            }
    return {
        "equal": report["equal"],
        "keys_only_candidate": report["keys_only_candidate"],
        "keys_only_reference": report["keys_only_reference"],
        "nodes_outside_frames": report["nodes_outside_frames"],
        "named_datatypes": report["named_datatypes"],
        "outside_attributes_equal": report["outside_attributes_equal"],
        "tables": tables,
    }


def _refuse_aliased_paths(
    args: argparse.Namespace,
    archive: Path | None,
    reference: Path | None,
    cache: dict[str, Path],
) -> None:
    """Refuse paths that would make the build overwrite its own inputs.

    ``archive`` is the archive (a cached one once resolved), ``reference``
    the comparison reference, and ``cache`` the files the archive cache keeps
    for every registered income year, by label (:func:`asec_cache_files`).
    The output must be none of them; the receipt none of them nor the
    output; the reference none of the cache's files, since fetching the
    archive writes this year's. The receipt must not hold a pinned input's
    bytes.
    """

    inputs = {"archive": archive, "comparison reference": reference, **cache}
    for label, path in inputs.items():
        if path is not None and names_one_file(args.output, path):
            raise SystemExit(f"error: --output {args.output} is the {label}.")
    if reference is not None:
        for label, path in cache.items():
            if names_one_file(reference, path):
                raise SystemExit(
                    f"error: the comparison reference {reference} is the {label}."
                )
    if args.receipt is None:
        return
    for label, path in {"output": args.output, **inputs}.items():
        if path is not None and names_one_file(args.receipt, path):
            raise SystemExit(f"error: --receipt {args.receipt} is the {label}.")
    try:
        refuse_overwriting_pinned_input(args.receipt)
    except FileExistsError as error:
        raise SystemExit(f"error: {error}") from error


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    for name in ("output", "archive", "cache_dir", "compare_to", "receipt"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser())
    started = time.monotonic()
    reference_path: Path | None = args.compare_to
    reference_pin: str | None = None
    try:
        asec_processed_archive_pins(args.income_year)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    # With or without --archive: a later run without it reads the cache, and
    # a run for another year reads that year's files.
    cache = asec_cache_files(args.cache_dir)
    if reference_path is not None and not reference_path.is_file():
        raise SystemExit(f"error: --compare-to {reference_path} is not a file.")
    # Before anything is fetched: fetching the archive writes into the cache.
    _refuse_aliased_paths(args, args.archive, reference_path, cache)
    try:
        refuse_unsafe_output(args.output, {}, overwrite=args.overwrite)
    except FileExistsError as error:
        raise SystemExit(f"error: {error}") from error
    try:
        archive_path = resolve_asec_archive(
            args.income_year, args.archive, cache_dir=args.cache_dir
        )
        if args.compare_to_pinned:
            reference_path = fetch_asec_source(args.income_year)
            reference_pin = asec_source_artifact(args.income_year).sha256
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    _refuse_aliased_paths(args, archive_path, reference_path, cache)
    resolved = time.monotonic()
    try:
        summary = build_asec_processed_source(
            args.income_year,
            args.output,
            archive=archive_path,
            cache_dir=args.cache_dir,
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError, KeyError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    built = time.monotonic()
    # The file the writer wrote: it resolves the output's directory, so
    # "absent/../x.h5" is "x.h5", and "absent" need not exist.
    written = Path(summary["output"]["path"])
    summary["archive"]["path"] = _display_path(summary["archive"]["path"])
    summary["output"]["path"] = _display_path(summary["output"]["path"])
    receipt: dict[str, Any] = {"schema": RECEIPT_SCHEMA, **summary}

    equal = True
    if reference_path is not None:
        try:
            report = compare_asec_processed_stores(written, reference_path)
        except ValueError as error:
            raise SystemExit(f"error: {error}") from error
        equal = bool(report["equal"])
        receipt["comparison"] = {
            "reference": {
                "path": _display_path(reference_path),
                "pinned_sha256": reference_pin,
                "size_bytes": Path(reference_path).stat().st_size,
            },
            **_comparison_summary(report),
        }
    receipt["elapsed_seconds"] = {
        "inputs": round(resolved - started, 1),
        "build": round(built - resolved, 1),
        "total": round(time.monotonic() - started, 1),
    }
    receipt["environment"] = _environment()

    text = json.dumps(receipt, indent=1, sort_keys=False) + "\n"
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        # Again, now that the output exists and the receipt's directory does:
        # an alias that only differed in case or ran through a new directory
        # now names an existing file.
        _refuse_aliased_paths(args, archive_path, reference_path, cache)
        args.receipt.write_text(text, encoding="utf-8")
    print(text, end="")
    if not equal:
        print(
            f"error: {written} differs from {reference_path}; see the "
            "comparison above.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
