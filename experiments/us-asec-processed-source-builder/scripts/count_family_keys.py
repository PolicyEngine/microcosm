"""Count how the loader's family key meets the Census files, year by year.

    uv run python experiments/us-asec-processed-source-builder/scripts/count_family_keys.py \\
        --archive-dir <folder holding asecpubYYcsv.zip> \\
        --receipt experiments/us-asec-processed-source-builder/receipts/family_keys.json

The loader kept the family rows whose ``FH_SEQ * 10 + FFPOS`` equals some
person's ``PH_SEQ * 10 + PF_SEQ``. The key assumes one-digit family positions:
household 47's family 1 and household 46's family 11 share key 471. The
builder keeps the loader's rows and refuses the records where they differ
from the rows whose own (household, family) pair has a person, in either
direction (``_refuse_family_key_misselection``).

For each income year 2022-2025 the script verifies the archive against its
pin, reads the four key columns with the builder's Census reader, and records
their dtypes and counts only, never a record's values:

* family rows, family rows that repeat a (household, family) pair, and the
  largest ``FFPOS`` and ``PF_SEQ``;
* (household, family) pairs, from persons and family rows together, that
  share their key with another pair, the keys they share, and how many of
  those pairs have a person;
* family rows the key keeps (``loader_family_rows``, the loader's arithmetic
  in the columns' own dtypes), and family rows whose pair has a person;
* family rows the key keeps although their pair has no person, and family
  rows whose pair has a person that the key drops (the records the builder
  refuses), and whether the builder's guard accepts the file;
* (household, family) pairs of persons with no family row, and family rows
  with no person.

The receipt must be a new file: the script refuses an existing path (a
symlink included) and one that is an input archive, compared with
``names_one_file``, before reading and again before writing, and writes it
with an exclusive create.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import zipfile
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from microcosm.build.us_runtime import asec_processed_source
from microcosm.build.us_runtime.asec_processed_source import (
    asec_archive_members,
    asec_processed_archive_pins,
    loader_family_rows,
    names_one_file,
    verify_asec_archive,
)

ROOT = Path(__file__).resolve().parents[3]
INCOME_YEARS = (2022, 2023, 2024, 2025)


def _refuse_receipt(receipt: Path, inputs: dict[str, Path]) -> None:
    """Refuse a receipt path that is one of ``inputs`` or already exists
    (a symlink included, even one whose target is missing)."""

    for label, path in inputs.items():
        if names_one_file(receipt, path):
            raise SystemExit(f"error: --receipt {receipt} is the {label}.")
    if os.path.lexists(receipt) or receipt.resolve().exists():
        raise SystemExit(f"error: --receipt {receipt} exists; write a new file.")


def _write_receipt(receipt: Path, text: str) -> None:
    """Write the receipt as a new file: an exclusive create, so a file that
    appeared after the checks, or a symlink, is never replaced."""

    receipt.parent.mkdir(parents=True, exist_ok=True)
    try:
        with receipt.open("x", encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError as error:
        raise SystemExit(
            f"error: --receipt {receipt} exists; write a new file."
        ) from error


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, check=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def _pairs(frame: pd.DataFrame, household: str, family: str) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [frame[household].astype("int64"), frame[family].astype("int64")]
    )


def _keys(pairs: pd.MultiIndex) -> pd.Index:
    """``household * 10 + family`` in int64, to find pairs that share a key."""

    return pairs.get_level_values(0) * 10 + pairs.get_level_values(1)


def count_family_keys(person: pd.DataFrame, family: pd.DataFrame) -> dict[str, Any]:
    """Count how the loader's key and the (household, family) pairs select families."""

    try:
        asec_processed_source._refuse_family_key_misselection(person, family)
        guard_accepts = True
    except ValueError:
        guard_accepts = False
    person_pairs = _pairs(person, "PH_SEQ", "PF_SEQ").unique()
    family_pairs = _pairs(family, "FH_SEQ", "FFPOS")
    kept_by_key = loader_family_rows(person, family)
    has_person = family_pairs.isin(person_pairs)
    without_family_row = ~person_pairs.isin(family_pairs)

    all_pairs = person_pairs.append(family_pairs).unique()
    all_keys = pd.Series(_keys(all_pairs))
    shares_key = all_keys.duplicated(keep=False).to_numpy()

    return {
        "key_column_dtypes": {
            column: str(frame[column].dtype)
            for frame, columns in (
                (person, ("PH_SEQ", "PF_SEQ")),
                (family, ("FH_SEQ", "FFPOS")),
            )
            for column in columns
        },
        "builder_guard_accepts": guard_accepts,
        "family_rows": int(len(family)),
        "family_rows_repeating_a_pair": int(family_pairs.duplicated().sum()),
        "max_ffpos": int(family["FFPOS"].max()),
        "max_pf_seq": int(person["PF_SEQ"].max()),
        "person_pairs": int(len(person_pairs)),
        "pairs_sharing_a_key": int(shares_key.sum()),
        "shared_keys": int(all_keys[shares_key].nunique()),
        "pairs_sharing_a_key_with_a_person": int(
            all_pairs[shares_key].isin(person_pairs).sum()
        ),
        "family_rows_kept_by_key": int(kept_by_key.sum()),
        "family_rows_with_a_person": int(has_person.sum()),
        "family_rows_kept_by_key_without_a_person": int(
            (kept_by_key & ~has_person).sum()
        ),
        "family_rows_with_a_person_dropped_by_key": int(
            (has_person & ~kept_by_key).sum()
        ),
        "person_pairs_without_a_family_row": int(without_family_row.sum()),
        "family_rows_without_a_person": int((~has_person).sum()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)

    receipt = args.receipt.expanduser()
    archives = {
        year: args.archive_dir.expanduser() / f"asecpub{(year + 1) % 100:02d}csv.zip"
        for year in INCOME_YEARS
    }
    inputs = {f"income year {year}'s archive": path for year, path in archives.items()}
    _refuse_receipt(receipt, inputs)

    years = {}
    for year, path in archives.items():
        pins = asec_processed_archive_pins(year)
        archive = verify_asec_archive(path, pins)
        members = asec_archive_members(pins.survey_year)
        with zipfile.ZipFile(archive) as archive_file:
            person = asec_processed_source._read_census_csv(
                archive_file, members["person"], usecols=["PH_SEQ", "PF_SEQ"]
            )
            family = asec_processed_source._read_census_csv(
                archive_file, members["family"], usecols=["FH_SEQ", "FFPOS"]
            )
        years[str(year)] = {
            "archive_sha256": pins.zip_sha256,
            **count_family_keys(person, family),
        }

    status = _git("status", "--porcelain")
    report = {
        "purpose": (
            "Counts of how the loader's family key FH_SEQ * 10 + FFPOS meets the "
            "(household, family) pairs in each Census file. Counts only."
        ),
        "environment": {
            "python": platform.python_version(),
            "pandas": metadata.version("pandas"),
            "microcosm_commit": _git("rev-parse", "HEAD"),
            "microcosm_tree_dirty": None if status is None else bool(status),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "income_years": years,
    }
    _refuse_receipt(receipt, inputs)
    _write_receipt(receipt, json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
