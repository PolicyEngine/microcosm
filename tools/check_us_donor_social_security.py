"""Check a published US donor H5 for the microcosm#1178 Social Security erasure.

Runs :func:`us_social_security_erasure_check` on a published release H5
(pandas HDFStore tables, as ``populace_us_2024.h5``). The file passes the
central deny-list refusal first, the check reads only the columns it needs and
the household weights, and the file's SHA-256 must match before and after the
read. ``--out`` may not name the H5 itself, through a link or otherwise. The
fiscal release's target cache file holds target rows and weights but no person
table, so the check reads release H5s only.

A pass shows that no CPS reporter is erased in any role. Once the factors
inferred from native reporters are divided out, each primary PUF copy's
components cover its reported amount within tolerance. A pass does not show
that #1186 ran, that tail copies keep their amounts, or that the components
match the CPS split.

The JSON names the source (path, SHA-256 and optional label) and holds counts,
weighted totals, 65+ receipt shares and inferred factors. It contains no record
IDs or row values. A cell with few records can still reveal a record's value,
so the JSON follows the same access rules as its source H5. Error messages
contain no record values.

The exit status is 0 when the check passes, 1 when it fails or reads
inconclusive, and 2 when the file is refused or cannot be checked, so a script
can gate on it. The check registers nothing. After it passes on the published H5
itself, add the donor's build ID to the ACS-local release tool's
``DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE`` by hand: a tag donor's
``release_id``, or a build-folder donor's ``build``.

    uv run python tools/check_us_donor_social_security.py populace_us_2024.h5 \
        --out donor-social-security.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from microcosm.build.us_runtime.h5_io import (
    assert_h5_unchanged,
    refuse_denied_pool_h5,
)
from microcosm.build.us_runtime.social_security_erasure_check import (
    US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS,
    ErasureCheckError,
    us_social_security_erasure_check,
)
from microcosm.build.us_runtime.support_provenance import (
    spine_source_id_column,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)

_CONSUMER = "check_us_donor_social_security"
# Every column that can decide a record's support role, read when the file has
# it: on an assembled file the spine id says the channel names a physical
# source, not a role. The runtime module stays source-spine blind, so the list
# lives here.
_OPTIONAL_PERSON_COLUMNS = (
    support_channel_column("person"),
    support_clone_index_column("person"),
    support_source_id_column("person"),
    spine_source_id_column("person"),
    "age",
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("source", type=Path, help="published release H5")
    parser.add_argument(
        "--out", type=Path, help="write the JSON payload here (never the H5 itself)"
    )
    parser.add_argument(
        "--label", help="a name for the source in the payload, such as its build ID"
    )
    args = parser.parse_args(argv)

    step = "reading the H5"
    try:
        _refuse_output_over_source(args.source, args.out)
        person, weights, source = _load_release_h5(args.source)
        step = "checking it"
        if args.label:
            source["label"] = args.label
        payload = {
            "source": source,
            **us_social_security_erasure_check(person, weights),
        }
        step = "writing the output"
        if args.out is not None:
            _write_output(args.source, args.out, json.dumps(payload, indent=2) + "\n")
        print(_summary_line(payload))
    except (ErasureCheckError, OSError) as error:
        print(f"NOT CHECKED: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        # Library exceptions can quote values, even during the deny-list check.
        print(f"NOT CHECKED: {type(error).__name__} while {step}", file=sys.stderr)
        return 2
    return 0 if payload["passed"] else 1


def _refuse_output_over_source(source: Path, out: Path | None) -> None:
    """Refuse an output path that is the source, through a link or otherwise."""

    if out is not None and (
        os.path.realpath(out) == os.path.realpath(source)
        or (out.exists() and out.samefile(source))
    ):
        raise ErasureCheckError(f"--out {out} is the H5 being checked.")


def _write_output(source: Path, out: Path, text: str) -> None:
    """Check the opened file before truncation in case the path changed."""

    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        if os.path.samestat(os.fstat(fd), os.stat(source)):
            raise ErasureCheckError(f"--out {out} is the H5 being checked.")
        os.ftruncate(fd, 0)
        output.write(text)


def _load_release_h5(path: Path) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    sha256 = refuse_denied_pool_h5(path, consumer=_CONSUMER)
    with pd.HDFStore(path, mode="r") as store:
        available = _hdf_columns(
            store, "person", US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS
        )
        household_columns = ["household_id", "household_weight"]
        _hdf_columns(store, "household", household_columns)
        wanted = [
            *US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS,
            *(c for c in _OPTIONAL_PERSON_COLUMNS if c in available),
        ]
        person = store.select("person", columns=wanted)
        household = store.select("household", columns=household_columns)
    assert_h5_unchanged(path, sha256, consumer=_CONSUMER)
    weights = household.set_index("household_id")["household_weight"]
    return (
        person,
        weights,
        {
            "path": str(path),
            "kind": "release_h5",
            "sha256": sha256,
            "weights_basis": "the H5's household_weight",
        },
    )


def _hdf_columns(store: pd.HDFStore, key: str, required: Sequence[str]) -> list[str]:
    storer = store.get_storer(key)
    if not storer.is_table:
        raise ErasureCheckError(
            f"{key!r} is not stored in table format. Cannot select columns."
        )
    available = [str(column) for column in storer.attrs.non_index_axes[0][1]]
    missing = [column for column in required if column not in available]
    if missing:
        raise ErasureCheckError(f"{store.filename} has no {key} column(s) {missing}.")
    return available


def _summary_line(payload: dict[str, Any]) -> str:
    puf = payload["by_support_role"]["puf_tax_detail"]
    asec = payload["by_support_role"]["asec"]
    primary = payload["primary_puf_copies"]
    return (
        f"{payload['status'].upper()}: puf_tax_detail "
        f"{puf['erased_reporters']['records']:,} erased of "
        f"{puf['reporters']['records']:,} CPS reporters; asec "
        f"{asec['erased_reporters']['records']:,} of "
        f"{asec['reporters']['records']:,}; primary PUF copies "
        f"{primary['short_reporters']['records']:,} short and "
        f"{primary['undetermined_reporters']['records']:,} undetermined of "
        f"{primary['reporters']['records']:,}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
