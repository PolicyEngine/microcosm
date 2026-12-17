"""Compute the ACS local start receipts of a staging H5 (microcosm#2022).

The legacy staging tool (R1, ``tools/_legacy/build_us_acs_multispine_base.py``)
records ``acs_local_start_receipts`` in its summary. This reads a staging H5
already on disk, one that predates them or any later one, and computes the
same receipts with the same function
(``microcosm.build.us_runtime.acs_local_start_receipts``): transferred inputs,
the ACS survey answers, tax-unit structure, people without an SSN and
top-coded incomes, by spine and by state, and one line per congressional
district and spine.

It reads only the columns the receipts need, one table at a time, from the
fixed-format tables the staging writes; a column the staging lacks is
recorded as absent. It writes nothing but the JSON report, and it grades
nothing. The report holds aggregates only, each with the rows and distinct
households behind it.

Usage::

    python tools/us_acs_staging_start_receipts.py \\
        --staging-h5 <run>/acs_multispine_staging.h5 \\
        --out <run>/acs_local_start_receipts.json
"""

# No ``from __future__ import annotations``: test loaders run this file
# without registering it in ``sys.modules``.
import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from microcosm.build.fixed_frame_tables import FixedFrameTableReader
from microcosm.build.us_runtime.acs_local_start_receipts import (
    acs_local_start_receipt_columns,
    acs_local_start_receipts,
)

#: The staging writes the household weights as a household column.
STAGING_HOUSEHOLD_WEIGHT_COLUMN = "household_weight"


def read_staging_tables(path: Path) -> dict[str, pd.DataFrame]:
    """The person, tax-unit and household columns the receipts read.

    Raises:
        ValueError: If the household table has no weight column.
    """

    wanted = acs_local_start_receipt_columns()
    wanted["household"] = (*wanted["household"], STAGING_HOUSEHOLD_WEIGHT_COLUMN)
    tables: dict[str, pd.DataFrame] = {}
    with pd.HDFStore(path, mode="r") as store:
        for entity, columns in wanted.items():
            reader = FixedFrameTableReader(store, entity)
            stored = set(reader.columns)
            present = [column for column in columns if column in stored]
            tables[entity] = pd.DataFrame(reader.read_columns(present))
    if STAGING_HOUSEHOLD_WEIGHT_COLUMN not in tables["household"]:
        raise ValueError(
            f"{path} has no household column {STAGING_HOUSEHOLD_WEIGHT_COLUMN!r}; "
            "it is not a staging H5."
        )
    return tables


def staging_start_receipts(path: Path) -> dict[str, Any]:
    """The start receipts of the staging H5 at ``path``."""

    tables = read_staging_tables(path)
    household = tables["household"]
    receipts = acs_local_start_receipts(
        person=tables["person"],
        tax_unit=tables["tax_unit"],
        household=household.drop(columns=[STAGING_HOUSEHOLD_WEIGHT_COLUMN]),
        household_weights=household[STAGING_HOUSEHOLD_WEIGHT_COLUMN].to_numpy(
            dtype=float
        ),
    )
    return {
        "staging_h5": str(path),
        "staging_h5_bytes": path.stat().st_size,
        **receipts,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--staging-h5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    receipts = staging_start_receipts(args.staging_h5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(receipts, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
