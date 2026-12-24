#!/usr/bin/env python3
"""Build the packaged ACS district income and poverty table (microcosm#1673).

Reads the Census Bureau's ACS 2024 1-year table-based summary files for B19013
and B17001 and writes one row per district of the 119th Congress to
``us_runtime/data/acs_2024_1yr_district_income_poverty.csv``, with a sibling
``.provenance.json`` that records each file's URL and SHA-256. Puerto Rico is
left out, and the District of Columbia's seat 98 is written 00, as Microcosm
numbers it.

Download the two files named in ``SOURCES`` from ``SOURCE_URL``, then::

    uv run python tools/build_us_district_income_poverty_reference.py \\
        --source-dir <folder with both .dat files>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

SOURCE_URL = (
    "https://www2.census.gov/programs-surveys/acs/summary_file/2024/"
    "table-based-SF/data/1YRData/"
)
SOURCES = {
    "B19013": "acsdt1y2024-b19013.dat",
    "B17001": "acsdt1y2024-b17001.dat",
}
#: The summary files' prefix for districts of the 119th Congress.
DISTRICT_PREFIX = "5001900US"
PUERTO_RICO_FIPS = "72"
DELEGATE_SEAT = "98"
#: B17001's people under 18: male and female, below and at or above poverty.
CHILDREN_BELOW = (*range(4, 10), *range(18, 24))
CHILDREN_ABOVE = (*range(33, 39), *range(47, 53))
COLUMNS = (
    "district",
    "median_household_income",
    "people",
    "people_below_poverty",
    "children",
    "children_below_poverty",
)
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "packages/microcosm-build/src/microcosm/build/us_runtime/data"
    / "acs_2024_1yr_district_income_poverty.csv"
)


def district_rows(content: bytes) -> dict[str, dict[str, str]]:
    """The file's district rows by ``SSDD`` code, without Puerto Rico."""
    rows = {}
    for row in csv.DictReader(io.StringIO(content.decode("utf-8")), delimiter="|"):
        if not row["GEO_ID"].startswith(DISTRICT_PREFIX):
            continue
        state, seat = row["GEO_ID"][-4:-2], row["GEO_ID"][-2:]
        if state != PUERTO_RICO_FIPS:
            rows[state + ("00" if seat == DELEGATE_SEAT else seat)] = row
    return rows


def reference_csv(median: bytes, poverty: bytes) -> str:
    """The packaged table from the two summary files' bytes."""
    medians, counts = district_rows(median), district_rows(poverty)
    if set(medians) != set(counts):
        raise SystemExit("B19013 and B17001 cover different districts.")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for code in sorted(medians):

        def count(*cells: int, row=counts[code]) -> int:
            return sum(int(row[f"B17001_E{cell:03d}"]) for cell in cells)

        if count(2) + count(31) != count(1):
            raise SystemExit(f"District {code}'s B17001 rows do not add up.")
        writer.writerow(
            [
                code,
                int(medians[code]["B19013_E001"]),
                count(1),
                count(2),
                count(*CHILDREN_BELOW, *CHILDREN_ABOVE),
                count(*CHILDREN_BELOW),
            ]
        )
    return out.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    content = {
        table: (args.source_dir / name).read_bytes() for table, name in SOURCES.items()
    }
    table = reference_csv(content["B19013"], content["B17001"]).encode("utf-8")
    provenance = {
        "kind": "acs_district_income_poverty",
        "csv_sha256": hashlib.sha256(table).hexdigest(),
        "vintage": "ACS 2024 1-year",
        "district_plan": "119th Congress",
        "districts": table.count(b"\n") - 1,
        "sources": {
            name: {
                "url": SOURCE_URL + SOURCES[name],
                "sha256": hashlib.sha256(content[name]).hexdigest(),
            }
            for name in SOURCES
        },
    }
    args.out.write_bytes(table)
    args.out.with_name(f"{args.out.name}.provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
