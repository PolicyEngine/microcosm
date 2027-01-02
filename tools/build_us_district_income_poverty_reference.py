#!/usr/bin/env python3
"""Build the packaged ACS district income and poverty table (microcosm#1673).

Reads the Census Bureau's ACS 2024 1-year table-based summary files for B19013
and B17001 and writes one row per district of the 119th Congress to
``us_runtime/data/acs_2024_1yr_district_income_poverty.csv``, with a sibling
``.provenance.json`` that records each file's URL and SHA-256. Puerto Rico is
left out, and the District of Columbia's seat 98 is written 00, as Microcosm
numbers it. It refuses other files than the two it was written for, a missing or
repeated district, and a figure that isn't a positive count, such as the codes
below zero that the Bureau prints for an estimate it withholds.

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
#: The two files' SHA-256. The labels below say 2024, so no other file may pass.
SOURCE_SHA256 = {
    "B19013": "f78748dc0221551890494e08d8239d7aecbfff9777e96a18d24f5df6a570cd86",
    "B17001": "837fae50659b4964df2a161febfdb3a835d313fe175fe560255ce6cc46329e0d",
}
#: 435 seats and the District of Columbia's.
DISTRICTS = 436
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
    reader = csv.DictReader(io.StringIO(content.decode("utf-8")), delimiter="|")
    names = reader.fieldnames or []
    if len(set(names)) != len(names):
        raise SystemExit("A column stands twice in a summary file.")
    for row in reader:
        if not row["GEO_ID"].startswith(DISTRICT_PREFIX):
            continue
        state, seat = row["GEO_ID"][-4:-2], row["GEO_ID"][-2:]
        if state == PUERTO_RICO_FIPS:
            continue
        code = state + ("00" if seat == DELEGATE_SEAT else seat)
        if code in rows:
            raise SystemExit(f"District {code} stands twice in a summary file.")
        rows[code] = row
    return rows


def _positive(text: str, what: str) -> int:
    if not text.isascii() or not text.isdigit() or int(text) == 0:
        raise SystemExit(f"{what} is {text!r}, not a positive count.")
    return int(text)


def reference_csv(median: bytes, poverty: bytes, *, districts: int = DISTRICTS) -> str:
    """The packaged table from the two summary files' bytes."""
    medians, counts = district_rows(median), district_rows(poverty)
    if set(medians) != set(counts):
        raise SystemExit("B19013 and B17001 cover different districts.")
    if len(medians) != districts:
        raise SystemExit(f"The files have {len(medians)} districts, not {districts}.")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for code in sorted(medians):

        def count(*cells: int, code=code, row=counts[code]) -> int:
            values = [row[f"B17001_E{cell:03d}"] for cell in cells]
            if not all(value.isascii() and value.isdigit() for value in values):
                raise SystemExit(
                    f"District {code}'s B17001 has a cell without a count."
                )
            return sum(map(int, values))

        if count(2) + count(31) != count(1):
            raise SystemExit(f"District {code}'s B17001 rows do not add up.")
        figures = {
            "median household income": medians[code]["B19013_E001"],
            "number of people": count(1),
            "number of people below poverty": count(2),
            "number of children": count(*CHILDREN_BELOW, *CHILDREN_ABOVE),
            "number of children below poverty": count(*CHILDREN_BELOW),
        }
        writer.writerow(
            [code]
            + [
                _positive(str(value), f"District {code}'s {name}")
                for name, value in figures.items()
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
    for name, expected in SOURCE_SHA256.items():
        if hashlib.sha256(content[name]).hexdigest() != expected:
            raise SystemExit(
                f"{SOURCES[name]} isn't the file that this table is built from."
            )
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
