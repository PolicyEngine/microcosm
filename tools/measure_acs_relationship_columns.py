#!/usr/bin/env python3
"""Time the ACS loader's relationship columns on synthetic households.

``acs_pums._with_structural_columns`` maps ACS person records to the CPS
columns the US household build reads: ``A_MARITL``, ``A_SPOUSE`` (the spouse's
line number), ``PEPAR1`` and ``PEPAR2`` (the reference person's and the
spouse's line numbers for a child) and ``A_EXPRRP`` (relationship to the
reference person). This command builds a person table of synthetic
households, which needs no download, times the function on it and prints the
median time and a sha256 of those five columns::

    uv run --no-sync python tools/measure_acs_relationship_columns.py --households 200000 --seed 0 --repeats 3

Run it on two commits with the same arguments: equal digests mean the two
commits' functions return the same dtype and the same values, row by row, in
each of the five columns. The digest reads the five columns by name, so it
does not cover their order in the returned table or the table's other columns
and index; ``test_us_acs_relationship_columns.py`` compares whole tables. The 21 December 2026 measurement of the
per-household loop that microcosm#2428 replaced took 82.5 s of CPU time for
200,000 households of this mix:

- 3% of households are one person in group quarters (``RELSHIPP`` 37 or 38,
  equally likely), a man who never married (``SEX`` 1, ``MAR`` 5).
- The others have 1 to 5 people, equally likely, in line numbers 1 to the
  household's size. The first is the reference person (``RELSHIPP`` 20). In
  half of those with two or more people the second is a husband or wife
  (``RELSHIPP`` 21), and both have ``MAR`` 1. Every other person takes a
  ``RELSHIPP`` code from 22 and 24 to 36, equally likely, and a ``MAR`` code
  from 2 to 5, as does a reference person with no spouse.
- ``SEX`` is 1 or 2 and ``AGEP`` 0 to 89, equally likely, outside group
  quarters.

Every household is one the loader accepts. Rows are in household order and
the index is 0 to n - 1, as the loader's table is. The times are wall-clock
and CPU seconds of the function alone, after the table is built.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import statistics
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd

from microcosm.build.us_runtime import acs_pums

RELATIONSHIP_COLUMNS = ("A_MARITL", "A_SPOUSE", "PEPAR1", "PEPAR2", "A_EXPRRP")
GROUP_QUARTERS_SHARE = 0.03
SPOUSE_SHARE = 0.5
MAX_HOUSEHOLD_SIZE = 5
#: Written out, not read from ``acs_pums``, so that the command also runs with
#: the module of a commit from before microcosm#2428, which lacks the constant.
GROUP_QUARTERS_RELATIONSHIPS = np.array([37, 38], dtype=np.int64)

#: Codes of household members other than the reference person and a spouse,
#: outside group quarters: 22 and 24 to 36.
OTHER_MEMBER_RELATIONSHIPS = np.array(
    sorted(
        code
        for code in acs_pums._ACS_TO_CPS_RELATIONSHIP
        if code not in GROUP_QUARTERS_RELATIONSHIPS
    ),
    dtype=np.int64,
)


def synthetic_person_table(household_count: int, seed: int) -> pd.DataFrame:
    """Person rows of ``household_count`` synthetic households (module docstring)."""

    if household_count <= 0:
        raise ValueError("--households must be positive.")
    generator = np.random.default_rng(seed)
    group_quarters = generator.random(household_count) < GROUP_QUARTERS_SHARE
    sizes = np.where(
        group_quarters,
        1,
        generator.integers(1, MAX_HOUSEHOLD_SIZE + 1, household_count),
    )
    has_spouse = (sizes > 1) & (generator.random(household_count) < SPOUSE_SHARE)

    household_of_row = np.repeat(np.arange(household_count), sizes)
    person_count = len(household_of_row)
    first_row = np.cumsum(sizes) - sizes
    line_numbers = np.arange(person_count) - first_row[household_of_row] + 1
    row_in_group_quarters = group_quarters[household_of_row]
    is_reference = ~row_in_group_quarters & (line_numbers == 1)
    is_spouse = has_spouse[household_of_row] & (line_numbers == 2)

    relationships = np.where(
        row_in_group_quarters,
        generator.choice(GROUP_QUARTERS_RELATIONSHIPS, person_count),
        generator.choice(OTHER_MEMBER_RELATIONSHIPS, person_count),
    )
    relationships = np.where(is_spouse, 21, relationships)
    relationships = np.where(
        is_reference, acs_pums._ACS_REFERENCE_PERSON, relationships
    )

    married = is_spouse | (is_reference & has_spouse[household_of_row])
    marital_status = np.where(
        row_in_group_quarters,
        5,
        np.where(married, 1, generator.integers(2, 6, person_count)),
    )
    sexes = np.where(row_in_group_quarters, 1, generator.integers(1, 3, person_count))
    ages = generator.integers(0, 90, person_count)
    return pd.DataFrame(
        {
            "household_id": (household_of_row + 1).astype(np.int64),
            "SPORDER": line_numbers.astype(np.int64),
            "AGEP": ages.astype(np.int64),
            "MAR": marital_status.astype(np.int64),
            "RELSHIPP": relationships.astype(np.int64),
            "SEX": sexes.astype(np.int64),
        }
    )


def relationship_columns_digest(result: pd.DataFrame) -> str:
    """sha256 of each of the five columns' name, dtype and values, in row order."""

    digest = hashlib.sha256()
    for column in RELATIONSHIP_COLUMNS:
        values = np.ascontiguousarray(result[column].to_numpy())
        digest.update(column.encode())
        digest.update(values.dtype.str.encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Time acs_pums._with_structural_columns on synthetic households and "
            "print a sha256 of its five relationship columns."
        )
    )
    parser.add_argument("--households", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    arguments = parser.parse_args(argv)
    if arguments.repeats <= 0:
        parser.error("--repeats must be positive.")
    return arguments


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_args(argv)
    person = synthetic_person_table(arguments.households, arguments.seed)
    wall_seconds: list[float] = []
    cpu_seconds: list[float] = []
    digests: set[str] = set()
    for _repeat in range(arguments.repeats):
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        result = acs_pums._with_structural_columns(person)
        cpu_seconds.append(time.process_time() - cpu_start)
        wall_seconds.append(time.perf_counter() - wall_start)
        digests.add(relationship_columns_digest(result))
    if len(digests) != 1:
        raise RuntimeError(f"Repeats returned different columns: {sorted(digests)}.")

    print(f"machine: {platform.platform()}, Python {platform.python_version()}")
    print(f"numpy {np.__version__}, pandas {pd.__version__}")
    print(
        f"households: {arguments.households}, people: {len(person)}, "
        f"seed: {arguments.seed}, repeats: {arguments.repeats}"
    )
    print(
        "wall seconds: "
        + ", ".join(f"{seconds:.3f}" for seconds in wall_seconds)
        + f" (median {statistics.median(wall_seconds):.3f})"
    )
    print(
        "CPU seconds: "
        + ", ".join(f"{seconds:.3f}" for seconds in cpu_seconds)
        + f" (median {statistics.median(cpu_seconds):.3f})"
    )
    print(f"relationship columns sha256: {digests.pop()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
