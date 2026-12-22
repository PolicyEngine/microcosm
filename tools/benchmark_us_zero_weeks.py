#!/usr/bin/env python3
"""Tabulate the population-structure work benchmark from local CPS ASEC CSVs.

Supply one complete Census person file per income year. The survey takes
place the following year. For example, from a Microcosm environment run

    python tools/benchmark_us_zero_weeks.py \\
        --person 2022 /path/to/pppub23.csv --person 2023 /path/to/pppub24.csv \\
        --person 2024 /path/to/pppub25.csv

Each file has its own SPM IDs. The output keeps years separate and uses
the March supplement person weight in file units. Its scale cancels in
the shares. The command writes only JSON to stdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.population_structure_holdout import (
    zero_weeks_by_spm_size,
)
from microcosm.build.us_runtime.spm_universe_source import ASEC_NATIVE_UNIT_COLUMN


def benchmark(path: Path, income_year: int) -> dict:
    person = pd.read_csv(
        path,
        usecols=[ASEC_NATIVE_UNIT_COLUMN, "A_AGE", "WKSWORK", "MARSUPWT"],
        dtype={ASEC_NATIVE_UNIT_COLUMN: "string"},
    )
    unit = person[ASEC_NATIVE_UNIT_COLUMN]
    if person.empty or not unit.str.fullmatch(r"[0-9]+", na=False).all():
        raise ValueError(f"{path} needs a full roster with native SPM_IDs.")
    age = person["A_AGE"].to_numpy(dtype=np.float64)
    weights = person["MARSUPWT"].to_numpy(dtype=np.float64)
    if not np.isfinite(age).all() or (age < 0).any() or (age != np.floor(age)).any():
        raise ValueError(f"{path} needs complete integer ages.")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError(f"{path} needs finite nonnegative MARSUPWT.")
    return {
        "person_file": path.name,
        "income_year": income_year,
        "survey_year": income_year + 1,
        "weight_basis": "MARSUPWT as stored",
        **zero_weeks_by_spm_size(
            age=age,
            spm_unit_id=unit.to_numpy(),
            weights=weights,
            wkswork=person["WKSWORK"].to_numpy(),
            spm_id_fallback=np.zeros(len(person), dtype=bool),
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--person",
        nargs=2,
        metavar=("INCOME_YEAR", "CSV"),
        action="append",
        required=True,
    )
    args = parser.parse_args()
    results = [benchmark(Path(path), int(year)) for year, path in args.person]
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
