#!/usr/bin/env python3
"""Compare a US file's congressional districts with ACS income and poverty.

For every district of the 119th Congress, reports the file's median household
market income and SPM poverty (everyone, and people under 18) beside ACS 2024
1-year median household income and official poverty, with the correlations
across districts and within states (microcosm#1673). The comparison is
``microcosm.build.us_runtime.district_income_poverty_holdout``: a check outside
the calibration loss, with no threshold.

It runs on any US H5 whose households carry ``congressional_district_geoid``,
published or local, and needs policyengine-us. The engine computes household
market income and SPM poverty at the file's own year, in batches of whole
households with the release's SPM selection, as
``tools/us_household_measures.py`` does. The report covers every row, and each
``household_spine`` apart when the file has that column::

    uv run python tools/report_us_district_income_poverty.py \\
        populace_us_2024.h5 --out us_district_income_poverty_holdout.json
"""

from __future__ import annotations

import argparse
import gc
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import us_household_measures as measures  # noqa: E402 - needs tools/ on sys.path

MARKET_INCOME = "household_market_income"
SPM_POVERTY = "in_poverty"
DISTRICT_COLUMN = "congressional_district_geoid"
SPINE_COLUMN = "household_spine"
HOUSING_KIND_COLUMN = "TYPEHUGQ"
#: ACS TYPEHUGQ codes: institutional and noninstitutional group quarters.
GROUP_QUARTERS_KINDS = (2, 3)
CHILD_AGE = 18


def _aligned(simulation: Any, name: str, ids: np.ndarray, entity: str, year: int):
    """``name`` at ``entity`` level, in the order of ``ids``."""
    found = pd.Index(
        np.asarray(simulation.calculate(f"{entity}_id", year, map_to=entity))
    )
    values = np.asarray(
        simulation.calculate(name, year, map_to=entity), dtype=np.float64
    )
    take = found.get_indexer(ids)
    if not found.is_unique or len(found) != len(ids) or (take < 0).any():
        raise ValueError(f"The engine's {entity} rows are not the batch's.")
    return values[take]


def batch_rows(simulation: Any, batch: Mapping[str, pd.DataFrame], year: int):
    """One row per household of a batch, in ``DISTRICT_HOUSEHOLD_COLUMNS``.

    A person whose SPM poverty indicator is missing counts nowhere: neither
    poor nor not poor.
    """
    household, person = batch["household"], batch["person"]
    ids = household["household_id"].to_numpy()
    income = _aligned(simulation, MARKET_INCOME, ids, "household", year)
    poor = _aligned(
        simulation, SPM_POVERTY, person["person_id"].to_numpy(), "person", year
    )
    age = pd.to_numeric(person["age"]).to_numpy(dtype=np.float64)
    if not np.isfinite(age).all():
        raise ValueError("District child poverty needs every person's age.")
    position = pd.Index(ids).get_indexer(person["person_household_id"].to_numpy())
    known, child = np.isfinite(poor), age < CHILD_AGE

    def members(mask: np.ndarray) -> np.ndarray:
        return np.bincount(position[mask], minlength=len(ids))

    kind = (
        pd.to_numeric(household[HOUSING_KIND_COLUMN], errors="coerce")
        if HOUSING_KIND_COLUMN in household
        else pd.Series(np.nan, index=household.index)
    )
    rows = {
        "district": household[DISTRICT_COLUMN].to_numpy(),
        "weight": household["household_weight"].to_numpy(dtype=np.float64),
        "group_quarters": kind.isin(GROUP_QUARTERS_KINDS).to_numpy(),
        "market_income": income,
        "people": members(known),
        "poor_people": members(known & (poor == 1)),
        "children": members(known & child),
        "poor_children": members(known & child & (poor == 1)),
    }
    if SPINE_COLUMN in household:
        rows["source"] = household[SPINE_COLUMN].astype(str).to_numpy()
    return pd.DataFrame(rows)


def household_rows(
    tables: Mapping[str, pd.DataFrame],
    year: int,
    *,
    engine_factory: Callable[[], tuple[Any, Any, Any]] = measures._installed_engine,
    batch_households: int = measures.DEFAULT_BATCH_HOUSEHOLDS,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Every household's row, from one engine per batch of whole households."""
    needed = {
        "household": ("household_id", "household_weight", DISTRICT_COLUMN),
        "person": ("person_id", "person_household_id", "age"),
    }
    for entity, columns in needed.items():
        missing = [column for column in columns if column not in tables[entity]]
        if missing:
            raise ValueError(f"The file's {entity} table lacks {missing}.")
    from microcosm.data.us_engine_variables import (
        POPULATION_AGGREGATE_VARIABLES,
        engine_known_periods,
    )

    microsimulation, dataset, _ = engine_factory()
    n_households = len(tables["household"])
    parts = []
    for batch in measures.household_batches(tables, batch_households):
        simulation = microsimulation(
            dataset=dataset(**batch, time_period=year),
            spm=dict(measures.US_RELEASE_SPM_SELECTION),
        )
        try:
            before = engine_known_periods(simulation, POPULATION_AGGREGATE_VARIABLES)
            parts.append(batch_rows(simulation, batch, year))
            computed = (
                engine_known_periods(simulation, POPULATION_AGGREGATE_VARIABLES)
                - before
            )
        finally:
            del simulation
            gc.collect()
        if computed and n_households > batch_households:
            raise ValueError(
                f"A batch computed {sorted({name for name, _ in computed})}, which "
                "sum over the whole population (microcosm#956). Rerun with "
                "--batch-households at least the household count."
            )
        log(f"{sum(map(len, parts)):,} of {n_households:,} households")
    return pd.concat(parts, ignore_index=True)


def main(
    argv: list[str] | None = None,
    *,
    engine_factory: Callable[[], tuple[Any, Any, Any]] = measures._installed_engine,
) -> int:
    from microcosm.build.us_runtime.district_income_poverty_holdout import (
        district_income_poverty_holdout_payload,
        write_district_income_poverty_holdout,
    )

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="US H5 with district codes")
    parser.add_argument(
        "--out", type=Path, default=Path("us_district_income_poverty_holdout.json")
    )
    parser.add_argument(
        "--batch-households", type=int, default=measures.DEFAULT_BATCH_HOUSEHOLDS
    )
    args = parser.parse_args(argv)
    sha256 = measures.sha256_file(args.dataset)
    tables, year = measures.read_h5_tables(args.dataset)
    rows = household_rows(
        tables,
        year,
        engine_factory=engine_factory,
        batch_households=args.batch_households,
    )
    payload = district_income_poverty_holdout_payload(rows, period=year)
    payload["produced_from"] = {
        "dataset": args.dataset.name,
        "dataset_sha256": sha256,
        "policyengine_us": measures._package_version("policyengine-us"),
        "spm": dict(measures.US_RELEASE_SPM_SELECTION),
        "date": datetime.now(UTC).date().isoformat(),
    }
    print(write_district_income_poverty_holdout(payload, args.out))
    for name, result in payload["all"]["measures"].items():
        print(name, {key: result[key] for key in ("pearson", "spearman")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
