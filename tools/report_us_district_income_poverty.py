#!/usr/bin/env python3
"""Compare a US file's congressional districts with ACS income and poverty.

For every district of the 119th Congress, reports the file's median household
market income and SPM poverty (everyone, and people under 18) beside ACS 2024
1-year median household income and official poverty, with the correlations
across districts and within states (microcosm#1673). The comparison is
``microcosm.build.us_runtime.district_income_poverty_holdout``: a check outside
the calibration loss, with no threshold.

It runs on any US H5 whose households carry ``congressional_district_geoid``,
published or local, and needs policyengine-us. ACS households need their
``TYPEHUGQ`` too, which marks group quarters. The districts have to be the
119th Congress's: two plans share nearly all district numbers, so a file of
another plan would be compared with the wrong places. A file that names another
plan is refused. The state and district files through December 2026 name none in
the H5: look in the release's ``us_source_coverage.json``, under
``geography_ladder.layer_vintages``, and state it with ``--district-plan``. The
report says who named the plan, and which columns that mark group quarters the
file has. The engine computes household
market income and SPM poverty at the file's own year, in batches of whole
households with the release's SPM selection, as
``tools/us_household_measures.py`` does. The report covers every row, and each
``household_spine`` apart when the file has that column::

    uv run python tools/report_us_district_income_poverty.py \\
        populace_us_2024.h5 --district-plan 119th_congress \\
        --out us_district_income_poverty_holdout.json

``--district-plan`` is for a file that doesn't name its plan itself. A file
that does refuses another one.
"""

from __future__ import annotations

import argparse
import gc
import json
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
#: ACS TYPEHUGQ codes: institutional and noninstitutional group quarters.
ACS_HOUSING_KIND_COLUMN = "TYPEHUGQ"
ACS_GROUP_QUARTERS_KINDS = (2, 3)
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
    poor nor not poor. Neither does a person in the ACS's group quarters, which
    are outside the SPM universe of that survey. The ASEC's group quarters are
    inside the CPS's (``us_runtime.spm_universe_source``), so their people
    count, though the record is no household for the median. The batch comes
    from a household table that passed :func:`require_housing_kinds`.
    """
    from microcosm.build.us_runtime.asec_household_type import (
        ASEC_GROUP_QUARTERS_KINDS,
        ASEC_HOUSEHOLD_KIND_COLUMN,
    )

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

    def kinds(column: str, codes: tuple[int, ...]) -> np.ndarray:
        if column not in household:
            return np.zeros(len(household), dtype=bool)
        return pd.to_numeric(household[column], errors="coerce").isin(codes).to_numpy()

    acs_quarters = kinds(ACS_HOUSING_KIND_COLUMN, ACS_GROUP_QUARTERS_KINDS)
    asec_quarters = kinds(ASEC_HOUSEHOLD_KIND_COLUMN, ASEC_GROUP_QUARTERS_KINDS)
    known, child = np.isfinite(poor) & ~acs_quarters[position], age < CHILD_AGE

    def members(mask: np.ndarray) -> np.ndarray:
        return np.bincount(position[mask], minlength=len(ids))

    rows = {
        "district": household[DISTRICT_COLUMN].to_numpy(),
        "weight": household["household_weight"].to_numpy(dtype=np.float64),
        "group_quarters": acs_quarters | asec_quarters,
        "market_income": income,
        "people": members(known),
        "poor_people": members(known & (poor == 1)),
        "children": members(known & child),
        "poor_children": members(known & child & (poor == 1)),
    }
    if SPINE_COLUMN in household:
        rows["source"] = household[SPINE_COLUMN].astype(str).to_numpy()
    return pd.DataFrame(rows)


def require_housing_kinds(household: pd.DataFrame) -> None:
    """Refuse a file whose ACS group quarters can't be told from its homes.

    Their people are outside the ACS's SPM universe, so an ACS record without
    a valid ``TYPEHUGQ`` would put them into the poverty shares unseen. A row
    of another survey with that code would lose its people from them. A file
    that doesn't name its rows' surveys needs the code on every row.
    """
    from microcosm.build.us_runtime.asec_household_type import (
        invalid_household_kinds,
    )
    from microcosm.build.us_runtime.spm_universe_source import (
        ACS_ARM,
        ACS_HOUSEHOLD_KINDS,
        SPM_UNIVERSE_CHANNEL_ARMS,
    )

    if SPINE_COLUMN in household:
        arms = household[SPINE_COLUMN].astype(object).map(SPM_UNIVERSE_CHANNEL_ARMS)
        if arms.isna().any():
            raise ValueError(
                f"{int(arms.isna().sum())} household(s) have a {SPINE_COLUMN} that "
                f"names no known survey; known: {sorted(SPM_UNIVERSE_CHANNEL_ARMS)}."
            )
        needed, whose = arms.eq(ACS_ARM).to_numpy(), "ACS household(s)"
    else:
        needed = np.ones(len(household), dtype=bool)
        whose = f"household(s) of a file without {SPINE_COLUMN}"
    lacking = int(needed.sum())
    if ACS_HOUSING_KIND_COLUMN in household:
        kind = household[ACS_HOUSING_KIND_COLUMN]
        strays = int((~needed & kind.notna().to_numpy()).sum())
        if strays:
            raise ValueError(
                f"{strays} household(s) of another survey have an ACS "
                f"{ACS_HOUSING_KIND_COLUMN}."
            )
        if lacking:
            unknown, _ = invalid_household_kinds(kind[needed], ACS_HOUSEHOLD_KINDS)
            lacking = int(unknown.sum())
    if lacking:
        raise ValueError(
            f"{lacking} {whose} have no valid {ACS_HOUSING_KIND_COLUMN}, so their "
            "group quarters can't be left out of the poverty shares."
        )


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
    require_housing_kinds(tables["household"])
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


def group_quarters_columns(household: pd.DataFrame) -> dict[str, str]:
    """Whether the file can tell each survey's group quarters from housing units.

    Without the ASEC's column, its group quarters count as households. Without
    the ACS's, the file has no ACS record: :func:`require_housing_kinds`.
    """
    from microcosm.build.us_runtime.asec_household_type import (
        ASEC_HOUSEHOLD_KIND_COLUMN,
    )

    return {
        column: ("read" if column in household else f"not in the file: {consequence}")
        for column, consequence in (
            (ACS_HOUSING_KIND_COLUMN, "it has no ACS record"),
            (
                ASEC_HOUSEHOLD_KIND_COLUMN,
                "ASEC group quarters count as households",
            ),
        )
    }


def _ladder_district_plan(text: str) -> str | None:
    """The district plan among a ladder's vintages; ``None`` without that layer.

    A ladder's record gives each of its layers one vintage; a builder that
    knows no vintages writes an empty one, which says nothing. Raises
    ``ValueError`` for anything else: a layer named twice, a name that no
    ladder has (a damaged ``congressional_district`` would otherwise read as a
    ladder without districts), a vintage that is no text, or damaged JSON.
    """
    from microcosm.build.us_runtime.geography_ladder import (
        US_BLOCK_LADDER_DERIVED_LAYERS,
    )
    from microcosm.build.us_runtime.puma_ladder import US_PUMA_LADDER_DERIVED_LAYERS

    known = {
        "block",
        "puma",
        *US_BLOCK_LADDER_DERIVED_LAYERS,
        *US_PUMA_LADDER_DERIVED_LAYERS,
    }

    def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        layers = dict(pairs)
        if len(layers) < len(pairs):
            raise ValueError("a layer is named twice")
        return layers

    def refuse(constant: str) -> None:
        raise ValueError(f"{constant} is no JSON")

    layers = json.loads(text, object_pairs_hook=once, parse_constant=refuse)
    if not isinstance(layers, dict):
        raise ValueError("no list of layers")
    if unknown := sorted(set(layers) - known):
        raise ValueError(f"no ladder has a layer {unknown[0]!r}")
    for layer, vintage in layers.items():
        if not isinstance(vintage, str) or not vintage or vintage != vintage.strip():
            raise ValueError(f"its layer {layer} names no vintage")
    return layers.get("congressional_district")


def district_plan(path: Path, stated: str | None) -> dict[str, str]:
    """The file's district plan and who says so; any other than the 119th raises.

    Some builders write the plan into the H5's root attributes: as the plan
    that targets were moved to, or among the vintages of a geography ladder's
    layers. All that a file names have to agree.
    """
    from microcosm.build.us_runtime.block_location import (
        POPULACE_BLOCK_LADDER_VINTAGES_ATTR,
    )
    from microcosm.build.us_runtime.congressional_district_vintage import (
        CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR,
        CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
    )
    from microcosm.build.us_runtime.geography_ladder import (
        GEOGRAPHY_LADDER_VINTAGES_ATTR,
    )
    from microcosm.build.us_runtime.h5_io import _hdf_root_attribute_text
    from microcosm.build.us_runtime.puma_ladder import PUMA_LADDER_VINTAGES_ATTR

    declared = {}
    with pd.HDFStore(str(path), mode="r") as store:
        attributes = store.get_node("/")._v_attrs
        target = CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR
        if (text := _hdf_root_attribute_text(attributes, target)) is not None:
            declared[target] = text
        for ladder in (
            POPULACE_BLOCK_LADDER_VINTAGES_ATTR,
            GEOGRAPHY_LADDER_VINTAGES_ATTR,
            PUMA_LADDER_VINTAGES_ATTR,
        ):
            if (text := _hdf_root_attribute_text(attributes, ladder)) is None:
                continue
            try:
                plan = _ladder_district_plan(text)
            except ValueError as error:
                raise SystemExit(
                    f"{path.name}'s {ladder} is damaged: {error}."
                ) from error
            if plan is not None:
                declared[ladder] = plan
    if len(set(declared.values())) > 1:
        raise SystemExit(f"{path.name} names more than one district plan: {declared}.")
    found = next(iter(declared.values()), None)
    plan = stated if found is None else found
    if plan is None:
        raise SystemExit(
            f"{path.name} doesn't say which Congress its districts are for. Its "
            "release's us_source_coverage.json may, under "
            "geography_ladder.layer_vintages. If it's the 119th, rerun with "
            f"--district-plan {CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE}."
        )
    if plan != CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE or stated not in (None, plan):
        raise SystemExit(
            f"{path.name} has districts of {plan}"
            + (f", not {stated}" if stated not in (None, plan) else "")
            + f"; the ACS table is on {CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE}."
        )
    return {"plan": plan, "named_by": "the caller" if found is None else "the file"}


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
    parser.add_argument(
        "--district-plan",
        help="the file's district plan, where its attributes don't name one",
    )
    args = parser.parse_args(argv)
    plan = district_plan(args.dataset, args.district_plan)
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
        "district_plan": plan,
        "group_quarters": group_quarters_columns(tables["household"]),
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
