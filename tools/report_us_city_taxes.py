"""Compare resident city inputs with the inputs in a finished US file."""

import argparse
import gc
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.us_city_taxes import (
    CITIES,
    WAGE_RULE,
    city_inputs,
    codes,
)
from microcosm.frame.adapters.engine_release import release_engine_simulation

CORE = (
    "state_income_tax",
    "local_income_tax",
    "local_income_tax_before_refundable_credits",
    "income_tax",
    "household_net_income",
)
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
CITY_TAXES = {c.output for c in CITIES.values() if c.output.endswith("_tax")}
SUPPRESSED = "suppressed"
CHUNK = 25_000


def _chunks(store, key, positions=None):
    """Fixed HDF tables permit row slices but not column projections."""
    storer = store.get_storer(key)
    size = storer.nrows if storer.is_table else storer.shape[0]
    for start in range(0, size, CHUNK):
        if positions is not None:
            take = positions[(positions >= start) & (positions < start + CHUNK)]
            if not len(take):
                continue
        part = store.select(key, start=start, stop=start + CHUNK)
        part.index = pd.RangeIndex(start, start + len(part))
        yield part if positions is None else part.loc[take]


def _project(store, entity, names):
    return pd.concat(
        [
            part.loc[:, part.columns.isin(names)].copy()
            for part in _chunks(store, entity)
        ]
    )


def _score(tables, year):
    from policyengine_us import Microsimulation
    from policyengine_us.data import USSingleYearDataset

    dataset = USSingleYearDataset(time_period=year, **tables)
    sim = Microsimulation(dataset=dataset, dataset_end_year=year)
    try:
        params = sim.tax_benefit_system.parameters(str(year)).gov.household
        benefits = {
            *params.household_benefits,
            *params.household_state_benefits,
            *params.household_local_benefits,
            "de_liheap",
        }
        names = dict.fromkeys(
            [*CORE, *(city.output for city in CITIES.values()), *sorted(benefits)]
        )
        return {
            name: np.array(sim.calculate(name, year, map_to="household"), dtype=float)
            for name in names
        }
    finally:
        release_engine_simulation(sim)


def _pair(pair):
    return {
        key: round(value, -6)
        for key, value in zip(("before", "after"), pair, strict=True)
    }


def _report(store, year, batch):
    flags = [city.flag for city in CITIES.values()]
    homes = _project(
        store,
        "household",
        [
            "household_id",
            "household_weight",
            "state_fips",
            "county_fips",
            "place_fips",
            "block_geoid",
            *flags,
        ],
    )
    people = _project(
        store,
        "person",
        [
            "person_household_id",
            *(f"person_{g}_id" for g in GROUPS),
            WAGE_RULE["input"],
            WAGE_RULE["output"],
            *flags,
        ],
    )
    extra_h, extra_p, audit = city_inputs(homes, people)
    states = codes(homes.get("state_fips"), homes.index, "state_fips", 2)
    selected = homes.index[states.isin([c.fips for c in CITIES.values()])]
    group_ids = {g: _project(store, g, [f"{g}_id"])[f"{g}_id"] for g in GROUPS}
    totals = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    changed = defaultdict(int)
    resident_totals = defaultdict(lambda: np.zeros(2))
    masks = {}
    for name, city in CITIES.items():
        if name not in audit["cities"]:
            continue
        if city.entity == "person":
            ids = people.loc[extra_p[city.flag], "person_household_id"]
            masks[name] = homes.household_id.isin(ids)
        else:
            masks[name] = extra_h[city.flag]

    for start in range(0, len(selected), batch):
        rows = selected[start : start + batch]
        members = people.person_household_id.isin(homes.household_id.loc[rows])
        positions = {"household": rows, "person": people.index[members]}
        for group, ids in group_ids.items():
            in_batch = people.loc[members, f"person_{group}_id"]
            positions[group] = ids.index[ids.isin(in_batch)]
        tables = {
            key: pd.concat(list(_chunks(store, key, index))).reset_index(drop=True)
            for key, index in positions.items()
        }
        hh = tables["household"]
        if "household_weight" not in hh:
            hh["household_weight"] = 1.0
        weights = hh.household_weight.to_numpy(dtype=float)
        before = _score(tables, year)
        gc.collect()
        for entity, extra in (("household", extra_h), ("person", extra_p)):
            for col in extra:
                if col not in tables[entity]:
                    tables[entity][col] = extra.loc[positions[entity], col].to_numpy()
        after = _score(tables, year)
        gc.collect()
        for name, city in CITIES.items():
            state = city.state
            mask = (states.loc[rows] == city.fips).to_numpy(dtype=bool)
            if not mask.any():
                continue
            for key, base in before.items():
                diff = base[mask] != after[key][mask]
                changed[state, key] += int(diff.sum())
                totals[state][key] += [
                    weights[mask] @ values[mask] for values in (base, after[key])
                ]
            if name in masks:
                local = masks[name].loc[rows].to_numpy()
                resident_totals[name] += [
                    weights[local] @ run[city.output][local] for run in (before, after)
                ]

    result = {
        "year": year,
        "scope": (
            audit["scope"]
            + " Only Philadelphia uses the taxable wage input. Wilmington also "
            "counts self-employment. Yonkers uses net state tax, which can "
            "produce a negative surcharge after refundable credits in this model."
        ),
        "units": (
            "Counts rounded to thousands and dollars to millions. "
            "Missing-home counts are unweighted. Other totals use household weights."
        ),
        "states": {},
        "cities": {},
        "unavailable": {
            key: {
                "missing": item["missing"],
                "homes": round(item["homes"], -3)
                if item["homes"] >= 10
                else SUPPRESSED,
            }
            for key, item in audit["unavailable"].items()
        },
    }
    for name, city in CITIES.items():
        state = city.state
        result["states"][state] = SUPPRESSED
        if (states == city.fips).sum() >= 10:
            result["states"][state] = {
                key: _pair(pair)
                if key in CORE or changed[state, key] >= 10
                else SUPPRESSED
                for key, pair in totals[state].items()
                if key in CORE or (changed[state, key] and key not in CITY_TAXES)
            }
        if name not in masks:
            result["cities"][name] = f"Unavailable, see {city.flag}"
            continue
        if masks[name].sum() < 10:
            result["cities"][name] = SUPPRESSED
            continue
        stats = audit["cities"][name]
        residents = people.person_household_id.isin(homes.household_id[masks[name]])
        pay = pd.to_numeric(
            people.get(WAGE_RULE["input"], pd.Series(index=people.index, dtype=float))
        )
        enough = (residents & (pay > 0)).sum() >= 10 and stats["wages"] is not None
        hidden = SUPPRESSED if stats["wages"] is not None else "Missing wages"
        summary = {
            "homes": round(stats["homes"], -3),
            "people": round(stats["people"], -3),
            "residents_with_wages": round(stats["earners"], -3) if enough else hidden,
            "positive_wages": round(stats["wages"], -6) if enough else hidden,
            city.output: _pair(resident_totals[name]),
        }
        if name == WAGE_RULE["city"]:
            initial = stats["wages"] if WAGE_RULE["output"] in people else 0
            summary["taxable_wages"] = (
                _pair((initial, stats["wages"])) if enough else hidden
            )
        result["cities"][name] = summary
    return result


def report(path, year=2024, batch=2000):
    if batch < 1:
        raise ValueError("Batch must be positive")
    with pd.HDFStore(path, mode="r") as store:
        return _report(store, year, batch)


def markdown(result):
    lines = [
        f"# City residents in {result['year']}",
        "",
        result["scope"],
        result["units"],
    ]
    for section in ("cities", "states", "unavailable"):
        lines.extend(["", f"## {section.title()}", ""])
        for name, values in result[section].items():
            lines.append(f"### {name}")
            if isinstance(values, dict):
                for key, value in values.items():
                    if isinstance(value, dict):
                        value = f"{value['before']:,.0f} before → {value['after']:,.0f} after"
                    lines.append(f"- {key} — {value}")
            else:
                lines.append(values)
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--batch", type=int, default=2000)
    args = parser.parse_args()
    paths = [args.file, args.json_out]
    if args.markdown_out:
        paths.append(args.markdown_out)
    for i, path in enumerate(paths):
        for other in paths[:i]:
            if path.resolve() == other.resolve() or (
                path.exists() and other.exists() and path.samefile(other)
            ):
                parser.error("Input and output files must be distinct")
    try:
        result = report(args.file, args.year, args.batch)
    except Exception:
        parser.error(
            "Cannot score file. Check entity links, geography, wages and existing inputs."
        )
    args.json_out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.markdown_out:
        args.markdown_out.write_text(markdown(result))


if __name__ == "__main__":
    main()
