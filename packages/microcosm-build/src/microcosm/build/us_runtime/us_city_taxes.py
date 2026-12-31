"""Resident city inputs for diagnostics. No place of work is inferred."""

from typing import NamedTuple

import re

import numpy as np
import pandas as pd


class City(NamedTuple):
    state: str
    fips: int
    county: int | None
    place: int | None
    flag: str
    entity: str
    output: str
    source: str


GAZETTEER = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/"
COUNTIES = GAZETTEER + "2020_Gaz_counties_national.zip"
PLACES = GAZETTEER + "2020_Gaz_place_national.zip"
CITIES = {
    "Denver": City(
        "CO",
        8,
        8031,
        None,
        "in_denver",
        "household",
        "co_denver_property_tax_relief",
        COUNTIES,
    ),
    "Philadelphia": City(
        "PA",
        42,
        42101,
        None,
        "pa_philadelphia_wage_tax_resident",
        "person",
        "pa_philadelphia_wage_tax",
        COUNTIES,
    ),
    "Wilmington": City(
        "DE",
        10,
        None,
        77580,
        "in_wilmington",
        "household",
        "de_wilmington_earned_income_tax",
        PLACES,
    ),
    "Yonkers": City(
        "NY",
        36,
        None,
        84000,
        "in_yonkers",
        "household",
        "ny_yonkers_income_tax",
        PLACES,
    ),
}
EARNINGS = "employment_income_before_lsr"
WAGE_RULE = {
    "city": "Philadelphia",
    "entity": "person",
    "input": EARNINGS,
    "output": "pa_philadelphia_wage_tax_taxable_wages",
    "source": "https://www.phila.gov/media/20200131115216/Philadelphia-Income-Tax-Regulations-compiled-2020-january.pdf",
}
LIMITS = (
    "Resident estimates only. We cannot identify nonresidents working in "
    "Philadelphia, Wilmington or Yonkers. Wilmington and Yonkers nonresident "
    "earnings, Philadelphia's reduced rate and Denver's occupational tax "
    "are not estimated."
)


def codes(raw, index, name, width):
    if raw is None:
        raw = pd.Series(index=index, dtype=object)
    raw = raw.astype(object).map(lambda x: x.decode() if isinstance(x, bytes) else x)
    raw = raw.where(raw.notna(), np.nan).replace(r"^\s*$", np.nan, regex=True)
    digits = re.compile(rf"[0-9]{{{width}}}")
    if any(isinstance(x, str) and not digits.fullmatch(x) for x in raw):
        raise ValueError(f"Invalid {name}")
    values = pd.to_numeric(raw)
    if not values.dropna().between(0, 10**width - 1).all():
        raise ValueError(f"Invalid {name}")
    return values.astype("Int64")


def city_inputs(household, person):
    """Return household columns, person columns and an unrounded audit record.

    Decide availability over the entire file before splitting into batches.
    """
    homes = household["household_id"]
    links = person["person_household_id"]
    if homes.isna().any() or homes.duplicated().any() or not links.isin(homes).all():
        raise ValueError("Invalid household links")

    def broadcast(values):
        return links.map(pd.Series(values.to_numpy(), index=homes))

    state = codes(household.get("state_fips"), homes.index, "state_fips", 2)
    county = codes(household.get("county_fips"), homes.index, "county_fips", 5)
    place = codes(household.get("place_fips"), homes.index, "place_fips", 5)
    block = codes(household.get("block_geoid"), homes.index, "block_geoid", 15)
    # The build writes "" for a block in no place. That is an answer.
    if "place_fips" in household:
        empty = household["place_fips"].isin(["", b""])
        place = place.mask(empty & block.notna(), 0)
    if (block // 10**10 != county).any():
        raise ValueError("block_geoid outside county")
    if (county // 1000 != state).any():
        raise ValueError("county_fips outside state")
    weights = household.get("household_weight", pd.Series(1.0, index=homes.index))
    if not np.isfinite(weights).all() or weights.isna().any() or (weights < 0).any():
        raise ValueError("Invalid household_weight")
    pw = broadcast(weights)
    wages = pd.to_numeric(
        person.get(EARNINGS, pd.Series(np.nan, index=person.index))
    ).clip(lower=0)
    tables = {"household": household, "person": person}
    columns = {key: pd.DataFrame(index=value.index) for key, value in tables.items()}
    missing = {}
    cities = {}

    def add(entity, name, values):
        if name in tables[entity]:
            old = tables[entity][name]
            if old.isna().any() or not old.eq(values).all():
                raise ValueError(f"Conflicting {name}")
        columns[entity][name] = values

    for name, rule in CITIES.items():
        if rule.county is not None:
            area, column, code = county, "county_fips", rule.county
        else:
            area, column, code = place, "place_fips", rule.place
        # The report scores homes by state, so a city needs both.
        unknown = area.isna() | state.isna()
        resident = (state == rule.fips) & (area == code)
        reason = " or ".join(
            key
            for key, series in (("state_fips", state), (column, area))
            if series.isna().any() or key not in household
        )
        if unknown.any() or (homes.empty and reason):
            detail = {"missing": reason, "homes": int(unknown.sum())}
            missing[rule.flag] = detail
            if name == WAGE_RULE["city"]:
                missing[WAGE_RULE["output"]] = detail
            continue
        resident = resident.astype(bool)
        people = broadcast(resident).astype(bool)
        add(rule.entity, rule.flag, people if rule.entity == "person" else resident)
        valid = np.isfinite(wages[people].to_numpy(dtype=float, na_value=np.nan)).all()
        if name == WAGE_RULE["city"]:
            if not valid:
                raise ValueError("Missing Philadelphia resident wage")
            add(WAGE_RULE["entity"], WAGE_RULE["output"], wages.where(people, 0))
        cities[name] = {
            "homes": float(weights[resident].sum()),
            "people": float(pw[people].sum()),
            "earners": float(pw[people & (wages > 0)].sum()) if valid else None,
            "wages": float((pw[people] * wages[people]).sum()) if valid else None,
        }
    audit = {"cities": cities, "unavailable": missing, "scope": LIMITS}
    return columns["household"], columns["person"], audit
