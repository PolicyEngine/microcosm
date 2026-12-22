"""Build Belgium's dated income tax rates from the pinned Chronicle facts.

The 2026 municipal assessment schedule covers income earned in 2025.
Regional rates are transcribed from the official texts cited below.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

BE = (
    Path(__file__).resolve().parents[1]
    / "packages/microcosm-build/src/microcosm/build/be"
)
RECORD_SET = (
    "spf_finances.municipal_pit_surcharge.income_year2025.by_commune_nis2025.v1"
)
INCOME_YEAR = 2025

# The preface pairs income year 2017 with assessment year 2018. Page 22 dates
# the change and section 1.4.6 gives the percentage for each region.
TAX_SURVEY = {
    "url": "https://finance.belgium.be/sites/default/files/Statistieken_SD/FM_MF_TS_StM/TS2018_V01_entire.pdf#page=24",
    "article": "FPS Finance Tax Survey 2018, preface, p. 22 and §1.4.6 (p. 83)",
    "read_at": "2026-12-22",
}
# last_income_year bounds the years covered by this resource. Extending
# coverage requires checking the regional legislation again.
REGIONAL = [
    {
        "region_nuts1": "BE1",
        "first_income_year": 2017,
        "last_income_year": 2026,
        "rate": "32.591",
        "source": TAX_SURVEY,
    },
    {
        "region_nuts1": "BE2",
        "first_income_year": 2017,
        "last_income_year": 2026,
        "rate": "33.257",
        "source": TAX_SURVEY,
    },
    {
        "region_nuts1": "BE3",
        "first_income_year": 2017,
        "last_income_year": 2026,
        "rate": "33.257",
        "source": {
            "url": "https://wallex.wallonie.be/files/pdfs/14/10374_D%C3%A9cret_portant_diverses_modifications_fiscales_01-01-2018-.pdf#page=9",
            "article": "Décret du 13 décembre 2017 portant diverses modifications fiscales, articles 33 et 39",
            "read_at": "2026-12-22",
        },
    },
]


def communal_rates(document: dict, income_year: int) -> dict[str, Decimal]:
    """Return fractions by NIS code for exactly the requested income year."""
    schedules = document["communal"]
    for schedule in schedules:
        if schedule["income_year"] == income_year:
            return {
                row["commune_nis"]: Decimal(row["rate"]) / 100
                for row in schedule["rows"]
            }
    years = sorted(schedule["income_year"] for schedule in schedules)
    raise ValueError(
        f"No communal rates for income year {income_year}, available years: {years}"
    )


def regional_rate(document: dict, region_nuts1: str, income_year: int) -> Decimal:
    """Return a fraction only within a documented regional coverage interval."""
    available = []
    for row in document["regional"]:
        if row["region_nuts1"] != region_nuts1:
            continue
        first, last = row["first_income_year"], row["last_income_year"]
        if first <= income_year <= last:
            return Decimal(row["rate"]) / 100
        available.append(f"{first}-{last}")
    raise ValueError(
        f"No regional rate for {region_nuts1} in income year {income_year}, "
        f"available years: {', '.join(available) or 'none'}"
    )


def _pinned_facts(path: Path, expected_sha256: str):
    # Hash the whole feed, retaining only candidate lines until the pin passes.
    digest = hashlib.sha256()
    marker = RECORD_SET.encode()
    candidates = []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if marker in line:
                candidates.append(line)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"Chronicle facts SHA-256 mismatch for {path}")
    for line in candidates:
        # Keep the publisher's decimal spelling, including any trailing zeroes.
        fact = json.loads(line, parse_float=str)
        if fact.get("layout", {}).get("record_set_spec_id") == RECORD_SET:
            yield fact


def generate(facts: Path) -> dict:
    pin = json.loads((BE / "chronicle_feed.json").read_bytes())["facts_sha256"]
    support = json.loads((BE / "transport_atomic_geography_support.json").read_bytes())
    communes = {row["codes"]["commune_nis"] for row in support["rows"]}
    rows = {}
    keys = set()
    source = None
    for fact in _pinned_facts(facts, pin):
        geography = fact["geography"]
        code = geography["id"]
        key = fact["aggregate_fact_key"]
        if code in rows or key in keys:
            raise ValueError(f"Duplicate communal rate for {code} or fact key {key}")
        if fact["observed_measure"]["unit"] != "percent":
            raise ValueError(f"{code}: expected unit percent")
        if fact["period"] != {"type": "tax_year", "value": INCOME_YEAR}:
            raise ValueError(f"{code}: expected tax_year {INCOME_YEAR}")
        if fact["assertion"] != "observation":
            raise ValueError(f"{code}: expected observation")
        if geography["vintage"] != "nis_2025":
            raise ValueError(f"{code}: expected nis_2025")
        rate = str(fact["value"])
        if not 0 <= Decimal(rate) <= 100:
            raise ValueError(f"{code}: rate outside 0 to 100 percent: {rate}")
        provenance = {
            field: fact["source"][field]
            for field in ("url", "source_sha256", "extracted_at")
        }
        if source is not None and source != provenance:
            raise ValueError(f"{code}: inconsistent communal rate source")
        source = provenance
        keys.add(key)
        rows[code] = {
            "commune_nis": code,
            "name": geography["name"],
            "rate": rate,
            "aggregate_fact_key": key,
        }

    if source is None or rows.keys() != communes:
        raise ValueError(
            f"Communes differ from geography support: missing {sorted(communes - rows.keys())}, "
            f"unexpected {sorted(rows.keys() - communes)}"
        )
    return {
        "schema_version": 1,
        "country": "be",
        "unit": "percent",
        "communal": [
            {
                "income_year": INCOME_YEAR,
                "assessment_year": INCOME_YEAR + 1,
                "source": {
                    **source,
                    "consumer_facts_sha256": pin,
                    "record_set_spec_id": RECORD_SET,
                },
                "rows": [rows[code] for code in sorted(rows)],
            }
        ],
        "regional": REGIONAL,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    document = generate(args.facts)
    rendered = (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode()
    output = BE / "additional_tax_rates.json"
    if args.check:
        if not output.is_file() or output.read_bytes() != rendered:
            raise SystemExit(f"Stale Belgian additional tax rates: {output}")
        print("Belgian additional tax rates: current")
    else:
        output.write_bytes(rendered)


if __name__ == "__main__":
    main()
