"""Build Belgium's dated income tax rates from the pinned Chronicle facts.

The 2026 municipal assessment schedule covers income earned in 2025.
Regional rates follow the laws cited below, with how each text was read.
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

# A source without a "url" was read from a copy whose address was not recorded.
# "inferred" says what a row's years rest on beyond the texts it cites.
AUTONOMY_FACTOR = {
    "article": "Royal decree of 19 December 2017 (numac 2017032216), articles 1 and 2: the autonomy factor f is 24.957% from assessment year 2018",
    "url": "https://etaamb.openjustice.be/fr/arrete-royal-du-19-decembre-2017_n2017032216.html",
    "read_as": "etaamb copy of the Moniteur belge text",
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
        "sources": [
            {
                "article": "Ordinance of 12 December 2016 (numac 2016031878), articles 31 and 45: [100/(100-f)] x [99.5-(100-f)], rounded up to the thousandth, from assessment year 2018",
                "url": "https://etaamb.openjustice.be/fr/ordonnance-du-12-decembre-2016_n2016031878.html",
                "read_as": "etaamb copy of the Moniteur belge text",
                "read_at": "2026-12-22",
            },
            AUTONOMY_FACTOR,
            {
                "article": "Brussels Parliament document A-338/1 (26 October 2026), commentary on article 2 and article 3: the rate is 32.591% today, and the draft applies 31.258% from assessment year 2028 (income year 2027)",
                "url": "https://weblex.irisnet.be/data/crb/doc/2026-27/154893/images.pdf",
                "read_as": "official text of the draft ordinance",
                "read_at": "2026-12-22",
            },
        ],
        "inferred": "The adopted ordinance was not found. Income year 2026 assumes it keeps the draft's start year, as RTBF reported on 18 December 2026.",
    },
    {
        "region_nuts1": "BE2",
        "first_income_year": 2017,
        "last_income_year": 2026,
        "rate": "33.257",
        "sources": [
            {
                "article": "Special financing law of 16 January 1989, article 81quater, 1°: f/(1-f), rounded to three decimals, until a region adopts its own rules",
                "url": "https://codex.vlaanderen.be/Portals/Codex/documenten/1006968.html",
                "read_as": "official consolidated text, stated as valid on 22/12/2026",
                "read_at": "2026-12-22",
            },
            AUTONOMY_FACTOR,
            {
                "article": "Flemish government, Algemene toelichting for the 2026 budget (VR 2025 1710 DOC.0946/7), Tabel III-9 and the 'Belasting Staat' table, with FPS Finance figures for assessment year 2026 (income year 2025)",
                "read_as": "official tables, rate computed: 10,616,454 / (42,538,516 x 0.75043) = 33.257%",
                "read_at": "2026-12-22",
            },
        ],
        "inferred": "Flanders has set no rate of its own. This is a search result, not a quoted text. Every income year except 2025 rests on it.",
    },
    {
        "region_nuts1": "BE3",
        "first_income_year": 2017,
        "last_income_year": 2026,
        "rate": "33.257",
        "sources": [
            {
                "article": "Decree of 13 December 2017 (numac 2017032048), articles 33 and 39: 33.257% from assessment year 2018, with no end date",
                "url": "https://etaamb.openjustice.be/fr/decret-du-13-decembre-2017_n2017032048.html",
                "read_as": "etaamb copy of the Moniteur belge text",
                "read_at": "2026-12-22",
            },
        ],
        "inferred": "No later decree changed the rate. A search found none, but no consolidated text was checked.",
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
