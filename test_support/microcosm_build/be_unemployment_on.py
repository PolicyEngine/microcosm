"""Belgium's unemployment step switched on, in memory only and on made-up facts.

The pinned feed holds no ONEM fact for 2025, so the package holds no rate row and the
step is off. ``turn_unemployment_on`` lets the generator write its 21 rate rows and the
2025 target from the facts below, marks them active in copies, on top of the jobs step's,
and serves the copies to the builder.

No value here is a published count. The names, dimensions and areas are those of
``packages/onem_rva`` in PolicyEngine/chronicle.
"""

from __future__ import annotations

import functools
import json

from test_support.microcosm_build.be_jobs_on import _fact, jobs_on_documents
from test_support.microcosm_build.be_pay_off import serve
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

SEARCH = "onem_rva.job_search_status"
BASIS = {"onem_rva.admission_basis": "work_sex_household_table"}
BELGIUM = {"level": "country", "id": "BE", "vintage": "current", "name": "Belgium"}
#: Area, its geography, and its made-up jobseekers.
AREAS = {
    "brussels": ({"level": "nuts1", "id": "BE1", "vintage": "NUTS_2024"}, 300),
    "flanders": ({"level": "nuts1", "id": "BE2", "vintage": "NUTS_2024"}, 500),
    "wallonia_excl_dg": (
        {
            "level": "statistical_scope",
            "id": "onem_rva:wallonia_excluding_german_speaking_community",
            "vintage": "current",
        },
        200,
    ),
    "german_speaking_community": (
        {
            "level": "statistical_scope",
            "id": "ostbelgien:deutschsprachige_gemeinschaft",
            "vintage": "nis_2025",
        },
        40,
    ),
}
SEX_TABLE = {"male": 60, "female": 40, "all": 100}
PARTS = {"jobseeker": 1_040, "non_jobseeker": 30, "specific_exemption": 60}
TOTAL = 1_130
RESIDENTS = {
    ("BE1", "male"): 2_000,
    ("BE1", "female"): 2_400,
    ("BE2", "male"): 5_000,
    ("BE2", "female"): 4_000,
    ("BE3", "male"): 1_200,
    ("BE3", "female"): 1_600,
}


def _onem(record_set, geography, dimensions, value, *, total=False, year=2025):
    """One made-up ONEM fact, as Chronicle's packages name it."""

    measure, concept = (
        ("receives_unemployment_benefit", "monthly_average_recipients")
        if total
        else ("monthly_average_payments", "monthly_average_payments")
    )
    return _fact(
        (
            "onem_rva_unemployment",
            measure,
            f"onem_rva.complete_unemployment.{concept}",
        ),
        {"type": "calendar_year", "value": year},
        {"name": geography["id"], **geography},
        f"onem_rva.{record_set}",
        f"onem_rva.{record_set}.v1".replace(f".cy{year}", ""),
        dimensions,
        value,
        role="benefit_recipient",
    )


def _population_keys():
    """The keys that calibration's population rows pin for the same residents.

    So a check on shared facts sees that the new rows read them too.
    """

    listed = {
        entry["name"]: entry
        for entry in builder.read("reference_inventory")["resolved_reads"]
    }
    keys = {}
    for region, sex in RESIDENTS:
        name = f"statbel_population_by_region_sex_age__{region.lower()}__{sex}__a18_64"
        keys[region, sex] = {
            field: listed[name][held][0][field]
            for field, held in (
                ("aggregate_fact_key", "base_facts"),
                ("semantic_fact_key", "semantic_facts"),
            )
        }
    return keys


def last_years_total():
    """The 2024 total that the package reads today, with its own key."""

    (row,) = (
        row
        for row in builder.read("target_references")["target_references"]
        if row["name"] == generator.UNEMPLOYMENT_TARGET
    )
    fact = _onem(
        "unemployment.cy2024.complete_unemployment.country",
        BELGIUM,
        {},
        999,
        total=True,
        year=2024,
    )
    key = row["ledger_selector"].get("aggregate_fact_key")
    return {**fact, "aggregate_fact_key": key}


def unemployment_facts():
    """Every fact that the step's rows need, and some that they must not read."""

    national = "unemployment.cy2025.complete_unemployment"
    facts = [
        last_years_total(),
        _onem(f"{national}.country", BELGIUM, {}, TOTAL, total=True),
    ]
    facts += [
        _onem(f"{national}.parts.country", BELGIUM, {SEARCH: part}, value)
        for part, value in PARTS.items()
    ]
    for area, (geography, value) in AREAS.items():
        table = f"unemployment_region_status.cy2025.{area}"
        seeks = {SEARCH: "jobseeker"}
        facts.append(_onem(table, geography, seeks, value))
        # One status only, and those under 25: other tables of the same office.
        after = {**seeks, "onem_rva.unemployment_status": "after_studies"}
        facts.append(_onem(table, geography, after, 7))
        young = f"unemployment_region_age_duration.cy2025.under_25.{area}"
        facts.append(_onem(young, geography, seeks, 11))
    for sex, value in SEX_TABLE.items():
        table = f"unemployment_sex_household.cy2025.{sex}.country"
        read = {**BASIS, SEARCH: "jobseeker"}
        if sex != "all":
            read["person.sex"] = sex
        facts.append(_onem(table, BELGIUM, read, value))
        alone = {**read, "onem_rva.household_category": "living_alone"}
        facts.append(_onem(table, BELGIUM, alone, 13))
    keys = _population_keys()
    for (region, sex), value in RESIDENTS.items():
        fact = _fact(
            (
                "statbel_population_structure",
                "people",
                "statbel.population_structure.population",
            ),
            {"type": "calendar_year", "value": 2025},
            {"level": "nuts1", "id": region, "vintage": "NUTS_2024", "name": region},
            "statbel.population_structure.cy2025.people.by_nuts1_age_sex",
            "statbel.population_structure.people.by_nuts1_age_sex.v1",
            {"person.age_band": "18_64", "person.sex": sex},
            value,
        )
        facts.append(fact | keys[region, sex])
    return facts


def activate(rows, note):
    """Mark generated rows active, as the generator would once released."""

    for row in rows:
        row["metadata"]["activation_status"] = "active"
        # A row that the generator writes active has no reason.
        row["metadata"].pop("parking_reason", None)
        row["notes"] = note
    return rows


def with_rate_rows(references, inventory):
    """A pre-calibration document with the 21 rows added, still parked."""

    rows, labels, description, operations = generator.add_unemployment_references(
        references["target_references"],
        references["hierarchy"]["target_labels"],
        references["description"],
        references["allowed_value_operations"],
        inventory,
    )
    return references | {
        "description": description,
        "allowed_value_operations": operations,
        "hierarchy": generator._hierarchy(rows, labels),
        "target_references": rows,
    }


@functools.cache
def _documents():
    inventory = generator.Inventory(unemployment_facts())
    documents = jobs_on_documents()
    references = with_rate_rows(documents["precal_references"], inventory)
    added = activate(references["target_references"][-21:], generator.UNEMPLOYMENT_NOTE)

    targets = builder.read("target_references")
    target, label = generator.unemployment_target(inventory)
    activate([target], generator.UNEMPLOYMENT_TARGET_NOTE)
    rows = [
        target if row["name"] == target["name"] else row
        for row in targets["target_references"]
    ]
    labels = {**targets["hierarchy"]["target_labels"], target["name"]: label}
    targets |= {
        "hierarchy": generator._hierarchy(rows, labels),
        "target_references": rows,
    }

    listed = documents["reference_inventory"]
    made = generator._resolved_row(inventory, target, "calibration")
    listed["resolved_reads"] = [
        made if entry["name"] == target["name"] else entry
        for entry in listed["resolved_reads"]
    ] + [generator._resolved_row(inventory, row, "precal") for row in added]

    selection = documents["reference_selection"]
    held = selection["resources"]["target_references"]
    held["exempt"] = [row for row in held["exempt"] if row["name"] != target["name"]]
    return json.dumps(
        documents
        | {
            "precal_references": references,
            "target_references": targets,
        }
    )


def unemployment_on_documents():
    """The documents that both switches change, as copies, keyed by stem."""

    return json.loads(_documents())


def turn_unemployment_on(monkeypatch, tmp_path):
    """Switch both steps on for every document the builder reads, and return them."""

    return serve(monkeypatch, tmp_path, unemployment_on_documents())
