"""Belgium's job step switched on, in memory only and on made-up facts.

The pinned feed holds no ONSS table 6, so the package holds no job row and the step is
off. ``turn_jobs_on`` lets the generator write its 360 rows from the facts below,
marks them active in copies, and serves the copies to the builder.

No value here is a published count. ``job_facts`` works each one out from its
quarter, place, sex and age. The 72 rates all differ, and so do a cell's quarters: no
other set of its four quarters has the same mean.
"""

from __future__ import annotations

import hashlib
import json

from test_support.microcosm_build.be_pay_off import serve
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

REGIONS = ("BE1", "BE2", "BE3")
#: Made-up employees per 1,000 residents and per point of a cell's size, by quarter.
QUARTER_SIZES = dict(zip(generator.JOB_QUARTERS, (8, 10, 11, 12), strict=True))
#: How the residents of 70 and over split into Statbel's four bands, in tenths.
OLD_BANDS = {"70_74": 4, "75_79": 3, "80_84": 2, "85_plus": 1}


def _fact(source, period, geography, record_set, spec, dimensions, value, **entity):
    """One made-up fact, with the fields the shared compiler reads."""

    name, measure, concept = source
    cell = json.dumps([record_set, geography["id"], dimensions], sort_keys=True)
    key = hashlib.sha256(cell.encode()).hexdigest()[:24]
    return {
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{key}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{key}",
        "observed_measure": {
            "source_name": name,
            "source_measure_id": measure,
            "source_concept": concept,
            "unit": "count",
        },
        "entity": {"name": "person", **entity},
        "period": period,
        "geography": geography,
        "layout": {"record_set_id": record_set, "record_set_spec_id": spec},
        "dimensions": dimensions,
        "dimension_labels": {name: name for name in dimensions},
        "dimension_value_labels": {
            name: {value: value} for name, value in dimensions.items()
        },
        "assertion": "observation",
        "value": value,
        "aggregation": {"method": "sum"},
        "label": "Made-up fact for a test",
    }


def _onss_fact(table, spec, quarter, name, group, dimensions, value):
    """One made-up count of employees. Its record set covers one quarter and group."""

    label = quarter.replace("-", "")
    text = json.dumps([label, *group], ensure_ascii=False)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    return _fact(
        (name, "employed_workers", "rsz.employed_workers"),
        {"type": "quarter", "value": quarter},
        {"level": "country", "id": "BE", "vintage": "current", "name": "Belgium"},
        f"rsz.{table}.{label}.{digest}.employed_workers",
        spec,
        dimensions,
        value,
        role="employee",
    )


def _cell_sizes(region, sex, age):
    """A cell's made-up residents per district, and its employees per 1,000."""

    cell = 24 * region + 12 * sex + age
    return 100 + cell, 6 + cell


def job_facts():
    """Every fact the job rows need: tables 6 and 17 by quarter, and residents."""

    facts = []
    places = [
        (region, position, district)
        for region, name in enumerate(REGIONS)
        for position, district in enumerate(generator.JOB_DISTRICTS[name])
    ] + [
        (None, position, place)
        for position, place in enumerate(generator.JOB_OTHER_PLACES, start=1)
    ]
    ages = [age_class for _, age_class, *_ in generator.JOB_AGES]
    pay_classes = [label for _, label, _, _ in generator.WAGE_CLASSES]
    for quarter, size in QUARTER_SIZES.items():
        for sex, sex_label in enumerate(generator.JOB_SEXES.values()):
            for age, age_class in enumerate(ages):
                total = 0
                for region, position, place in places:
                    dimensions = {
                        "rsz.age_class": age_class,
                        "rsz.residence_district": place,
                        "rsz.sex": sex_label,
                    }
                    if region is None:
                        value = 1_000 * position + 100 * age + 10 * sex + size
                    else:
                        dimensions["rsz.residence_region"] = REGIONS[region]
                        residents, employees = _cell_sizes(region, sex, age)
                        value = residents * employees * size + position
                    total += value
                    facts.append(
                        _onss_fact(
                            "t6",
                            generator.JOB_SPEC,
                            quarter,
                            "rsz_employment_by_residence",
                            [sex_label, age_class],
                            dict(sorted(dimensions.items())),
                            value,
                        )
                    )
                # Table 17's whole count sits in its first pay class.
                for pay_class in (*pay_classes, generator.WAGE_UNKNOWN_CLASS):
                    facts.append(
                        _onss_fact(
                            "t17",
                            generator.WAGE_SPEC,
                            quarter,
                            "rsz_employment_daily_wage_class",
                            [sex_label, pay_class],
                            {
                                "rsz.age_class": age_class,
                                "rsz.daily_wage_class": pay_class,
                                "rsz.sex": sex_label,
                            },
                            total if pay_class == pay_classes[0] else 0,
                        )
                    )
    for region, name in enumerate(REGIONS):
        districts = len(generator.JOB_DISTRICTS[name])
        for sex, sex_name in enumerate(generator.JOB_SEXES):
            for age, (_, _, first, _, bands) in enumerate(generator.JOB_AGES):
                residents, _ = _cell_sizes(region, sex, age)
                ending = "15_to_59" if first < 60 else "60_plus"
                for band in bands:
                    tenths = OLD_BANDS.get(band, 10)
                    facts.append(
                        _fact(
                            (
                                "statbel_population_structure",
                                "people",
                                "statbel.population_structure.population",
                            ),
                            {"type": "calendar_year", "value": 2025},
                            {
                                "level": "nuts1",
                                "id": name,
                                "vintage": "NUTS_2024",
                                "name": name,
                            },
                            "statbel.population_structure.cy2025.people."
                            f"by_nuts1_age_sex_{ending}",
                            f"statbel.population_structure.by_nuts1_age_sex_{ending}.v1",
                            {"person.age_band": band, "person.sex": sex_name},
                            100 * residents * districts * tenths,
                        )
                    )
    return facts


def activate(rows):
    """Mark generated job rows active, as the generator would once released."""

    for row in rows:
        row["metadata"]["activation_status"] = "active"
        del row["metadata"]["parking_reason"]
        row["notes"] = generator.JOB_NOTE
    return rows


def jobs_on_documents():
    """The documents the switch changes, as copies, keyed by stem."""

    inventory = generator.Inventory(job_facts())
    references = builder.read("precal_references")
    packaged = references["target_references"]
    rows, labels, description = generator.add_job_references(
        packaged,
        references["hierarchy"]["target_labels"],
        references["description"],
        inventory,
    )
    added = activate(rows[len(packaged) :])
    references |= {
        "description": description,
        "hierarchy": generator._hierarchy(rows, labels),
        "target_references": rows,
    }
    listed = builder.read("reference_inventory")
    listed["resolved_reads"] += [
        generator._resolved_row(inventory, row, "precal") for row in added
    ]
    profile = builder.read("donor_profile")
    profile["version"] = 4
    profile["choices"]["weeks_looking_not_asked"] = "read_zero"
    return {
        "precal_references": references,
        "reference_inventory": listed,
        "donor_profile": profile,
    }


def turn_jobs_on(monkeypatch, tmp_path):
    """Switch the step on for every document the builder reads, and return them."""

    return serve(monkeypatch, tmp_path, jobs_on_documents())
