"""Belgium's pension step switched on, in memory only and on made-up facts.

The pinned feed holds neither PensionStat's counts nor SFPD's bands by sex, so the
package holds no active pension row and the step is off. ``turn_pensions_on`` starts
from the job step switched on (``be_jobs_on``). It lets the generator write the 72 rate
rows, and with ``amounts`` the 98 band rows too, from the facts below, marks them active
in copies, and serves the copies to the builder. With ``unemployment`` it starts from
the unemployment step switched on (``be_unemployment_on``), so all three steps are on.

``CELLS`` is published: pensioners are PensionStat's (Federal Pensions Service and
Sigedis, January 2025, CC0), summed from its published cells, and residents are
Eurostat's ``demo_r_pjangrp3`` on 1 January 2025. How a count is spread over its cells
is made up. So are all amount bands, the removed shares, the stretch and the tail.
"""

from __future__ import annotations

import copy
import functools
import itertools
import json
from hashlib import sha256

import numpy as np
import pandas as pd

from microcosm.build.transport.compose import (
    TransportGraphConfig,
    compose_transport_graph,
    load_transport_spec,
)
from microcosm.build.transport.registry import register_transport_population_kernels
from microcosm.build.transport.target_kernels import CALIBRATION_PREPARE
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.graph import KernelRegistry, Owned, Population
from microcosm.graph.canonical import canonical_json
from microcosm.graph.executor import _project_context
from test_support.microcosm_build.be_jobs_on import _fact, jobs_on_documents
from test_support.microcosm_build.be_pay_off import serve
from test_support.microcosm_build.be_unemployment_on import unemployment_on_documents
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

BANDS = ("60_64", "65_69", "70_74", "75_79", "80_84", "85_plus")
#: Published cells, pensioners and residents, by sex, region and age band.
CELLS = {
    ("female", "BE1"): (
        (75, 3_901, 30_904),
        (102, 19_841, 25_537),
        (98, 16_985, 21_692),
        (99, 14_688, 18_641),
        (91, 10_342, 13_094),
        (177, 14_750, 17_248),
    ),
    ("female", "BE2"): (
        (95, 73_250, 234_556),
        (114, 186_282, 211_277),
        (111, 151_453, 180_419),
        (109, 126_981, 157_892),
        (100, 89_511, 111_105),
        (194, 130_718, 147_217),
    ),
    ("female", "BE3"): (
        (94, 32_976, 124_352),
        (112, 100_630, 115_063),
        (111, 85_596, 100_613),
        (106, 73_537, 86_741),
        (98, 44_368, 51_859),
        (196, 61_566, 67_576),
    ),
    ("male", "BE1"): (
        (63, 2_893, 30_453),
        (83, 19_391, 22_302),
        (85, 15_299, 17_182),
        (84, 11_625, 13_054),
        (81, 7_515, 8_449),
        (128, 7_209, 8_018),
    ),
    ("male", "BE2"): (
        (90, 85_982, 235_858),
        (102, 199_543, 205_658),
        (97, 164_994, 168_718),
        (102, 135_381, 138_632),
        (91, 84_810, 86_797),
        (160, 82_798, 84_054),
    ),
    ("male", "BE3"): (
        (89, 34_505, 119_487),
        (96, 100_101, 104_231),
        (100, 83_393, 86_230),
        (97, 66_459, 68_528),
        (92, 34_284, 35_388),
        (156, 31_764, 32_557),
    ),
}
# The labels, written by hand.
SEXES = {"female": "V", "male": "M"}
HOMES = {"BE1": "BRU", "BE2": "VLA", "BE3": "WAL"}
AGES = {
    "60_64": ("b) 60-64",),
    "65_69": ("c) 65-69",),
    "70_74": ("d) 70-74",),
    "75_79": ("e) 75-79",),
    "80_84": ("f) 80-84",),
    "85_plus": ("g) 85-89", "h) >=90"),
}
STATUSES = ("Gehuwd", "Gescheiden", "Ongehuwd", "Weduwnaar/Weduwe")
NATIONALITIES = ("BE", "EU", "N-EU")
TYPES = ("RP", "OP", "RP_OP")
SCHEMES = (
    "Werknemer",
    "Ambtenaar",
    "Werknemer_Ambtenaar",
    "Werknemer_Zelfstandige",
    "Werknemer_Zelfstandige_Ambtenaar",
    "Zelfstandige",
    "Zelfstandige_Ambtenaar",
)
CAREERS = {
    "Zuivere loopbaan werknemer": 60,
    "Zuivere loopbaan zelfstandige": 10,
    "Gemengde loopbaan werknemer en zelfstandige": 30,
}
#: Made up: the share of the bands under EUR 1,000 taken out, the stretch for people
#: with a civil-service pension, and the exponent of the open band's tail.
REMOVED = {"female": 0.25, "male": 0.5}
STRETCH = {"female": 1.5, "male": 1.25}
TAIL = 10


def made_up_band(sex, index):
    """How many people of one sex are in source band 0 to 25, all careers."""

    return 1_000 * (index + 1 if sex == "female" else 26 - index)


def _pensioner(home, place, sex, age, status, nationality, kind, scheme, value):
    regions = {label: region for region, label in HOMES.items()}
    region = regions.get(home)
    return _fact(
        ("sfpd_pensions", "aantal", "pensionstat.gepensioneerden.aantal"),
        {"type": "month", "value": "2025-01"},
        {
            "level": "nuts1" if region else "statistical_scope",
            "id": region or "pensionstat:residence:BUI",
            "vintage": "NUTS_2024" if region else "pensionstat_2025",
            "name": place,
        },
        "pensionstat.2025.gepensioneerden",
        "pensionstat.gepensioneerden.v1",
        {
            "pensionstat.burgerlijke_staat": status,
            "pensionstat.geslacht": sex,
            "pensionstat.leeftijdsklasse": age,
            "pensionstat.nationaliteit": nationality,
            "pensionstat.pensioentype": kind,
            "pensionstat.stelsel": scheme,
            "pensionstat.woonplaats": home,
        },
        value,
        role="benefit_recipient",
    )


def pensioner_facts():
    """PensionStat's cells, and beside them people whom no row may read."""

    facts = []
    for (sex, region), bands in CELLS.items():
        for band, (cells, pensioners, _) in zip(BANDS, bands, strict=True):
            places = list(
                itertools.islice(
                    itertools.product(
                        SCHEMES, STATUSES, NATIONALITIES, TYPES, AGES[band]
                    ),
                    cells,
                )
            )
            for index, (scheme, status, nationality, kind, age) in enumerate(places):
                facts.append(
                    _pensioner(
                        HOMES[region],
                        region,
                        SEXES[sex],
                        age,
                        status,
                        nationality,
                        kind,
                        scheme,
                        pensioners // cells + (index < pensioners % cells),
                    )
                )
    people = ("Gehuwd", "BE", "RP", "Werknemer")
    facts += [
        _pensioner("BUI", "BUI", sex, age, *people, 5_000_000)
        for sex in SEXES.values()
        for (age, *_) in AGES.values()
    ]
    facts += [
        _pensioner(HOMES["BE2"], "BE2", sex, "a) <60", *people, 7_000_000)
        for sex in SEXES.values()
    ]
    # The same record set holds each cell's average amount.
    amount = copy.deepcopy(facts[0])
    amount["observed_measure"] |= {
        "source_measure_id": "gemiddeld_bedrag_januari",
        "source_concept": "pensionstat.gepensioneerden.gemiddeld_bedrag_januari",
        "unit": "eur",
    }
    amount["aggregate_fact_key"] = "ledger.aggregate_fact.v2:" + "a" * 24
    amount["semantic_fact_key"] = "ledger.semantic_fact.v2:" + "a" * 24
    amount["value"] = 9_999
    return [*facts, amount]


def resident_facts():
    """Statbel's cells by region, sex and age from 60."""

    spec = "statbel.population_structure.by_nuts1_age_sex_60_plus.v1"
    return [
        _fact(
            (
                "statbel_population_structure",
                "people",
                "statbel.population_structure.population",
            ),
            {"type": "calendar_year", "value": 2025},
            {"level": "nuts1", "id": region, "vintage": "NUTS_2024", "name": region},
            "statbel.population_structure.cy2025.people.by_nuts1_age_sex_60_plus",
            spec,
            {"person.age_band": band, "person.sex": sex},
            residents,
        )
        for (sex, region), bands in CELLS.items()
        for band, (_, _, residents) in zip(BANDS, bands, strict=True)
    ]


def _euros(cents):
    whole, rest = divmod(cents, 100)
    return f"{whole:,}".replace(",", ".") + f",{rest:02}"


def band_facts():
    """SFPD's 26 bands for each sex and career, with totals, and other careers."""

    facts = []
    sexes = {"female": "Vrouwen", "male": "Mannen"}
    others = {"Alle loopbanen": 100, "Gemengde loopbaan werknemer en ambtenaar": 40}
    for group, (sex, (career, percent)) in enumerate(
        itertools.product(sexes, {**CAREERS, **others}.items())
    ):

        def fact(label, value, constraints, group=group, sex=sex, career=career):
            made = _fact(
                (
                    "sfpd_pension_amount_bands",
                    "recipients",
                    "sfpd.pension.recipients",
                ),
                {"type": "month", "value": "2025-01"},
                {
                    "level": "country",
                    "id": "BE",
                    "vintage": "current",
                    "name": "Belgium",
                },
                f"sfpd.amount_bands.jan2025.group{group}.recipients",
                f"sfpd.amount_bands.jan2025.group{group}.v1",
                {
                    "sfpd.career": career,
                    "sfpd.monthly_amount_band": label,
                    "sfpd.pension_category": "Totaal",
                    "sfpd.population": (
                        "Pensioengerechtigden (werknemers en zelfstandigen)"
                    ),
                    "sfpd.sex": sexes[sex],
                },
                value,
            )
            made["universe_constraints"] = {
                "constraints": [
                    {
                        "variable": "sfpd.monthly_amount",
                        "operator": operator,
                        "value": cents / 100,
                        "unit": "eur",
                    }
                    for operator, cents in constraints
                ]
            }
            return made

        total = 0
        for index in range(26):
            value = made_up_band(sex, index) * percent // 100
            total += value
            lower, upper = max(1, 12_500 * index), 12_500 * (index + 1) - 1
            if index == 25:
                facts.append(fact(f"{_euros(lower)} en >", value, [(">=", lower)]))
            else:
                facts.append(
                    fact(
                        f"{_euros(lower)} - {_euros(upper)}",
                        value,
                        [(">=", lower), ("<=", upper)],
                    )
                )
        facts.append(fact("Totaal", total, []))
    return facts


def pension_facts():
    return [*pensioner_facts(), *resident_facts(), *band_facts()]


def activate(rows, note="The pension step reads this row."):
    """Mark generated pension rows active, as the generator would once released."""

    for row in rows:
        row["metadata"]["activation_status"] = "active"
        del row["metadata"]["parking_reason"]
        row["notes"] = note
    return rows


def made_up_declarations():
    """The parked declarations with the constants that are still open made up."""

    parked = json.loads(builder.LEGAL_PENSIONS.read_text())
    constants = parked["constants"]
    constants["removed_share"]["values"] = dict(REMOVED)
    constants["tail_exponent"]["value"] = TAIL
    constants["civil_service_stretch"]["values"] = dict(STRETCH)
    return parked


def pensions_on_documents(amounts=False, unemployment=False):
    """The documents that the switches change, as copies, keyed by stem.

    ``amounts`` switches both on, and False only who receives a pension.
    ``unemployment`` switches the unemployment step on as well.
    """

    documents = unemployment_on_documents() if unemployment else jobs_on_documents()
    inventory = generator.Inventory(pension_facts())
    references, listed = (
        documents["precal_references"],
        documents["reference_inventory"],
    )
    added = activate(generator.pension_rate_references(inventory))
    rows = references["target_references"]
    if amounts:
        # The 98 rows take the place of today's 26, and of their exemptions.
        old = {
            row["name"]
            for row in rows
            if row["metadata"]["contract_target_id"] == generator.PENSION_CONTRACT
        }
        rows = [row for row in rows if row["name"] not in old]
        listed["resolved_reads"] = [
            entry for entry in listed["resolved_reads"] if entry["name"] not in old
        ]
        selection = documents.get("reference_selection") or builder.read(
            "reference_selection"
        )
        exempt = selection["resources"]["precal_references"]
        exempt["exempt"] = [
            entry for entry in exempt["exempt"] if entry["name"] not in old
        ]
        documents["reference_selection"] = selection
        added += activate(
            generator.pension_band_references(inventory, REMOVED, STRETCH, TAIL)
        )
        operations = references["allowed_value_operations"]
        if "linear_combination" not in operations:
            operations.append("linear_combination")
    rows = [*rows, *added]
    labels = {
        **references["hierarchy"]["target_labels"],
        **generator.PENSION_STEP_LABELS,
    }
    references["target_references"] = rows
    references["hierarchy"] = generator._hierarchy(rows, labels)
    listed["resolved_reads"] += [
        generator._resolved_row(inventory, row, "precal") for row in added
    ]
    documents["donor_profile"]["version"] = 5
    return documents


def turn_pensions_on(monkeypatch, tmp_path, amounts=False, unemployment=False):
    """Switch the step on for every document the builder reads, and return them.

    With ``amounts``, the builder also reads made-up constants, and takes the missing
    holiday pay for settled. Nothing else may do that.
    """

    documents = pensions_on_documents(amounts, unemployment)
    if amounts:
        declarations = tmp_path / "be_legal_pensions.json"
        declarations.write_text(json.dumps(made_up_declarations()))
        monkeypatch.setattr(builder, "LEGAL_PENSIONS", declarations)
        monkeypatch.setattr(
            builder,
            "pension_amounts_released",
            functools.partial(
                builder.pension_amounts_released, require_holiday_pay=False
            ),
        )
    return serve(monkeypatch, tmp_path, documents)


def spec_with(changed, made):
    """The real spec with these documents, and rates for the takeup programs."""
    spec = load_transport_spec("be")
    documents = {
        **{name: value for name, value in changed.items() if name != "donor_profile"},
        **{name.removesuffix(".json"): value for name, value in made.items()},
    }
    programs = builder.read("receipt_contract")["receipts"]["programs"]
    documents["receipt_contract"] = {
        "receipts": {
            "seed_column": "take_up_seed",
            "programs": [{**program, "rate": 0.0} for program in programs],
            "exclusion_groups": [],
        }
    }
    for name, document in documents.items():
        spec["resources"][name] = document
        spec["resource_hashes"][name] = sha256(canonical_json(document)).hexdigest()
    return spec


def compose(changed, made):
    """Compose the real spec with these documents, and its shared activation check."""
    spec = spec_with(changed, made)
    nodes = spec["resources"]["transport_graph"]["nodes"]
    written = {
        (item["entity"], item["column"])
        for row in nodes
        for item in row.get("outputs", ())
        if not item.get("rewrite")
    }
    read = {
        (item["entity"], column)
        for row in nodes
        for item in row.get("inputs", ())
        for column in item["columns"]
    }
    dtypes = {
        "age": "int64",
        "sex": "string",
        "education_enrollment": "string",
        "has_disability": "bool",
        "partner_person_id": "Int64",
        "parent_1_person_id": "Int64",
        "parent_2_person_id": "Int64",
        "source_household_id": "string",
        "family_benefit_unit_head_person_id": "int64",
        "labour_force_status": "string",
        "weeks_looking_for_work": "int64",
        "enrolled_full_time": "bool",
        "us_pension_record": "string",
    }
    created = sorted(read - written)
    assert ("person", "us_pension_record") in created
    assert ("person", "us_pension_rank") in created
    bindings = spec["resources"]["axiom_rules_bindings"]["bindings"]
    return compose_transport_graph(
        spec,
        TransportGraphConfig(
            engine_refs={row["id"]: f"test:{row['id']}" for row in bindings},
            create_outputs=tuple(
                Owned(entity, column, dtypes.get(column, "float64"))
                for entity, column in created
            ),
        ),
    )


KERNELS = register_transport_population_kernels(KernelRegistry())
KERNELS.register(CALIBRATION_PREPARE)


def run_node(node, person, weights, surface=None):
    """Run one composed node, and add what it writes. Each person is a household."""
    homes = person["person_household_id"].to_numpy()
    order = np.argsort(homes)
    household = pd.DataFrame(
        {
            "household_id": homes[order],
            "source_household_id": pd.array(homes[order].astype(str), "string"),
        }
    )
    frame = Frame(
        {"person": person, "household": household},
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.asarray(weights, float)[order], WeightKind.DESIGN)},
    )
    result = KERNELS.get(node.kernel).run(
        _project_context(
            node,
            Population.from_frame(frame, node.population),
            key="0" * 64,
            sources={},
            tolerances={},
            numerics={},
            artifacts={"surface": surface} if node.artifact_inputs else {},
        )
    )
    assert set(result.columns) == {(item.entity, item.column) for item in node.outputs}
    written = {
        name: values.reindex(person["person_id"]).to_numpy()
        for (_, name), values in result.columns.items()
    }
    return person.assign(**written), result.receipt
