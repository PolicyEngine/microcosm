"""Belgium's pension step switched on, in memory only and on made-up facts.

The package waits for Statbel's marital breakdown. Here we add both sources,
activate the rate rows in copies and serve them to the builder. With amounts we
also add the 98 band rows. Jobs are on and unemployment can be switched on too.

The counts are PensionStat's (Federal Pensions Service and Sigedis, January 2025,
CC0) and Statbel's (1 January 2025, CC BY 4.0). The distribution across schemes,
nationalities and types is made up, as are the amount bands and constants.
"""

from __future__ import annotations

import copy
import functools
import itertools
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from microcosm.build.transport.cli import prepare_create_outputs
from microcosm.build.transport.compose import (
    TransportGraphConfig,
    compose_transport_graph,
    load_transport_spec,
)
from microcosm.build.transport.registry import register_transport_population_kernels
from microcosm.build.transport.target_kernels import CALIBRATION_PREPARE
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.graph import KernelRegistry, Population
from microcosm.graph.canonical import canonical_json
from microcosm.graph.executor import _project_context
from test_support.microcosm_build.be_jobs_on import _fact, jobs_on_documents
from test_support.microcosm_build.be_pay_off import serve
from test_support.microcosm_build.be_unemployment_on import unemployment_on_documents
from test_support.microcosm_build.transport_create_nz_baseline import (
    add_job_search_columns,
)
from test_support.microcosm_build.transport_population import (
    digest,
    donor_pin,
    write_population_sources,
)
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

BANDS = ("60_64", "65_69", "70_74", "75_79", "80_84", "85_plus")
# Published facts per status in Statbel code order, for each of the six bands.
FACT_COUNTS = {
    ("BE1", "female"): (
        (12, 15, 32, 16),
        (17, 17, 44, 24),
        (16, 16, 43, 23),
        (18, 15, 42, 24),
        (12, 15, 41, 23),
        (25, 25, 86, 41),
    ),
    ("BE1", "male"): (
        (13, 14, 24, 12),
        (18, 19, 26, 20),
        (15, 18, 27, 25),
        (15, 18, 31, 20),
        (15, 16, 33, 17),
        (21, 27, 51, 29),
    ),
    ("BE2", "female"): (
        (15, 19, 35, 26),
        (21, 20, 47, 26),
        (20, 22, 43, 26),
        (19, 22, 42, 26),
        (17, 18, 42, 23),
        (26, 33, 88, 47),
    ),
    ("BE2", "male"): (
        (18, 19, 31, 22),
        (19, 22, 38, 23),
        (18, 20, 37, 22),
        (16, 22, 39, 25),
        (15, 18, 35, 23),
        (25, 32, 68, 35),
    ),
    ("BE3", "female"): (
        (12, 20, 37, 25),
        (19, 20, 46, 27),
        (19, 20, 45, 27),
        (17, 19, 43, 27),
        (13, 21, 41, 23),
        (26, 37, 87, 46),
    ),
    ("BE3", "male"): (
        (14, 20, 33, 22),
        (18, 19, 36, 23),
        (20, 19, 34, 27),
        (17, 18, 36, 26),
        (18, 18, 33, 23),
        (28, 33, 60, 35),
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
STATUSES = ("Ongehuwd", "Gehuwd", "Weduwnaar/Weduwe", "Gescheiden")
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
    for (region, sex), bands in FACT_COUNTS.items():
        for band, sizes in zip(BANDS, bands, strict=True):
            counts = generator.PENSION_COUNTS[region, sex, band]
            for status, size, (pensioners, _) in zip(
                STATUSES, sizes, counts, strict=True
            ):
                places = itertools.product(SCHEMES, NATIONALITIES, TYPES, AGES[band])
                for index, (scheme, nationality, kind, age) in enumerate(
                    itertools.islice(places, size)
                ):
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
                            pensioners // size + (index < pensioners % size),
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
    """The original totals beside the breakdown by legal marital status."""
    facts = []
    for (region, sex, band), counts in generator.PENSION_COUNTS.items():
        total = sum(residents for _, residents in counts)
        for code, value in enumerate([total, *(people for _, people in counts)]):
            suffix = "age_sex_marital_status_60_plus" if code else "age_sex_60_plus"
            dimensions = {"person.age_band": band, "person.sex": sex}
            if code:
                dimensions["statbel.marital_status"] = code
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
                        "id": region,
                        "vintage": "NUTS_2024",
                        "name": region,
                    },
                    f"statbel.population_structure.cy2025.people.by_nuts1_{suffix}",
                    f"statbel.population_structure.by_nuts1_{suffix}.v1",
                    dict(sorted(dimensions.items())),
                    value,
                )
            )
            # JSON object keys are strings even when the dimension value is numeric.
            if code:
                facts[-1]["dimension_value_labels"]["statbel.marital_status"] = {
                    str(code): STATUSES[code - 1]
                }
    return facts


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
        exempt = documents["reference_selection"]["resources"]["precal_references"]
        exempt["exempt"] = [
            entry for entry in exempt["exempt"] if entry["name"] not in old
        ]
        added += activate(
            generator.pension_band_references(inventory, REMOVED, STRETCH, TAIL)
        )
        operations = references["allowed_value_operations"]
        if "linear_combination" not in operations:
            operations.append("linear_combination")
    rows = [*rows, *added]
    if amounts:
        holdouts = documents["holdout_references"] = builder.read("holdout_references")
        generator.compare_pension_tax(rows, holdouts["target_references"])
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
        **changed,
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


def _donor_tables(tables):
    """The six-person donor with a pension and all the inputs Belgium reads."""
    add_job_search_columns(tables)
    person = tables["person"]
    # Belgium refuses the toy donor's blank school answers.
    person["A_ENRLW"] = person["A_ENRLW"].fillna(2)
    person["A_FTPT"] = person["A_FTPT"].fillna(0)
    person["is_disabled"] = False
    person.loc[0, "age"] = 70
    person["SS_VAL"] = [900, 0, 0, 0, 0, 0]
    person["RESNSS1"] = [1, 0, 0, 0, 0, 0]
    person["RESNSS2"] = 0
    for column in (
        "self_employment_income_before_lsr",
        "sstb_self_employment_income_before_lsr",
        "farm_operations_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
        "rental_income",
        "long_term_capital_gains_before_response",
        "short_term_capital_gains",
        "taxable_private_pension_income",
        "tax_exempt_private_pension_income",
        "real_estate_taxes",
    ):
        person[column] = 0.0


def _create_outputs(spec, root):
    """Probe Belgium's CREATE on the synthetic donor and the FPB mass fixture."""
    donor = write_population_sources(
        root, edit_tables=_donor_tables, time_period=2024
    ).donor
    fixtures = paths_for("microcosm-build").tests / "fixtures"
    pin = donor_pin(donor)
    # Only the probe reads these bytes. The composed graph keeps its original pins.
    resources, hashes = dict(spec["resources"]), dict(spec["resource_hashes"])
    del resources["chronicle_feed"], hashes["chronicle_feed"]
    changed = ("donor_profile", "transport_inputs", "source_stages")
    for name in changed:
        resources[name] = copy.deepcopy(resources[name])
    resources["donor_profile"]["donor_sha256"] = pin["sha256"]
    for artifact in (
        resources["transport_inputs"]["donor"],
        resources["source_stages"]["stages"][0]["artifacts"][0],
    ):
        artifact.update(sha256=pin["sha256"], size_bytes=pin["size"])
    for name in changed:
        hashes[name] = digest(resources[name])
    return prepare_create_outputs(
        {**spec, "resources": resources, "resource_hashes": hashes},
        {
            builder.DONOR: donor,
            builder.FACTS: fixtures / "be_fpb_t07_total_population_2025_2026.jsonl",
        },
    )


def compose(changed, made):
    """Compose the real spec with these documents, and its shared activation check."""
    spec = spec_with(changed, made)
    with TemporaryDirectory() as temporary:
        outputs = _create_outputs(spec, Path(temporary))
    bindings = spec["resources"]["axiom_rules_bindings"]["bindings"]
    return compose_transport_graph(
        spec,
        TransportGraphConfig(
            engine_refs={row["id"]: f"test:{row['id']}" for row in bindings},
            create_outputs=outputs,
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


# Hand transcription. Each triple is pensioners, residents and PensionStat
# members, in the order Brussels, Flanders, Wallonia.
REGIONAL = {
    ("female", "60_64", "widowed"): (
        (1248, 2135, 32),
        (11812, 14415, 35),
        (8429, 10534, 37),
    ),
    ("female", "60_64", "all_others"): (
        (2653, 28688, 43),
        (61438, 220062, 60),
        (24547, 113721, 57),
    ),
    ("female", "65_69", "married"): (
        (7189, 10880, 17),
        (111509, 132662, 20),
        (47838, 59633, 20),
    ),
    ("female", "65_69", "never_married"): (
        (3765, 5067, 17),
        (12150, 14698, 21),
        (8493, 10023, 19),
    ),
    ("female", "65_69", "widowed_or_divorced"): (
        (8887, 9540, 68),
        (62623, 63866, 73),
        (44299, 45361, 73),
    ),
    ("female", "70_74", "married"): (
        (5559, 8462, 16),
        (83350, 109087, 22),
        (36948, 49724, 20),
    ),
    ("female", "70_74", "never_married"): (
        (2469, 3437, 16),
        (7491, 9520, 20),
        (5181, 6358, 19),
    ),
    ("female", "70_74", "widowed_or_divorced"): (
        (8957, 9766, 66),
        (60612, 61776, 69),
        (43467, 44492, 72),
    ),
    ("female", "75_79", "married"): (
        (4125, 6392, 15),
        (58297, 86502, 22),
        (26327, 37827, 19),
    ),
    ("female", "75_79", "never_married"): (
        (1762, 2485, 18),
        (4643, 6115, 19),
        (3269, 3985, 17),
    ),
    ("female", "75_79", "widowed_or_divorced"): (
        (8801, 9752, 66),
        (64041, 65274, 68),
        (43941, 44920, 70),
    ),
    ("female", "80_84", "married"): (
        (2109, 3529, 15),
        (27209, 46959, 18),
        (10212, 16481, 21),
    ),
    ("female", "80_84", "never_married"): (
        (1001, 1460, 12),
        (3110, 3894, 17),
        (1611, 2044, 13),
    ),
    ("female", "80_84", "widowed_or_divorced"): (
        (7232, 8106, 64),
        (59192, 60257, 65),
        (32545, 33333, 64),
    ),
    ("female", "85_plus", "married"): (
        (1202, 2228, 25),
        (14645, 29197, 33),
        (5104, 9583, 37),
    ),
    ("female", "85_plus", "never_married"): (
        (1119, 1575, 25),
        (5750, 6652, 26),
        (2157, 2641, 26),
    ),
    ("female", "85_plus", "widowed_or_divorced"): (
        (12429, 13443, 127),
        (110323, 111375, 135),
        (54305, 55356, 133),
    ),
    ("male", "60_64", ""): (
        (2893, 30365, 63),
        (85982, 235754, 90),
        (34505, 119360, 89),
    ),
    ("male", "65_69", ""): (
        (19391, 22253, 83),
        (199543, 205630, 102),
        (100101, 104171, 96),
    ),
    ("male", "70_74", ""): (
        (15299, 17169, 85),
        (164994, 168707, 97),
        (83393, 86211, 100),
    ),
    ("male", "75_79", ""): (
        (11625, 13042, 84),
        (135381, 138628, 102),
        (66459, 68521, 97),
    ),
    ("male", "80_84", ""): ((7515, 8447, 81), (84810, 86796, 91), (34284, 35391, 92)),
    ("male", "85_plus", ""): (
        (7209, 8018, 128),
        (82798, 84056, 160),
        (31764, 32558, 156),
    ),
}
