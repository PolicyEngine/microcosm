"""Belgium's pension step: who receives a state pension, and how much.

The package keeps both switches off: the generator doesn't write their rows yet. These
tests switch them on in memory, on the facts of ``be_pensions_on``. Every person and
weight here is made up. The tax on pensions is in ``test_be_pension_tax``.
"""

from __future__ import annotations

import ast
import inspect
import json
import textwrap
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.ledger_targets import compile_ledger_target_references
from microcosm.build.reference_profiles import reference_document_sha256
from microcosm.build.transport.ordered_take_up import assign_ordered, cell_rate
from microcosm.build.transport.target_kernels import (
    TARGET_SURFACE_TYPE,
    encode_target_surface,
    parse_reference_document,
)
from microcosm.frame.transport import derive_transport_seed
from microcosm.graph import compile_graph
from microcosm.graph.kernel import ArtifactValue, NumericScope
from test_support.microcosm_build import be_pensions_on as on
from test_support.microcosm_build.be_jobs_on import turn_jobs_on
from test_support.microcosm_build.be_pay_off import (
    packaged_without_steps,
    pay_off_documents,
)
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

READ = builder.read
WHO = [
    "be.pensions.pool",
    "be.pensions.choose",
    "be.pensions.draw",
    "be.pensions.order",
    "be.pensions.receipt",
]
AMOUNTS = [
    "be.pensions.map",
    "be.pensions.amount",
    "be.pension_tax.gross",
    "be.pension_tax.legal",
]
TAX = [
    "be.rules.pensioner_tax_before_reductions",
    "be.pension_tax.share",
    "be.rules.pensioner_tax",
    "be.income_tax.total",
]
PENSIONERS = "pensionstat_legal_pensioners"
RESIDENTS = "statbel_residents_by_region_sex_pension_age"
REGIONS = ("BE1", "BE2", "BE3")
#: Each band's first and last age, written by hand.
AGES = {
    "60_64": (60, 64),
    "65_69": (65, 69),
    "70_74": (70, 74),
    "75_79": (75, 79),
    "80_84": (80, 84),
    "85_plus": (85, 95),
}


def _nodes(graph):
    return {row["id"]: row for row in graph["nodes"]}


def _plain(value):
    return json.loads(json.dumps(value))


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def facts():
    return on.pension_facts()


@pytest.fixture(scope="module")
def generated(facts):
    """The 138 rate rows and the 98 band rows, as the generator writes them."""
    inventory = generator.Inventory(facts)
    return (
        generator.pension_rate_references(inventory),
        generator.pension_band_references(inventory, on.REMOVED, on.STRETCH, on.TAIL),
    )


def _compile(rows, facts):
    document = {
        "country": "be",
        "schema_version": 2,
        "target_references": rows,
        "hierarchy": generator._hierarchy(rows, generator.PENSION_STEP_LABELS),
    }
    parsed = parse_reference_document(document, country="be")
    registry = compile_ledger_target_references(facts, parsed, country="be")
    return document, parsed, registry


@pytest.fixture(scope="module")
def compiled(generated, facts):
    rates, bands = generated
    return _compile(on.activate(deepcopy([*rates, *bands])), facts)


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
NATIONAL = {
    "65_69": (24408, 29788),
    "70_74": (15141, 19315),
    "75_79": (9674, 12585),
    "80_84": (5722, 7398),
    "85_plus": (9026, 10868),
}
CODES = {
    "widowed": 3,
    "all_others": [1, 2, 4],
    "married": 2,
    "never_married": 1,
    "widowed_or_divorced": [3, 4],
    "": [1, 2, 3, 4],
}
MARITAL = {
    "widowed": ["widowed"],
    "all_others": ["never_married", "married", "separated", "divorced"],
    "married": ["married", "separated"],
    "never_married": ["never_married"],
    "widowed_or_divorced": ["widowed", "divorced"],
}


def _ending(region, sex, band, group):
    return f"{region.lower()}__{sex}__{band}" + (f"__{group}" if group else "")


def test_each_rate_row_gives_its_published_count(generated, compiled):
    rates, _ = generated
    rows = {row["name"]: row for row in rates}
    assert len(rates) == len(rows) == 138
    assert sum("__female__" in name for name in rows) == 102
    assert sum("__male__" in name for name in rows) == 36
    values = {spec.name: spec.value for spec in compiled[2].specs}
    pensioners = residents = members = 0
    for key, counts in REGIONAL.items():
        codes = CODES[key[-1]]
        for region, (count, people, size) in zip(REGIONS, counts, strict=True):
            ending = _ending(region, *key)
            row = rows[f"{PENSIONERS}__{ending}"]
            assert row["expected_member_count"] == size
            assert row["value_operation"] == "sum"
            assert values[row["name"]] == count
            below = rows[f"{RESIDENTS}__{ending}"]
            assert values[below["name"]] == people
            assert _values(below)["statbel.marital_status"] == codes
            if isinstance(codes, list):
                assert below["expected_member_count"] == len(codes)
                assert below["value_operation"] == "sum"
            else:
                assert "expected_member_count" not in below
                assert "value_operation" not in below
            pensioners += count
            residents += people
            members += size
    assert (pensioners, residents, members) == (2_405_321, 3_180_349, 3_878)
    for row in rates:
        assert row["entity"] == "person" and row["measure"] == "people"
        assert row["period_match_policy"] == "exact"
        assert row["metadata"]["precal_use"] == "pension_receipt_rate"
        assert row["metadata"]["reference_set"] == "precal"


def test_all_59_rates_are_ratios_of_counts(compiled):
    expected = {
        _ending(region, *key): count / residents
        for key, counts in REGIONAL.items()
        if key[-1] != "never_married"
        for region, (count, residents, _) in zip(REGIONS, counts, strict=True)
    }
    expected.update(
        {
            f"belgium__female__{band}__never_married": count / residents
            for band, (count, residents) in NATIONAL.items()
        }
    )
    assert len(expected) == 59
    actual = {
        cell["name"]: cell_rate(cell, compiled[2].specs)
        for cell in builder.pension_cells()
    }
    assert actual == pytest.approx(expected, abs=1e-14)


def test_every_home_fact_from_60_is_in_one_rate_row(facts, rate_documents):
    _, inventory = rate_documents
    keys = [
        item["aggregate_fact_key"]
        for row in inventory["resolved_reads"]
        for item in row["base_facts"]
    ]
    expected = set()
    for fact in facts:
        dims = fact["dimensions"]
        if "statbel.marital_status" in dims or (
            dims.get("pensionstat.woonplaats") in ("BRU", "VLA", "WAL")
            and dims["pensionstat.leeftijdsklasse"] != "a) <60"
            and fact["observed_measure"]["source_measure_id"] == "aantal"
        ):
            expected.add(fact["aggregate_fact_key"])
    assert len(keys) == len(set(keys)) == 3878 + 144
    assert set(keys) == expected


def test_no_breakdown_changes_no_bytes_but_143_cells_refuse(facts):
    old = [fact for fact in facts if "statbel.marital_status" not in fact["dimensions"]]
    new = [fact for fact in facts if "statbel.marital_status" in fact["dimensions"]]
    assert len(new) == 144
    document = packaged_without_steps()["precal_references"]
    before = (
        document["target_references"],
        document["hierarchy"]["target_labels"],
        document["description"],
    )
    original = json.dumps(before)
    after = generator.add_pension_references(*before, generator.Inventory(old))
    assert json.dumps(after) == original
    with pytest.raises(ValueError, match="Expected one source cell"):
        generator.add_pension_references(*before, generator.Inventory(old + new[1:]))
    rows, labels, text = generator.add_pension_references(
        *before, generator.Inventory(facts)
    )
    assert len(rows) == len(before[0]) + 138
    assert set(labels) - before[1].keys() == {PENSIONERS, RESIDENTS}
    assert all(
        "and for women by marital status" in labels[key]
        for key in (PENSIONERS, RESIDENTS)
    )
    assert generator.PENSION_AIMS in text
    assert {row["family"] for row in rows[-138:]} == {"pension_receipt_rates"}


def test_the_documents_are_built_with_the_pension_rows():
    # Nobody can build the documents without the feed, so read how they are built.
    source = textwrap.dedent(inspect.getsource(generator.build_reference_documents))
    steps = ast.parse(source).body[0].body
    (place,) = (
        index
        for index, step in enumerate(steps)
        if "add_pension_references" in ast.unparse(step)
    )
    ((target,), call) = steps[place].targets, steps[place].value
    names = ["precal", "precal_labels", "description['precal']"]
    assert call.func.id == "add_pension_references" and not call.keywords
    assert [ast.unparse(item) for item in target.elts] == names
    assert [ast.unparse(item) for item in call.args] == [*names, "inventory"]
    made = [ast.unparse(step).partition(" = ")[0] for step in steps[:place]]
    assert "description" in made
    loop = next(step for step in steps[place:] if isinstance(step, ast.For))
    assert "documents[REFERENCE_FILES[reference_set]]" in ast.unparse(loop)


def test_the_statement_on_aims_is_the_agreed_one():
    assert generator.PENSION_AIMS == (
        "Women's pension rates follow Belgium's published rates by marital status. So "
        "the shares of widows and of married women with a pension are aims, not tests. "
        "US records only order people inside a cell, and nothing shows that they say "
        "more about marriage than chance does."
    )


def test_the_widows_of_each_band_are_statbels():
    """M1 weighs its five rates by these. The rows alone hold divorced women too."""
    widows = [
        sum(
            generator.PENSION_COUNTS[region, "female", band][2][1]
            for region in generator.REGIONS
        )
        for band in ("65_69", "70_74", "75_79", "80_84", "85_plus")
    ]
    assert widows == [43_456, 60_243, 81_551, 82_499, 165_084]


@pytest.mark.parametrize("fault", ["one more", "not observed"])
def test_the_marital_breakdown_must_be_statbels_144_counts(facts, fault):
    changed = deepcopy(facts)
    fact = next(f for f in changed if "statbel.marital_status" in f["dimensions"])
    if fault == "one more":
        extra = deepcopy(fact)
        extra["dimensions"]["statbel.marital_status"] = 5
        extra["aggregate_fact_key"] += "5"
        changed.append(extra)
    else:
        fact["assertion"] = "projection"
    message = "Unexpected facts" if fault == "one more" else "aren't an observed count"
    with pytest.raises(ValueError, match=message):
        generator.pension_rate_references(generator.Inventory(changed))


def test_four_statuses_must_reproduce_every_old_count(facts):
    totals = [
        fact
        for fact in facts
        if set(fact["dimensions"]) == {"person.age_band", "person.sex"}
    ]
    assert len(totals) == 36
    for total in totals:
        changed = [dict(f, value=f["value"] + 1) if f is total else f for f in facts]
        with pytest.raises(ValueError, match="don't add up"):
            generator.pension_rate_references(generator.Inventory(changed))


def test_statbel_status_must_be_numeric(facts):
    changed = _change_fact(
        {"statbel.marital_status": 3},
        lambda fact: fact["dimensions"].update({"statbel.marital_status": "3"}),
    )(facts)
    with pytest.raises(ValueError, match="Expected one source cell"):
        generator.pension_rate_references(generator.Inventory(changed))


@pytest.mark.parametrize("pensioners", [True, False])
def test_offsetting_changes_inside_one_group_refuse(facts, pensioners):
    changed = deepcopy(facts)
    if pensioners:
        pair = [
            next(
                f
                for f in changed
                if f["dimensions"].get("pensionstat.burgerlijke_staat") == status
            )
            for status in ("Ongehuwd", "Gehuwd")
        ]
    else:
        pair = [f for f in changed if "statbel.marital_status" in f["dimensions"]][:2]
    pair[0]["value"] += 1
    pair[1]["value"] -= 1
    with pytest.raises(ValueError, match="published pension counts changed"):
        generator.pension_rate_references(generator.Inventory(changed))


@pytest.mark.parametrize("abroad", [True, False])
def test_a_missing_fact_refuses(generated, facts, abroad):
    """The number of members is the only trace of a missing combination."""
    rates = on.activate(deepcopy(generated[0]))
    dropped = next(
        fact
        for fact in facts
        if (fact["dimensions"].get("pensionstat.woonplaats") == "BUI") is abroad
    )
    left = [fact for fact in facts if fact is not dropped]
    if abroad:
        _compile(rates, left)
        return
    with pytest.raises(ValueError, match="expected 43 members but resolved 42"):
        _compile(rates, left)


def _change_fact(chosen, change):
    def apply(facts):
        changed = deepcopy(facts)
        for fact in changed:
            if all(fact["dimensions"].get(k) == v for k, v in chosen.items()):
                change(fact)
        return changed

    return apply


def _drop(**chosen):
    def apply(facts):
        names = {name.replace("_dot_", "."): value for name, value in chosen.items()}
        return [
            fact
            for fact in facts
            if any(fact["dimensions"].get(k) != v for k, v in names.items())
        ]

    return apply


BRUSSELS = {"pensionstat.woonplaats": "BRU", "pensionstat.leeftijdsklasse": "b) 60-64"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            _drop(pensionstat_dot_woonplaats="WAL", pensionstat_dot_geslacht="V"),
            "No fact in pensionstat.2025.gepensioneerden matches 24 of the 144",
        ),
        (
            _drop(pensionstat_dot_leeftijdsklasse="e) 75-79"),
            "matches 24 of the 144 pension cells",
        ),
        (
            _change_fact(
                BRUSSELS,
                lambda fact: fact["dimensions"].update(
                    {"pensionstat.stelsel": "Ambt."}
                ),
            ),
            "a label that the pension step doesn't know: .*Ambt",
        ),
        (
            _change_fact(
                BRUSSELS, lambda fact: fact["entity"].update(name="household")
            ),
            "isn't an observed count of persons in BE1",
        ),
        (
            _change_fact(BRUSSELS, lambda fact: fact["geography"].update(id="BE2")),
            "isn't an observed count of persons in BE1",
        ),
        (
            _change_fact(BRUSSELS, lambda fact: fact["period"].update(value="2025-02")),
            "isn't an observed count of persons in BE1 in January 2025",
        ),
        (
            lambda facts: [*facts, deepcopy(facts[0])],
            "publishes .* twice",
        ),
        (
            _drop(**{"person_dot_age_band": "85_plus", "person_dot_sex": "male"}),
            "Expected one source cell",
        ),
    ],
)
def test_a_feed_that_moved_is_refused(facts, change, message):
    with pytest.raises(ValueError, match=message):
        generator.pension_rate_references(generator.Inventory(change(facts)))


#: The brief's made-up case: removed share, stretch, tail, people without and with a
#: civil-service pension, and what the bands must then hold.
MADE_UP = {
    "female": (0.25, 1.5, 300_000, 100_000, 6_067.25, 8_771.93, 677.44, 2_483.13),
    "male": (0.5, 1.25, 200_000, 50_000, 8_850.57, 15_306.51, 3.75, 1_389.98),
}


@pytest.mark.parametrize("sex", list(MADE_UP))
def test_the_bands_follow_the_rule(sex):
    removed, stretch, without, with_civil, seventh, eighth, last, mean = MADE_UP[sex]
    counts = [on.made_up_band(sex, index) for index in range(26)]
    kept = sum(
        count * (1 - removed if index < 8 else 1) for index, count in enumerate(counts)
    )
    assert kept == {"female": 342_000, "male": 261_000}[sex]
    weights = generator.pension_band_weights(
        counts, without, with_civil, removed, stretch, 10
    )
    values = [np.dot(row, counts) for row in weights]
    assert len(values) == 49
    assert sum(values) == pytest.approx(without + with_civil, abs=1e-6)
    assert values[7] == pytest.approx(seventh, abs=0.005)
    assert values[8] == pytest.approx(eighth, abs=0.005)
    assert values[48] == pytest.approx(last, abs=0.005)
    middles = [125 * index + 62.5 for index in range(48)] + [6_000 * 10 / 9]
    assert np.dot(values, middles) / sum(values) == pytest.approx(mean, abs=0.005)


def test_each_band_row_adds_source_bands_of_its_own_sex(generated, compiled, facts):
    _, bands = generated
    assert len(bands) == 98
    by_key = {fact["aggregate_fact_key"]: fact["dimensions"] for fact in facts}
    values = {spec.name: spec for spec in compiled[2].specs}
    civil = {"female": [0, 0], "male": [0, 0]}
    for fact in facts:
        read = fact["dimensions"]
        if (
            read.get("pensionstat.woonplaats") in ("BRU", "VLA", "WAL")
            and read["pensionstat.leeftijdsklasse"] != "a) <60"
            and fact["observed_measure"]["unit"] == "count"
        ):
            sex = {"V": "female", "M": "male"}[read["pensionstat.geslacht"]]
            civil[sex]["Ambtenaar" in read["pensionstat.stelsel"]] += fact["value"]
    for sex, label in (("female", "Vrouwen"), ("male", "Mannen")):
        rows = [row for row in bands if f"__{sex}_" in row["name"]]
        names = [
            f"sfpd_legal_pension_band__{sex}_{125 * index}_"
            + ("plus" if index == 48 else str(125 * index + 125))
            for index in range(49)
        ]
        assert [row["name"] for row in rows] == names
        counts = [on.made_up_band(sex, index) for index in range(26)]
        weights = generator.pension_band_weights(
            counts, *civil[sex], on.REMOVED[sex], on.STRETCH[sex], on.TAIL
        )
        for row, shares in zip(rows, weights, strict=True):
            assert row["value_operation"] == "linear_combination"
            operands = row["value_operands"]
            assert 3 <= len(operands) <= 9
            keys = [operand["aggregate_fact_key"] for operand in operands]
            assert len(set(keys)) == len(keys)
            assert {by_key[key]["sfpd.sex"] for key in keys} == {label}
            assert {by_key[key]["sfpd.career"] for key in keys} == set(on.CAREERS)
            for operand in operands:
                weight = operand["weight"]
                assert weight == round(weight, 8) != 0
            target = values[row["name"]]
            assert target.value == pytest.approx(np.dot(shares, counts), abs=0.01)
            assert target.metadata["ledger_measure_unit"] == "count"
            assert generator._partition_total(generator.Inventory(facts), row) is None


def test_a_band_that_moved_is_refused(facts):
    def refuse(change, message):
        changed = change(facts)
        with pytest.raises(ValueError, match=message):
            generator.pension_band_references(
                generator.Inventory(changed), on.REMOVED, on.STRETCH, on.TAIL
            )

    worker = {
        "sfpd.career": "Zuivere loopbaan werknemer",
        "sfpd.sex": "Vrouwen",
    }
    total = {**worker, "sfpd.monthly_amount_band": "Totaal"}
    refuse(
        lambda found: [
            fact
            for fact in found
            if any(fact["dimensions"].get(k) != v for k, v in worker.items())
        ],
        "No SFPD amount band matches",
    )
    refuse(
        _change_fact(total, lambda fact: fact.update(value=fact["value"] + 1)),
        "add up to their published total",
    )
    top = {**worker, "sfpd.monthly_amount_band": "3.125,00 en >"}
    refuse(
        lambda found: [
            fact
            for fact in found
            if any(fact["dimensions"].get(k) != v for k, v in top.items())
        ],
        "leaves a gap",
    )


def test_the_package_holds_the_rate_rows_parked_and_no_band_by_sex():
    rows = READ("precal_references")["target_references"]
    contracts = Counter(row["metadata"]["contract_target_id"] for row in rows)
    assert contracts[PENSIONERS] == contracts[RESIDENTS] == 69
    assert generator.PENSION_BAND_CONTRACT not in contracts
    assert contracts[generator.PENSION_CONTRACT] == 26
    assert {
        row["metadata"]["activation_status"]
        for row in rows
        if row["metadata"]["contract_target_id"] in (PENSIONERS, RESIDENTS)
    } == {generator.PENSION_STEP_STATUS}


# ---------------------------------------------------------------------------
# The switches
# ---------------------------------------------------------------------------


def test_the_packaged_step_is_off():
    references, selection = READ("precal_references"), READ("reference_selection")
    parked = builder.legal_pensions()
    assert builder.pension_receipt_released(references, selection) is False
    assert not builder.pension_amounts_released(references, selection, False, parked)
    assert builder.pension_nodes(False, False) == []
    # The switched self-employment step adds the closure.
    documents = builder.documents()
    assert set(documents) == {
        "transport_graph.json",
        "concept_mapping.json",
        "axiom_input_closure.json",
    }
    for name, value in documents.items():
        rendered = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        assert rendered.encode() == (builder.BE / name).read_bytes()
    ids = {row["id"] for row in READ("transport_graph")["nodes"]}
    assert ids.isdisjoint([*WHO, *AMOUNTS, *TAX])


def _park(rows, exempt, status=None, held=True):
    for row in rows:
        meta = row["metadata"]
        meta["activation_status"] = status or "requires_pension_step_release"
        if held:
            exempt.append(
                {
                    "name": row["name"],
                    "activation_status": meta["activation_status"],
                    "reason": meta.get("parking_reason", "test"),
                }
            )


def _released(kind, rows, exempt, receipt=True, parked=None, **options):
    references = {"target_references": rows}
    selection = {
        "schema_version": 1,
        "resources": {"precal_references": {"exempt": exempt}},
    }
    if kind == "rate":
        return builder.pension_receipt_released(references, selection)
    return builder.pension_amounts_released(
        references,
        selection,
        receipt,
        on.made_up_declarations() if parked is None else parked,
        **{"require_holiday_pay": False, **options},
    )


@pytest.mark.parametrize("kind", ["rate", "band"])
@pytest.mark.parametrize(
    "change",
    [
        lambda rows, exempt: rows.pop(),
        lambda rows, exempt: rows.append(deepcopy(rows[0])),
        lambda rows, exempt: _park(rows[-1:], exempt),
        lambda rows, exempt: _park(rows[1:], exempt),
        lambda rows, exempt: _park(rows[:1], exempt, "active"),
        lambda rows, exempt: _park(rows, exempt, "active"),
        lambda rows, exempt: _park(rows, exempt, held=False),
        lambda rows, exempt: rows[5].update(name="another"),
    ],
    ids=[
        "one short",
        "one twice",
        "one parked",
        "one active",
        "one active and exempt",
        "all active and exempt",
        "parked, not exempt",
        "one renamed",
    ],
)
def test_the_rows_switch_together(generated, kind, change):
    rows = on.activate(deepcopy(generated[kind == "band"]))
    exempt = []
    assert _released(kind, rows, exempt) is True
    change(rows, exempt)
    with pytest.raises(ValueError, match=f"pension {kind} rows switch together"):
        _released(kind, rows, exempt)


@pytest.mark.parametrize("kind", ["rate", "band"])
def test_parked_and_exempt_rows_keep_a_switch_off(generated, kind):
    rows, exempt = deepcopy(generated[kind == "band"]), []
    _park(rows, exempt)
    assert _released(kind, rows, exempt) is False
    assert _released(kind, [], []) is False


@pytest.mark.parametrize("kind", ["rate", "band"])
@pytest.mark.parametrize("status", [None, ""])
def test_a_row_without_a_status_is_named(generated, kind, status):
    rows = on.activate(deepcopy(generated[kind == "band"]))
    rows[3]["metadata"]["activation_status"] = status
    with pytest.raises(ValueError, match="must state activation_status: .*__"):
        _released(kind, rows, [])


@pytest.mark.parametrize("beside", [True, False])
def test_the_old_72_names_are_refused(generated, beside):
    rows = on.activate(deepcopy(generated[0]))
    old = {}
    for row in rows:
        name = "__".join(row["name"].split("__")[:4])
        old[name] = {**row, "name": name}
    assert len(old) == 72
    given = {row["name"]: row for row in rows} if beside else {}
    with pytest.raises(ValueError, match="138 pension rate rows switch together"):
        _released("rate", list((given | old).values()), [])
    # A row known by its name only counts too.
    (stray, *_) = deepcopy(list(old.values()))
    stray["metadata"] |= {"precal_use": "another", "contract_target_id": "another"}
    with pytest.raises(ValueError, match="138 pension rate rows switch together"):
        _released("rate", [stray], [])


@pytest.mark.parametrize("fault", ["reason", "status", "decision", "exemption"])
def test_the_parked_rows_need_their_own_exemptions(generated, fault):
    rows, exempt = deepcopy(generated[0]), []
    _park(rows, exempt)
    if fault == "reason":
        exempt[0]["reason"] = "another"
    elif fault == "status":
        rows[0]["metadata"]["activation_status"] = "another"
    elif fault == "decision":
        rows[0]["metadata"]["method_card_status"] = "another"
    else:
        exempt[0]["activation_status"] = "another"
    with pytest.raises(ValueError, match="parked with its own reason"):
        _released("rate", rows, exempt)


def test_todays_26_rows_never_switch_amounts_on():
    rows = [
        row
        for row in READ("precal_references")["target_references"]
        if row["metadata"]["contract_target_id"] == generator.PENSION_CONTRACT
    ]
    exempt = []
    _park(rows, exempt)
    assert _released("band", rows, exempt) is False
    for row in rows:
        row["metadata"]["activation_status"] = "active"
    with pytest.raises(ValueError, match="98 pension band rows switch together"):
        _released("band", rows, [])


def test_amounts_wait_for_everything_they_need(generated):
    rows = on.activate(deepcopy(generated[1]))
    with pytest.raises(ValueError, match="its rate rows must be active too"):
        _released("band", rows, [], receipt=False)
    for name, path in (
        ("removed_share", ("values", "male")),
        ("tail_exponent", ("value",)),
        ("civil_service_stretch", ("values", "female")),
        ("january_to_year", ("value",)),
        ("groups", ("amount",)),
        ("groups", ("receipt",)),
    ):
        parked = on.made_up_declarations()
        holder = parked["constants"][name]
        for key in path[:-1]:
            holder = holder[key]
        holder[path[-1]] = None
        with pytest.raises(ValueError, match=rf"wait for .*json: \['{name}'\]"):
            _released("band", rows, [], parked=parked)
    # The packaged file still has two that are open.
    with pytest.raises(ValueError, match=r"\['removed_share', 'tail_exponent'\]"):
        _released("band", rows, [], parked=builder.legal_pensions())


@pytest.mark.parametrize(
    ("name", "holder"),
    [
        ("removed_share", {"values": {}}),
        ("removed_share", {"values": {"female": 0.25}}),
        ("removed_share", {"values": {"female": 0.25, "male": "0.5"}}),
        ("removed_share", {"values": {"all": 0.25}}),
        ("civil_service_stretch", {"values": {"female": 1.5, "male": True}}),
        ("tail_exponent", {"value": ""}),
        ("tail_exponent", {"value": "10"}),
        ("january_to_year", {"value": ""}),
        ("january_to_year", {"value": 12.2198}),
        ("january_to_year", {"value": "1/3"}),
        ("january_to_year", {"value": "0"}),
        ("january_to_year", {"value": "0.0"}),
    ],
)
def test_an_empty_or_misspelled_constant_counts_as_missing(
    monkeypatch, tmp_path, generated, name, holder
):
    rows = on.activate(deepcopy(generated[1]))
    parked = on.made_up_declarations()
    parked["constants"][name].update(holder)
    message = rf"wait for .*json: \['{name}'\]"
    with pytest.raises(ValueError, match=message):
        _released("band", rows, [], parked=parked)
    on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    builder.LEGAL_PENSIONS.write_text(json.dumps(parked))
    with pytest.raises(ValueError, match=message):
        builder.documents()


@pytest.mark.parametrize("name", ["removed_share", "civil_service_stretch", "tail"])
def test_the_rows_were_made_with_the_files_constants(
    monkeypatch, tmp_path, generated, name
):
    rows = on.activate(deepcopy(generated[1]))
    parked = on.made_up_declarations()
    assert _released("band", rows, [], parked=parked) is True
    if name == "tail":
        parked["constants"]["tail_exponent"]["value"] = 9
    else:
        parked["constants"][name]["values"]["male"] += 0.01
    message = "was made with other constants than those in"
    with pytest.raises(ValueError, match=message):
        _released("band", rows, [], parked=parked)
    on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    builder.LEGAL_PENSIONS.write_text(json.dumps(parked))
    with pytest.raises(ValueError, match=message):
        builder.documents()


def test_holiday_pay_keeps_amounts_off(generated):
    """A number is refused too: no node takes it apart from the yearly pension."""
    rows = on.activate(deepcopy(generated[1]))
    parked = on.made_up_declarations()
    for options in ({"require_holiday_pay": True}, {}):
        released = {"require_holiday_pay": True, **options}
        with pytest.raises(ValueError, match="holiday pay has no sourced figure yet"):
            _released("band", rows, [], parked=parked, **released)
    parked["constants"]["holiday_pay_2025"]["value"] = 1_000
    with pytest.raises(ValueError, match="No node adds holiday pay to the taxed"):
        _released("band", rows, [], parked=parked, require_holiday_pay=True)


def test_the_builder_never_waives_holiday_pay(monkeypatch, tmp_path):
    """Everything else is on and made up, and the builder still refuses."""
    genuine, seen = builder.pension_amounts_released, []
    on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)

    def watched(*args, **kwargs):
        seen.append(kwargs)
        return genuine(*args, **kwargs)

    monkeypatch.setattr(builder, "pension_amounts_released", watched)
    with pytest.raises(ValueError, match="holiday pay has no sourced figure yet"):
        builder.documents()
    assert seen == [{}]
    declared = json.loads(builder.LEGAL_PENSIONS.read_text())
    declared["constants"]["holiday_pay_2025"]["value"] = 1_000
    builder.LEGAL_PENSIONS.write_text(json.dumps(declared))
    with pytest.raises(ValueError, match="No node adds holiday pay"):
        builder.documents()


def _all_but_one_active(documents):
    rows = documents["precal_references"]["target_references"]
    row = next(row for row in rows if row["name"].startswith(RESIDENTS))
    row["metadata"]["activation_status"] = "parked"


def _one_active_and_exempt(documents):
    rows = documents["precal_references"]["target_references"]
    row = next(row for row in rows if row["name"].startswith(RESIDENTS))
    selection = documents["reference_selection"]["resources"]["precal_references"]
    selection["exempt"].append(
        {"name": row["name"], "activation_status": "active", "reason": "test"}
    )


def _one_without_a_status(documents):
    rows = documents["precal_references"]["target_references"]
    row = next(row for row in rows if row["name"].startswith(PENSIONERS))
    del row["metadata"]["activation_status"]


def _an_empty_constant(documents):
    parked = json.loads(builder.LEGAL_PENSIONS.read_text())
    parked["constants"]["tail_exponent"]["value"] = None
    builder.LEGAL_PENSIONS.write_text(json.dumps(parked))


def _version(number):
    def change(documents):
        documents["donor_profile"]["version"] = number

    return change


def _jobs_off(documents):
    references = documents["precal_references"]
    references["target_references"] = [
        row
        for row in references["target_references"]
        if not str(row["metadata"].get("precal_use")).startswith("job_rate:")
    ]


def _receipt_off(documents):
    references = documents["precal_references"]
    references["target_references"] = [
        row
        for row in references["target_references"]
        if row["metadata"].get("precal_use") != "pension_receipt_rate"
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_all_but_one_active, "138 pension rate rows switch together"),
        (_one_active_and_exempt, "138 pension rate rows switch together"),
        (_one_without_a_status, "must state activation_status"),
        (_an_empty_constant, r"wait for .*json: \['tail_exponent'\]"),
        (_version(4), "only donor profile version 5 writes.*is version 4"),
        (_version(6), "only donor profile version 5 writes.*is version 6"),
        (_version(5.0), r"only donor profile version 5 writes.*is version 5\.0"),
        (_version(True), "only donor profile version 5 writes.*is version True"),
        (
            lambda docs: docs["donor_profile"].update(profile="another"),
            "needs donor profile 'populace-us-cps-asec', got 'another'",
        ),
        (_jobs_off, "needs the pay step and the job step"),
        (_receipt_off, "rate rows must be active too"),
    ],
)
def test_the_builder_checks_the_switches(monkeypatch, tmp_path, change, message):
    documents = on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    change(documents)
    with pytest.raises(ValueError, match=message):
        builder.documents()


def test_the_step_needs_pay(monkeypatch, tmp_path):
    documents = on.turn_pensions_on(monkeypatch, tmp_path)
    off = pay_off_documents()
    statuses = {
        row["name"]: row["metadata"]["activation_status"]
        for row in off["precal_references"]["target_references"]
    }
    documents["precal_references"]["target_references"] = [
        row
        for row in documents["precal_references"]["target_references"]
        if not str(row["metadata"].get("precal_use")).startswith("job_rate:")
    ]
    for row in documents["precal_references"]["target_references"]:
        if row["name"] in statuses:
            row["metadata"]["activation_status"] = statuses[row["name"]]
    documents["reference_selection"] = off["reference_selection"]
    with pytest.raises(ValueError, match="needs the pay step and the job step"):
        builder.documents()


# ---------------------------------------------------------------------------
# What each rate row reads
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rate_documents(facts, generated):
    rows = on.activate(deepcopy(generated[0]))
    inventory = generator.Inventory(facts)
    return (
        {"reference_set": "precal", "target_references": rows},
        {
            "resolved_reads": [
                generator._resolved_row(inventory, row, "precal") for row in rows
            ]
        },
    )


def _values(row):
    return row["ledger_selector"]["dimension_values"]


def _swap(rows, first, second):
    rows[first]["name"], rows[second]["name"] = (
        rows[second]["name"],
        rows[first]["name"],
    )


_WOMEN_BE1 = f"{PENSIONERS}__be1__female__60_64__widowed"
_MEN_BE1 = f"{PENSIONERS}__be1__male__60_64"
_OLD = f"{PENSIONERS}__be2__male__85_plus"
_PEOPLE = f"{RESIDENTS}__be3__female__70_74__widowed_or_divorced"
_FAULTS = {
    "another fact key": (
        f"{RESIDENTS}__be1__female__60_64__widowed",
        lambda row: row["ledger_selector"].update(aggregate_fact_key="another"),
    ),
    "another status": (
        _WOMEN_BE1,
        lambda row: _values(row).update({"pensionstat.burgerlijke_staat": "Gehuwd"}),
    ),
    "a status short": (
        _PEOPLE,
        lambda row: _values(row).update({"statbel.marital_status": 3}),
    ),
    "another resident count": (
        _PEOPLE,
        lambda row: row.update(expected_member_count=1),
    ),
    "another resident record set": (
        _PEOPLE,
        lambda row: row["ledger_selector"].update(record_set_id="another"),
    ),
    "another resident sex": (
        _PEOPLE,
        lambda row: _values(row).update({"person.sex": "male"}),
    ),
    "another use": (
        _PEOPLE,
        lambda row: row["metadata"].update(contract_target_id="another"),
    ),
    "a fact key on a sum": (
        _PEOPLE,
        lambda row: row["ledger_selector"].update(aggregate_fact_key="another"),
    ),
    "text code": (
        _PEOPLE,
        lambda row: _values(row).update({"statbel.marital_status": ["3", "4"]}),
    ),
    "another region": (
        _WOMEN_BE1,
        lambda row: _values(row).update({"pensionstat.woonplaats": "VLA"}),
    ),
    "abroad": (
        _WOMEN_BE1,
        lambda row: _values(row).update({"pensionstat.woonplaats": ["BRU", "BUI"]}),
    ),
    "another sex": (
        _WOMEN_BE1,
        lambda row: _values(row).update({"pensionstat.geslacht": "M"}),
    ),
    "another band": (
        _WOMEN_BE1,
        lambda row: _values(row).update({"pensionstat.leeftijdsklasse": "c) 65-69"}),
    ),
    "half a band": (
        _OLD,
        lambda row: _values(row).update({"pensionstat.leeftijdsklasse": "g) 85-89"}),
    ),
    "a type short": (
        _OLD,
        lambda row: _values(row).update({"pensionstat.pensioentype": ["OP", "RP"]}),
    ),
    "a member short": (
        _OLD,
        lambda row: row.update(expected_member_count=row["expected_member_count"] - 1),
    ),
    "an average amount": (
        _OLD,
        lambda row: row["ledger_selector"].update(
            source_measure_id="gemiddeld_bedrag_januari"
        ),
    ),
    "another record set": (
        _OLD,
        lambda row: row["ledger_selector"].update(record_set_id="pensionstat.2025.igo"),
    ),
    "residents of another region": (
        _PEOPLE,
        lambda row: row["ledger_selector"].update(geography_id="BE2"),
    ),
    "residents of another band": (
        _PEOPLE,
        lambda row: _values(row).update({"person.age_band": "75_79"}),
    ),
    "residents of another year": (
        _PEOPLE,
        lambda row: row["ledger_selector"].update(period_value=2024),
    ),
}


@pytest.mark.parametrize("fault", list(_FAULTS))
def test_each_rate_row_reads_its_own_cell(rate_documents, fault):
    references, inventory = deepcopy(rate_documents)
    builder.check_pension_rows(references, inventory)
    name, change = _FAULTS[fault]
    row = next(r for r in references["target_references"] if r["name"] == name)
    change(row)
    # A newly generated inventory would also have the changed selector's digest.
    entry = next(e for e in inventory["resolved_reads"] if e["name"] == name)
    entry["selector_sha256"] = generator.selector_digest(row)
    with pytest.raises(ValueError, match=f"{name} doesn't read its own cell"):
        builder.check_pension_rows(references, inventory)


def test_men_and_women_cannot_trade_rows(rate_documents):
    references, inventory = deepcopy(rate_documents)
    rows = references["target_references"]
    names = [row["name"] for row in rows]
    _swap(rows, names.index(_WOMEN_BE1), names.index(_MEN_BE1))
    with pytest.raises(ValueError, match="doesn't read its own cell"):
        builder.check_pension_rows(references, inventory)


def _listed(documents, name):
    """The row's entry in the inventory. A new one would have the new digest."""
    entries = documents["reference_inventory"]["resolved_reads"]
    return next(entry for entry in entries if entry["name"] == name)


@pytest.mark.parametrize("fault", list(_FAULTS))
def test_the_builder_checks_what_each_rate_row_reads(monkeypatch, tmp_path, fault):
    documents = on.turn_pensions_on(monkeypatch, tmp_path)
    name, change = _FAULTS[fault]
    rows = documents["precal_references"]["target_references"]
    row = next(row for row in rows if row["name"] == name)
    change(row)
    _listed(documents, name)["selector_sha256"] = generator.selector_digest(row)
    with pytest.raises(ValueError, match=f"{name} doesn't read its own cell"):
        builder.documents()


def test_a_row_must_match_the_reviewed_inventory(monkeypatch, tmp_path):
    documents = on.turn_pensions_on(monkeypatch, tmp_path)
    _listed(documents, _PEOPLE)["selector_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=f"{_PEOPLE} doesn't read .*inventory"):
        builder.documents()


def test_parked_rows_are_checked_and_leave_the_graph_alone(
    monkeypatch, tmp_path, generated
):
    documents = on.turn_pensions_on(monkeypatch, tmp_path)
    refs = documents["precal_references"]
    _receipt_off(documents)
    before = builder.documents()
    rows = deepcopy(generated[0])
    refs["target_references"].extend(rows)
    selection = documents["reference_selection"]["resources"]["precal_references"]
    _park(rows, selection["exempt"])
    assert json.dumps(builder.documents()) == json.dumps(before)
    for name, change in _FAULTS.values():
        row = next(row for row in rows if row["name"] == name)
        original = deepcopy(row)
        change(row)
        _listed(documents, name)["selector_sha256"] = generator.selector_digest(row)
        with pytest.raises(ValueError, match=f"{name} doesn't read its own cell"):
            builder.documents()
        row.clear()
        row.update(original)
        _listed(documents, name)["selector_sha256"] = generator.selector_digest(row)


def test_the_builder_refuses_men_and_women_who_trade_rows(monkeypatch, tmp_path):
    documents = on.turn_pensions_on(monkeypatch, tmp_path)
    rows = documents["precal_references"]["target_references"]
    names = [row["name"] for row in rows]
    _swap(rows, names.index(_WOMEN_BE1), names.index(_MEN_BE1))
    with pytest.raises(ValueError, match="doesn't read its own cell"):
        builder.documents()


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """For who alone and for both switches: the documents read, and those made."""
    result = {}
    for amounts in (False, True):
        with pytest.MonkeyPatch.context() as patch:
            changed = on.turn_pensions_on(patch, tmp_path_factory.mktemp("on"), amounts)
            result[amounts] = deepcopy(changed), builder.documents()
    return result


@pytest.fixture(scope="module")
def jobs_only(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        changed = turn_jobs_on(patch, tmp_path_factory.mktemp("jobs"))
        return deepcopy(changed), builder.documents()


def test_the_graph_holds_the_steps_nodes_or_none(made, jobs_only):
    before = _nodes(_plain(jobs_only[1]["transport_graph.json"]))
    for amounts in (False, True):
        graph = _plain(made[amounts][1]["transport_graph.json"])
        nodes = _nodes(graph)
        ids = list(nodes)
        added = [name for name in ids if name not in before]
        assert added == [*WHO, *AMOUNTS, *TAX] if amounts else added == WHO
        assert [name for name in ids if name in before] == list(before)
        start = ids.index("be.jobs.choose") + 1
        assert ids[start : start + 5] == WHO
        changed = {name for name in before if before[name] != nodes[name]}
        # Who alone changes one flag and nothing else.
        assert changed == {"be.work.flags"} | (
            {
                "be.work.rate_bands",
                "be.work.rates",
                "be.encode.work",
                "be.evidence.input_closure",
                "be.evidence.work_income_holdouts",
            }
            if amounts
            else set()
        )
        last = graph["pending_outputs"][-1]
        assert last == (
            "Legal pensions are a stand-in ordered by US records, for test builds. "
            f"{generator.PENSION_AIMS} {generator.PENSION_LIMITS}"
            + ("" if amounts else " Their amounts and tax are off.")
        )
    start = ids.index("be.earnings.cents") + 1
    # The tax on work stays last of the rules, because it takes the credit.
    assert ids[start : start + 20] == [
        *AMOUNTS,
        "be.work.flags",
        "be.work.rate_bands",
        "be.work.rates",
        "be.encode.work",
        "be.work.contribution_costs",
        "be.rules.worker_contributions",
        "be.rules.self_employed_contributions",
        "be.work.credit_income",
        "be.rules.low_income_credit",
        *TAX[:3],
        "be.work.credit_input",
        "be.rules.individual_income_tax",
        "be.work.before_corrections",
        TAX[3],
    ]
    exported = nodes["be.export.prepare"]
    assert before["be.export.prepare"] == exported


def test_no_two_nodes_share_a_stream(made):
    nodes = _nodes(made[True][1]["transport_graph.json"])
    assignment = json.loads(nodes["be.pensions.choose"]["params"]["assignment"])
    assert assignment["stream"] == "be:legal_pensions:v1"
    assert assignment["classes"] == [1, 2, 3, 11, 12, 13, 14, 15, 16]
    assert assignment["barred_class"] == 99
    assert assignment["seed_column"] == "take_up_seed" and assignment["seed"] == 0
    for cell in assignment["cells"]:
        rows = 3 if cell["name"].startswith("belgium__") else 1
        assert len(cell["numerator"]) == len(cell["denominator"]) == rows
    assert nodes["be.pensions.draw"]["params"]["stream"] == "be:legal_pension_order:v1"


def _one_stream(graph):
    _nodes(graph)["be.pensions.draw"]["params"]["stream"] = "be:jobs:v0"


def _map_version_three(graph):
    _nodes(graph)["be.pensions.map"]["kernel"] = "transport.quantile_map@3"


def _second_map(graph):
    graph["nodes"].append(
        {**_nodes(graph)["be.pensions.map"], "id": "be.toy.map", "outputs": []}
    )


def _check(graph):
    receipts = READ("receipt_contract")["receipts"]
    builder.check_jobs_nodes(graph, True, receipts)
    builder.check_pension_nodes(graph, True, True, on.made_up_declarations())
    builder.check_pension_reads(graph)


def _drop_a_node(graph):
    graph["nodes"].remove(_nodes(graph)["be.pensions.draw"])


def _add_a_node(graph):
    graph["nodes"].append({**_toy("be.central"), "id": "be.pensions.extra"})


def _another_order_of_classes(graph):
    params = _nodes(graph)["be.pensions.choose"]["params"]
    params["assignment"] = params["assignment"].replace("[1,2,3,", "[1,3,2,")


def _a_second_writer(graph):
    row = _toy("be.central")
    row["outputs"] = [builder.owned("person", "receives_legal_pension", "bool")]
    graph["nodes"].append(row)


def _a_second_total(graph):
    row = _toy("be.family_benefits")
    row["outputs"] = [builder.owned("person", "individual_income_tax_total", "float64")]
    graph["nodes"].append(row)


def _another_age_flag(graph):
    row = _toy("be.family_benefits")
    row["outputs"] = [builder.owned("person", builder.PENSIONER_AGE, "bool")]
    graph["nodes"].append(row)


def _toy(population, *columns, rewrite=False):
    cells = [builder.owned("person", name, "float64") for name in columns]
    return builder.node(
        "toy.reader",
        "transport.group_columns@1",
        population=population,
        inputs=[builder.slice_("person", ("age",) if rewrite else ("age", *columns))],
        outputs=[{**cell, "rewrite": True} for cell in cells] if rewrite else [],
    )


GRAPH_FAULTS = {
    "one stream for two draws": (_one_stream, "stream of its own.*'be:jobs:v0'"),
    "the pension map on version 3": (_map_version_three, "exactly the step's own"),
    "another map on version 1": (_second_map, "be.toy.map runs .*@1"),
    "a node short": (_drop_a_node, "exactly the step's own"),
    "a node too many": (_add_a_node, "be.pensions.extra.*exactly the step's own"),
    "another order of classes": (_another_order_of_classes, "exactly the step's own"),
    "a second writer of the flag": (_a_second_writer, "exactly the step's own"),
    "a second writer of the total": (_a_second_total, "exactly the step's own"),
    "a second age flag": (_another_age_flag, "must come from be.work.flags"),
}


@pytest.mark.parametrize("fault", list(GRAPH_FAULTS))
def test_the_checks_hold_the_step_to_its_own_nodes(made, fault):
    graph = _plain(made[True][1]["transport_graph.json"])
    _check(graph)
    change, message = GRAPH_FAULTS[fault]
    change(graph)
    with pytest.raises(ValueError, match=message):
        _check(graph)


def _inject(monkeypatch, change):
    """Put a fault in the graph that the builder checks, through its last own step."""
    evidence = builder.evidence_nodes

    def faulty(graph, *args):
        made = evidence(graph, *args)
        change(graph)
        return made

    monkeypatch.setattr(builder, "evidence_nodes", faulty)


@pytest.mark.parametrize("fault", list(GRAPH_FAULTS))
def test_the_builder_runs_those_checks(monkeypatch, tmp_path, fault):
    on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    change, message = GRAPH_FAULTS[fault]
    _inject(monkeypatch, change)
    with pytest.raises(ValueError, match=message):
        builder.documents()


def test_no_pension_node_runs_while_the_step_is_off(made):
    packaged = READ("transport_graph")
    builder.check_pension_nodes(packaged, False, False)
    who = made[False][1]["transport_graph.json"]
    builder.check_pension_nodes(who, True, False)
    for graph, receipt, amounts in (
        (packaged, True, False),
        (who, False, False),
        (who, True, True),
        (made[True][1]["transport_graph.json"], True, False),
    ):
        with pytest.raises(ValueError, match="exactly the step's own|must come from"):
            builder.check_pension_nodes(
                graph, receipt, amounts, on.made_up_declarations()
            )


#: Every column that the brief's table names, with its readers, written by hand.
READERS = {
    "us_pension_record": {
        "be.pensions.pool",
        "be.pensions.order",
        "be.pensions.receipt",
    },
    "us_pension_rank": {"be.pensions.order"},
    "pension_standin_draw": {"be.pensions.order"},
    "pension_standin_class": {"be.pensions.choose"},
    "pension_standin": {"be.pensions.order", "be.pensions.receipt"},
    "pension_order_is_us": {"be.pensions.amount"},
    "pension_standin_order": {"be.pensions.map", "be.pensions.amount"},
    "receives_legal_pension": {
        "be.pensions.amount",
        "be.work.flags",
        "be.income_tax.total",
    },
    "legal_pension_receipt_source": {"be.pensions.amount"},
    "legal_pension_type": {"be.pensions.amount"},
    "legal_pension_gross_annual_cents": {
        "be.pension_tax.gross",
        "be.pension_tax.legal",
    },
    "legal_pension_gross_monthly_cents": set(),
    "legal_pension_amount_source": set(),
    "pension_standin_class_used": set(),
    "belgium_pit_pensioner_annual_gross_pension": {
        TAX[0],
        TAX[2],
        "be.evidence.input_closure",
    },
    "belgium_pit_pensioner_annual_legal_pension": {
        TAX[0],
        TAX[2],
        "be.evidence.input_closure",
    },
    "belgium_pit_pensioner_article_153_tax_share_attributable_to_pension_income": {
        TAX[2],
        "be.evidence.input_closure",
    },
    # The pension flag again, and the second activity that is worked out from it.
    **{
        name: {
            "be.rules.self_employed_contributions",
            "be.rules.individual_income_tax",
            # The corrections run both rules again.
            "be.work.contribution_costs",
            "be.work.credit_income",
            "be.work.before_corrections",
            "be.evidence.input_closure",
        }
        for name in (builder.RECEIPT, builder.SECONDARY)
    },
}


def test_only_the_choice_reads_marital_status_and_the_boundary_stays_six(made):
    nodes = _nodes(made[True][1]["transport_graph.json"])
    assert [
        name
        for name in [*WHO, *AMOUNTS, *TAX]
        if ("person", "legal_marital_status") in builder.cells_read(nodes[name])
    ] == ["be.pensions.choose"]
    assert {
        item["column"]
        for name in ("be.pensions.receipt", "be.pensions.amount")
        for item in nodes[name]["outputs"]
    } == {
        "receives_legal_pension",
        "legal_pension_receipt_source",
        "legal_pension_type",
        "legal_pension_gross_monthly_cents",
        "legal_pension_gross_annual_cents",
        "legal_pension_amount_source",
    }


def test_each_pension_column_has_exactly_its_readers(made):
    found = {name: set() for name in READERS}
    graph = made[True][1]["transport_graph.json"]
    for row in graph["nodes"]:
        for _, column in builder.cells_read(row):
            if column in found:
                found[column].add(row["id"])
    assert found == READERS
    # Everything that the step writes is in the builder's table or is a rule's output.
    own = {*WHO, *AMOUNTS, *TAX}
    written = {
        item["column"]
        for row in graph["nodes"]
        if row["id"] in own and not row["id"].startswith("be.rules.")
        for item in row["outputs"]
    }
    totals = {"individual_income_tax_total", "income_tax_file"}
    assert written - totals <= set(builder.PENSION_READERS)


@pytest.mark.parametrize("rewrite", [False, True])
@pytest.mark.parametrize("population", ["be.central", "be.family_benefits"])
@pytest.mark.parametrize("column", list(READERS))
def test_nobody_else_may_read_a_pension_column(made, column, population, rewrite):
    graph = _plain(made[True][1]["transport_graph.json"])
    builder.check_pension_reads(graph)
    graph["nodes"].append(_toy(population, column, rewrite=rewrite))
    with pytest.raises(
        ValueError, match=f"be.toy.reader must not read or rewrite {column}"
    ):
        builder.check_pension_reads(graph)


@pytest.mark.parametrize(
    ("reader", "column"),
    [
        ("be.toy.reader", "us_pension_rank"),
        ("be.toy.reader", "pension_standin"),
        ("be.toy.reader", "legal_pension_gross_monthly_cents"),
        ("be.toy.reader", builder.RECEIPT),
        ("be.toy.reader", builder.SECONDARY),
        ("be.export.prepare", "receives_legal_pension"),
        ("be.export.prepare", "belgium_pit_pensioner_annual_gross_pension"),
        ("be.export.prepare", "belgium_pit_pensioner_annual_legal_pension"),
    ],
)
def test_the_builder_refuses_another_reader(monkeypatch, tmp_path, reader, column):
    on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)

    def change(graph):
        if reader == "be.toy.reader":
            graph["nodes"].append(_toy("be.family_benefits", column))
        else:
            # The battery shares the export's list, so the fault needs its own.
            row = _nodes(graph)[reader]
            row["inputs"] = deepcopy(row["inputs"])
            row["inputs"][0]["columns"].append(column)

    _inject(monkeypatch, change)
    with pytest.raises(ValueError, match=f"{reader} must not read or rewrite {column}"):
        builder.documents()


def test_no_concept_has_a_pension_column_name():
    names = {item.name for item in builder.CONCEPTS}
    donor = {builder.PENSION_RECORD, builder.PENSION_RANK}
    assert names & set(builder.PENSION_READERS) == donor


@pytest.fixture(scope="module")
def composed(made):
    return {amounts: on.compose(*made[amounts]) for amounts in (False, True)}


@pytest.mark.parametrize("amounts", [False, True])
def test_create_selects_the_pension_profile(made, composed, amounts):
    create = composed[amounts].node("be.create")
    profile = json.loads(create.params["donor_profile"])
    assert profile == made[amounts][0]["donor_profile"]
    assert profile["version"] == 5
    columns = {
        item.column: item.dtype for item in create.outputs if item.entity == "person"
    }
    assert columns["us_pension_record"] == "string"
    assert columns["us_pension_rank"] == "float64"


@pytest.mark.parametrize("amounts", [False, True])
def test_who_comes_before_calibration_and_amounts_after(made, composed, amounts):
    graph = made[amounts][1]["transport_graph.json"]
    ancestors = builder.calibration_ancestors(graph)
    assert ancestors.issuperset(WHO)
    assert ancestors.isdisjoint([*AMOUNTS, *TAX, "be.work.flags"])
    compiled = compile_graph(composed[amounts])
    found, waiting = set(), ["be.calibrate"]
    while waiting:
        new = set(compiled.predecessors[waiting.pop()]) - found
        found |= new
        waiting += new
    assert found | {"be.calibrate"} == ancestors


# ---------------------------------------------------------------------------
# Who, on made-up people
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def surface(compiled, facts):
    """be.facts.precal's surface: the 138 rate rows and the 98 band rows."""
    document, parsed, registry = compiled
    payload = encode_target_surface(
        registry,
        parsed,
        references_sha256=reference_document_sha256(document),
        facts={
            "facts_sha256": "0" * 64,
            "manifest_sha256": "1" * 64,
            "n_facts": len(facts),
        },
    )
    return ArtifactValue(
        payload, TARGET_SURFACE_TYPE, "0" * 64, "1" * 64, NumericScope()
    )


TEXT = pd.StringDtype("python")


def _people(**columns):
    """People of 70 in Flanders without work, a US record or a Belgian job."""
    count = max(len(value) for value in columns.values() if not isinstance(value, str))
    ids = np.arange(1, count + 1, dtype="int64")
    given = {
        "age": 70,
        "sex": "female",
        "region_nuts1": "BE2",
        "legal_marital_status": "married",
        "us_pension_record": "none",
        "us_pension_rank": 0.0,
        "labour_force_status": "retired",
        "has_belgian_job": False,
        "take_up_seed": derive_transport_seed(ids, "be:takeup:v0"),
    } | columns
    person = pd.DataFrame({"person_id": ids, "person_household_id": ids, **given})
    return person.astype(
        {
            "age": "int64",
            "sex": TEXT,
            "region_nuts1": TEXT,
            "legal_marital_status": TEXT,
            "us_pension_record": TEXT,
            "us_pension_rank": "float64",
            "labour_force_status": TEXT,
            "has_belgian_job": "bool",
        }
    )


RECORDS = ("none", "retirement", "survivor", "dependent", "no_reason")
STATUSES = ("employed", "unemployed", "retired", "disabled", "other_inactive")


def _class_by_hand(age, record, job, status):
    """The brief's table, row by row."""
    if age < 60:
        return 0
    held = record in ("retirement", "survivor", "no_reason")
    if age >= 65:
        return 1 if held else 3 if record == "dependent" else 2
    if status == "disabled" or record == "dependent":
        return 99
    if record == "no_reason" and age in (60, 61):
        return 99
    first = 15 if job else 13 if status == "employed" else 11
    return first if held else first + 1


def test_the_class_of_each_person(composed):
    rows = [
        (age, record, job, status)
        for age in (59, 60, 61, 62, 64, 65)
        for record in RECORDS
        for job in (False, True)
        for status in STATUSES
    ]
    ages, records, jobs, statuses = map(list, zip(*rows, strict=True))
    person = _people(
        age=ages,
        us_pension_record=records,
        has_belgian_job=jobs,
        labour_force_status=statuses,
    )
    person, _ = on.run_node(composed[False].node(WHO[0]), person, np.ones(len(rows)))
    expected = [_class_by_hand(*row) for row in rows]
    assert set(expected) == {0, 1, 2, 3, 11, 12, 13, 14, 15, 16, 99}
    assert person["pension_standin_class"].tolist() == expected


@pytest.mark.parametrize("age", [60, 65])
def test_an_unknown_record_stops_the_step(composed, surface, age):
    person = _people(age=[age] * 5, us_pension_record=["none"] * 4 + ["pension"])
    weights = np.ones(5)
    person, _ = on.run_node(composed[False].node(WHO[0]), person, weights)
    with pytest.raises(ValueError, match=r"undeclared classes \[0\]"):
        on.run_node(composed[False].node(WHO[1]), person, weights, surface)


def _who(composed, surface, person, weights):
    receipts = {}
    for name in WHO:
        person, receipts[name] = on.run_node(
            composed.node(name), person, weights, surface
        )
    return person, receipts


@pytest.fixture(scope="module")
def crowd():
    """Each sex, region and band has 80 people per status, plus some under 60."""
    rng = np.random.default_rng(3)
    rows = [
        {
            "region_nuts1": region,
            "sex": sex,
            "age": int(rng.integers(first, last + 1)),
            "us_pension_record": str(
                rng.choice(RECORDS, p=[0.5, 0.35, 0.1, 0.02, 0.03])
            ),
            "labour_force_status": str(
                rng.choice(STATUSES, p=[0.3, 0.05, 0.4, 0.05, 0.2])
            ),
            "has_belgian_job": bool(rng.random() < 0.25),
        }
        for region in REGIONS
        for sex in ("female", "male")
        for first, last in [(30, 59), *AGES.values()]
        for _ in range(400)
    ]
    table = pd.DataFrame(rows)
    table["legal_marital_status"] = np.resize(
        ["married", "widowed", "never_married", "divorced", "separated"], len(rows)
    )
    ranks = np.where(
        table["us_pension_record"].isin(["retirement", "survivor", "no_reason"]),
        rng.uniform(0.001, 0.999, len(table)),
        0.0,
    )
    return _people(
        **{name: table[name].to_numpy() for name in table}, us_pension_rank=ranks
    )


WEIGHT = 7.0


@pytest.fixture(scope="module")
def chosen(composed, surface, crowd):
    weights = np.full(len(crowd), WEIGHT)
    return _who(composed[False], surface, crowd, weights)


def test_every_cell_gets_its_number(chosen):
    person, _ = chosen
    for (sex, band, group), counts in REGIONAL.items():
        first, last = AGES[band]
        inside = (person["sex"] == sex) & person["age"].between(first, last)
        if group:
            inside &= person["legal_marital_status"].isin(MARITAL[group])
        if group == "never_married":
            places = [(None, NATIONAL[band])]
        else:
            places = zip(REGIONS, counts, strict=True)
        for region, (pensioners, residents, *_) in places:
            cell = (
                inside
                if region is None
                else inside & (person["region_nuts1"] == region)
            )
            expected = 80 * len(MARITAL[group]) if group else 400
            assert cell.sum() == expected * (3 if region is None else 1)
            wanted = pensioners / residents * cell.sum() * WEIGHT
            got = WEIGHT * person.loc[cell, "receives_legal_pension"].sum()
            assert abs(got - wanted) <= WEIGHT / 2 + 1e-9
    young = person["age"] < 60
    assert young.sum() == 2_400
    assert not person.loc[young, "receives_legal_pension"].any()


def _cell(place, sex, band, group):
    first, last = AGES[band]
    predicates = []
    regions = REGIONS if place == "belgium" else (place,)
    if place != "belgium":
        predicates.append({"column": "region_nuts1", "operator": "eq", "value": place})
    predicates += [
        {"column": "sex", "operator": "eq", "value": sex},
        {"column": "age", "operator": "ge", "value": first},
    ]
    if first < 85:
        predicates.append({"column": "age", "operator": "lt", "value": last + 1})
    if group:
        predicates.append(
            {
                "column": "legal_marital_status",
                "operator": "in",
                "value": MARITAL[group],
            }
        )
    names = [_ending(region, sex, band, group) for region in regions]
    return {
        "name": _ending(place, sex, band, group),
        "predicates": predicates,
        "numerator": [f"{PENSIONERS}__{name}" for name in names],
        "denominator": [f"{RESIDENTS}__{name}" for name in names],
    }


def test_the_choice_is_the_59_cells_tried_in_the_preview(made):
    nodes = _nodes(made[False][1]["transport_graph.json"])
    assignment = json.loads(nodes[WHO[1]]["params"]["assignment"])
    assert assignment["input_domains"]["legal_marital_status"] == {
        "values": ["never_married", "married", "separated", "divorced", "widowed"]
    }
    assert assignment["cells"] == [
        _cell(place, sex, band, group)
        for sex, band, group in REGIONAL
        for place in (("belgium",) if group == "never_married" else REGIONS)
    ]


def test_only_five_cells_use_three_rows_per_side():
    national = regional = 0
    for cell in builder.pension_cells():
        regions = [p for p in cell["predicates"] if p["column"] == "region_nuts1"]
        if regions:
            assert (
                len(regions) == len(cell["numerator"]) == len(cell["denominator"]) == 1
            )
            regional += 1
        else:
            assert cell["name"].startswith("belgium__female__")
            assert cell["name"].endswith("__never_married")
            assert len(cell["numerator"]) == len(cell["denominator"]) == 3
            national += 1
    assert (national, regional) == (5, 54)


def test_every_status_has_one_cell_from_60(compiled):
    rows = [
        (region, sex, age, status)
        for region in REGIONS
        for sex in ("female", "male")
        for age in [59, *range(60, 86), 100]
        for status in ("married", "separated", "never_married", "divorced", "widowed")
    ]
    region, sex, age, status = zip(*rows, strict=True)
    person = _people(region_nuts1=region, sex=sex, age=age, legal_marital_status=status)
    person["pension_standin_class"] = 1
    weights = np.ones(len(rows))
    assignment = builder.pension_assignment()
    _, receipt = assign_ordered(
        person, assignment, weights=weights, rows=compiled[2].specs
    )
    counts = {cell["cell"]: cell["people"] for cell in receipt["cells"]}
    assert counts["be1__female__65_69__married"] == 10
    assert counts["be2__female__60_64__all_others"] == 20
    assert counts["be3__male__75_79"] == 25
    assert sum(counts.values()) == (person["age"] >= 60).sum()
    broken = deepcopy(assignment)
    married = next(
        cell
        for cell in broken["cells"]
        if cell["name"] == "be1__female__65_69__married"
    )
    married["predicates"][-1]["value"].remove("separated")
    with pytest.raises(ValueError, match="5 eligible person rows are in no cell"):
        assign_ordered(person, broken, weights=weights, rows=compiled[2].specs)
    person.loc[5, "legal_marital_status"] = "other"
    with pytest.raises(ValueError, match="legal_marital_status"):
        assign_ordered(person, assignment, weights=weights, rows=compiled[2].specs)


def test_national_cell_can_fill_when_brussels_alone_cannot(compiled):
    # Inject class 99 to test the choice in isolation. The pool bars nobody from 65.
    person = _people(
        age=[65] * 100,
        legal_marital_status="never_married",
        region_nuts1=["BE1"] * 10 + ["BE2"] * 45 + ["BE3"] * 45,
    )
    person["pension_standin_class"] = [99] * 10 + [1] * 90
    assignment = builder.pension_assignment()
    values = {"weights": np.ones(100), "rows": compiled[2].specs}
    chosen, _ = assign_ordered(person, assignment, **values)
    assert chosen["pension_standin"].sum() == 82
    assert not chosen["pension_standin"][:10].any()
    assignment["cells"] = [
        _cell(region, "female", "65_69", "never_married") for region in REGIONS
    ]
    with pytest.raises(ValueError, match="be1__female__65_69__never_married.*runs out"):
        assign_ordered(person, assignment, **values)


def test_flanders_cannot_lower_the_rate_or_choose_barred_widows(composed, surface):
    person = _people(
        age=[64] * 100,
        legal_marital_status="widowed",
        labour_force_status=["disabled"] * 19 + ["retired"] * 81,
    )
    with pytest.raises(ValueError, match="be2__female__60_64__widowed.*runs out"):
        _who(composed[False], surface, person, np.ones(100))
    person.loc[18, "labour_force_status"] = "retired"
    after, _ = _who(composed[False], surface, person, np.ones(100))
    assert after["receives_legal_pension"].tolist() == [False] * 18 + [True] * 82


def _old_assignment():
    return {
        "seed_column": "take_up_seed",
        "seed": 0,
        "stream": "be:legal_pensions:v1",
        "class_column": "pension_standin_class",
        "classes": [1, 2, 3, 11, 12, 13, 14, 15, 16],
        "barred_class": 99,
        "input_domains": {
            "age": {"kind": "nonnegative_integer"},
            "region_nuts1": {"values": list(REGIONS)},
            "sex": {"values": ["female", "male"]},
        },
        "eligible": [{"column": "age", "operator": "ge", "value": 60}],
        "cells": [
            _cell(region, sex, band, "")
            for region in REGIONS
            for sex in ("female", "male")
            for band in AGES
        ],
        "mode": "ordered",
        "outputs": {"flag": "pension_standin", "class": "pension_standin_class_used"},
    }


def test_men_keep_the_same_pensions_person_by_person(crowd, chosen):
    before = _old_assignment()
    rows = []
    for cell in before["cells"]:
        place, sex, band = cell["name"].split("__")
        # The old rows summed all statuses, with the same Statbel denominators.
        counts = [
            group[REGIONS.index(place.upper())]
            for (who, ages, _), group in REGIONAL.items()
            if who == sex and ages == band
        ]
        for index, side in enumerate(("numerator", "denominator")):
            rows.append(
                SimpleNamespace(
                    name=cell[side][0],
                    value=sum(pair[index] for pair in counts),
                    entity="person",
                    metadata={"ledger_measure_unit": "count"},
                )
            )
    person = crowd.assign(
        pension_standin_class=[
            _class_by_hand(
                row.age,
                row.us_pension_record,
                row.has_belgian_job,
                row.labour_force_status,
            )
            for row in crowd.itertuples()
        ]
    )
    old, _ = assign_ordered(
        person, before, weights=np.full(len(person), WEIGHT), rows=rows
    )
    men = person["sex"] == "male"
    assert (
        old.loc[men, "pension_standin"].tolist()
        == chosen[0].loc[men, "receives_legal_pension"].tolist()
    )


def test_reversing_the_cells_keeps_every_choice(crowd, chosen, compiled):
    after = chosen[0]
    person = crowd.assign(pension_standin_class=after["pension_standin_class"])
    assignment = builder.pension_assignment()
    assignment["cells"].reverse()
    other, _ = assign_ordered(
        person, assignment, weights=np.full(len(person), WEIGHT), rows=compiled[2].specs
    )
    assert other["pension_standin"].tolist() == after["receives_legal_pension"].tolist()


def test_the_boundary_says_where_each_pension_comes_from(chosen):
    person, _ = chosen
    has = person["receives_legal_pension"]
    held = person["us_pension_record"].isin(["retirement", "survivor", "no_reason"])
    expected = np.where(~has, "none", np.where(held, "us_record", "belgian_rate_fill"))
    assert (person["legal_pension_receipt_source"] == expected).all()
    assert set(expected) == {"none", "us_record", "belgian_rate_fill"}
    types = np.where(has, "not_known", "none")
    assert (person["legal_pension_type"] == types).all()
    assert (has == person["pension_standin"]).all()


def test_a_disabled_person_of_63_is_never_chosen(composed, surface):
    """Nor when the cell runs short: the node stops."""
    # Brussels non-widows at 60 to 64 have a rate of 9.2%, or 1.85 of 20.
    status = ["disabled"] * 10 + ["retired"] * 10
    person = _people(
        age=[63] * 20,
        region_nuts1="BE1",
        us_pension_record=["retirement"] * 10 + ["none"] * 10,
        labour_force_status=status,
    )
    weights = np.ones(20)
    after, _ = _who(composed[False], surface, person, weights)
    assert after["receives_legal_pension"].sum() == 2
    assert not after["receives_legal_pension"][:10].any()
    person["labour_force_status"] = pd.array(["disabled"] * 19 + ["retired"], TEXT)
    person, _ = on.run_node(composed[False].node(WHO[0]), person, weights)
    with pytest.raises(
        ValueError, match="'be1__female__60_64__all_others' runs out of people"
    ):
        on.run_node(composed[False].node(WHO[1]), person, weights, surface)


def test_a_widow_comes_first_and_a_worker_last_before_65(composed, surface):
    # Men of 60 to 64 in Flanders: 36.5%, so 36 of 100.
    count = 100
    records = ["survivor"] * 10 + ["none"] * 26 + ["retirement"] * 64
    jobs = [False] * 36 + [True] * 64
    person = _people(
        age=[62] * count, sex="male", us_pension_record=records, has_belgian_job=jobs
    )
    after, _ = _who(composed[False], surface, person, np.ones(count))
    assert after["receives_legal_pension"].tolist() == [True] * 36 + [False] * 64
    # One person without a job fewer, and the first of the workers with a record goes in.
    person.loc[35, "has_belgian_job"] = True
    after, _ = _who(composed[False], surface, person, np.ones(count))
    assert after["receives_legal_pension"][:35].all()
    assert not after["receives_legal_pension"][35]
    assert after["receives_legal_pension"][36:].sum() == 1


def test_from_65_work_makes_no_difference_without_a_record(chosen):
    person, _ = chosen
    group = person[(person["age"] >= 65) & (person["us_pension_record"] == "none")]
    rates = group.groupby("has_belgian_job")["receives_legal_pension"].mean()
    assert 0.6 < rates[True] < 0.95
    assert abs(rates[True] - rates[False]) < 0.05
    by_status = group.groupby("labour_force_status")["receives_legal_pension"].mean()
    assert by_status.max() - by_status.min() < 0.1


def test_the_order_of_amounts(chosen):
    person, _ = chosen
    has, rank = person["pension_standin"], person["us_pension_rank"]
    held = person["us_pension_record"].isin(["retirement", "survivor", "no_reason"])
    us = person["pension_order_is_us"]
    assert (us == (has & held)).all()
    order = person["pension_standin_order"]
    assert (order[us] == rank[us]).all()
    assert (order[has & ~us] == person["pension_standin_draw"][has & ~us]).all()
    assert (order[~has] == 0).all() and (order[has] > 0).all()
    # The choice's own draw would put everyone it filled in at the bottom.
    filled = person[has & ~us]
    assert 0.45 < filled["pension_standin_draw"].mean() < 0.55


def test_a_record_without_a_rank_takes_a_random_place(composed, surface):
    person = _people(age=[70] * 40, us_pension_record=["retirement"] * 40)
    after, _ = _who(composed[False], surface, person, np.ones(40))
    has = after["receives_legal_pension"]
    assert has.any() and not after["pension_order_is_us"].any()
    assert (
        after["pension_standin_order"][has] == after["pension_standin_draw"][has]
    ).all()
    # A place of zero would leave a pensioner without an amount.
    after = after.drop(columns=["pension_order_is_us", "pension_standin_order"])
    after["pension_standin_draw"] = 0.0
    zero, _ = on.run_node(composed[False].node(WHO[3]), after, np.ones(40))
    assert (zero["pension_standin_order"][has] == 1e-12).all()


@pytest.mark.filterwarnings("ignore:overflow encountered")
@pytest.mark.parametrize("rank", [1_800.0, 1.000001, -0.1])
def test_a_rank_outside_0_to_1_stops_the_step(composed, surface, rank):
    """A US amount in its place would put someone above everybody placed at random."""
    weights = np.ones(5)
    person = _people(
        age=[70] * 5,
        us_pension_record=["retirement"] * 5,
        us_pension_rank=[0.0, 0.5, 1.0, 0.2, rank],
    )
    for name in WHO[:3]:
        person, _ = on.run_node(composed[False].node(name), person, weights, surface)
    order = composed[False].node(WHO[3])
    with pytest.raises(ValueError, match="non-finite person.pension_standin_order"):
        on.run_node(order, person, weights)
    on.run_node(order, person.assign(us_pension_rank=1.0), weights)


def test_stretching_us_ranks_changes_nobody(composed, surface, crowd, chosen):
    """A US amount only orders people. No size of it decides who has a pension."""
    before, _ = chosen
    stretched = crowd.assign(us_pension_rank=crowd["us_pension_rank"] ** 3)
    after, _ = _who(composed[False], surface, stretched, np.full(len(crowd), WEIGHT))
    assert (after["pension_standin"] == before["pension_standin"]).all()
    us = before["pension_order_is_us"]
    for table in (before, after):
        table = table[us].sort_values("pension_standin_order", kind="stable")
        assert table["us_pension_rank"].is_monotonic_increasing
    order = [
        table[us].sort_values("pension_standin_order")["person_id"].tolist()
        for table in (before, after)
    ]
    assert order[0] == order[1]


def test_pay_and_jobs_are_the_same_with_the_step_on(made, jobs_only):
    before = _nodes(jobs_only[1]["transport_graph.json"])
    for amounts in (False, True):
        after = _nodes(made[amounts][1]["transport_graph.json"])
        for name in (
            "be.jobs.flags",
            "be.jobs.pool",
            "be.jobs.choose",
            "be.money.normalize",
            "be.earnings.map",
            "be.earnings.cents",
        ):
            assert after[name] == before[name]
        # The rows they read are the same ones, too.
        rows = {
            row["name"]: row
            for row in made[amounts][0]["precal_references"]["target_references"]
        }
        for row in jobs_only[0]["precal_references"]["target_references"]:
            if row["metadata"].get("precal_use") in (
                "job_rate:employees",
                "job_rate:residents",
                builder.PAY_USE,
            ):
                assert rows[row["name"]] == row


# ---------------------------------------------------------------------------
# The flags that the contribution rules read
# ---------------------------------------------------------------------------


def _flags(node_row, people):
    """Run be.work.flags. ``people``: age, pension, pay, profit, farm profit."""
    ages, pensions, pays, profits, farms = map(list, zip(*people, strict=True))
    person = _people(
        age=ages,
        receives_legal_pension=pensions,
        employment_income=pays,
        nonfarm_self_employment_income=profits,
        farm_self_employment_income=farms,
    ).astype(
        {
            "receives_legal_pension": "bool",
            "employment_income": "float64",
            "nonfarm_self_employment_income": "float64",
            "farm_self_employment_income": "float64",
        }
    )
    return on.run_node(node_row, person, np.ones(len(people)))[0]


@pytest.mark.parametrize("amounts", [False, True])
def test_the_flags_follow_the_steps_own_pension(composed, amounts):
    people = [
        (63, True, 0, 0, 0),
        (63, False, 0, 0, 0),
        (70, True, 0, 0, 0),
        (70, False, 0, 0, 0),
        (70, True, 20_000, 5_000, 0),
        (63, True, 20_000, 5_000, 0),
        (70, False, 20_000, 5_000, 0),
    ]
    person = _flags(composed[amounts].node("be.work.flags"), people)
    assert person[builder.RECEIPT].tolist() == [row[1] for row in people]
    assert person[builder.PENSION_AGE].tolist() == [row[0] == 70 for row in people]
    assert person[builder.SECONDARY].tolist()[4:] == [False, True, True]
    if amounts:
        assert (person[builder.PENSIONER_AGE] == person[builder.PENSION_AGE]).all()
    else:
        assert builder.PENSIONER_AGE not in person


def test_nobody_with_a_pension_gets_the_low_income_credit(composed, jobs_only):
    """The credit's net income leaves pensions out."""
    people = [
        (63, False, 0, 5_000, 0),
        (63, True, 0, 5_000, 0),
        (70, False, 0, 5_000, 0),
        (70, True, 0, 5_000, 0),
        (63, False, 20_000, 5_000, 0),
    ]
    for amounts in (False, True):
        person = _flags(composed[amounts].node("be.work.flags"), people)
        assert person[builder.CREDIT_CONDITIONS].tolist() == [True, *[False] * 4]
    # Without the step nobody has a pension, so only age decides.
    row = _nodes(jobs_only[1]["transport_graph.json"])["be.work.flags"]
    params = {**composed[False].node("be.work.flags").params, **row["params"]}
    node = replace(composed[False].node("be.work.flags"), params=params)
    off = _flags(node, people)
    assert off[builder.CREDIT_CONDITIONS].tolist() == [True, True, *[False] * 3]


def test_a_loss_counts_as_self_employment(composed):
    people = [
        (70, True, 0, -1, 0),
        (70, True, 0, 3_000, -3_000),
        (70, True, 0, 0, 0),
        (70, True, 0, 0, 1),
    ]
    person = _flags(composed[True].node("be.work.flags"), people)
    assert person["has_self_employment_income"].tolist() == [True, True, False, True]


@pytest.mark.parametrize("amounts", [False, True])
def test_the_runs_that_change_who_has_a_pension(monkeypatch, tmp_path, amounts):
    changed = on.turn_pensions_on(monkeypatch, tmp_path, amounts)
    made = builder.documents()
    main = _nodes(made["transport_graph.json"])
    receipts = {}
    for run in ("no_pension_receipt", "receipt_by_age"):
        documents = builder.run_documents(run)
        assert list(documents) == ["transport_graph.json"]
        nodes = _nodes(documents["transport_graph.json"])
        assert [name for name in main if nodes[name] != main[name]] == ["be.work.flags"]
        before, after = main["be.work.flags"], nodes["be.work.flags"]
        assert before["outputs"] == after["outputs"]
        columns = json.loads(after["params"]["declaration"])["columns"]
        receipts[run] = {row["column"]: row["expression"] for row in columns}[
            builder.RECEIPT
        ]
        # The contribution assumption doesn't change who can get the credit.
        node = on.compose(changed, {**made, **documents}).node("be.work.flags")
        people = [(63, True, 0, 5_000, 0), (63, False, 0, 5_000, 0)]
        person = _flags(node, people)
        assert person[builder.CREDIT_CONDITIONS].tolist() == [False, True]
    assert receipts == {
        "no_pension_receipt": False,
        "receipt_by_age": ["column", builder.PENSION_AGE],
    }


def test_the_pension_runs_need_the_step(monkeypatch, tmp_path):
    for run in ("receipt_by_age", "pension_credits_off"):
        with pytest.raises(
            ValueError, match=f"Run '{run}' is refused while be.pension"
        ):
            builder.run_documents(run)
    on.turn_pensions_on(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="while be.pension_tax.share is off"):
        builder.run_documents("pension_credits_off")


def test_the_texts_say_what_is_on(made):
    names = {
        builder.RECEIPT: "receives_legal_pension",
        "belgium_self_employed_early_retirement_pension_suspended_for_income_ceiling": (
            "gives some people under pension age a pension"
        ),
        builder.CREDIT_CONDITIONS: "nobody with one gets the credit",
        "belgium_pit_article_289ter_total_net_income": (
            "It leaves state pensions out, and nobody with one gets the credit"
        ),
    }
    packaged = {
        (row["rulespec_path"], row["input"]): row
        for row in READ("axiom_input_closure")["entries"]
    }
    for amounts in (False, True):
        entries = made[amounts][1]["axiom_input_closure.json"]["entries"]
        for name, words in names.items():
            # The pensioner file's own entries carry reasons of their own.
            found = [
                row
                for row in entries
                if row["input"] == name and (row["rulespec_path"], name) in packaged
            ]
            assert found and all(words in row["reason"] for row in found)
        for row in entries:
            old = packaged.get((row["rulespec_path"], row["input"]))
            if old is not None and row["input"] not in names:
                assert row == old
            elif old is not None:
                assert {**row, "reason": 0} == {**old, "reason": 0}


# ---------------------------------------------------------------------------
# Amounts
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def paid(composed, surface):
    """10,000 pensioners, and as many people without a pension, mapped to euros."""
    rng = np.random.default_rng(5)
    count = 10_000
    has = np.repeat([True, False], count)
    us = has & (rng.random(2 * count) < 0.7)
    person = _people(
        age=rng.integers(65, 96, 2 * count),
        sex=np.where(rng.random(2 * count) < 0.5, "female", "male"),
    ).assign(
        receives_legal_pension=has,
        legal_pension_receipt_source=pd.array(
            np.where(us, "us_record", np.where(has, "belgian_rate_fill", "none")), TEXT
        ),
        legal_pension_type=pd.array(np.where(has, "not_known", "none"), TEXT),
        pension_order_is_us=us,
        pension_standin_order=np.where(has, rng.uniform(1e-6, 1, 2 * count), 0.0),
    )
    weights = rng.uniform(1, 2, 2 * count)
    order = person["pension_standin_order"].to_numpy()
    person, _ = on.run_node(composed[True].node(AMOUNTS[0]), person, weights, surface)
    euros = person["pension_standin_order"].to_numpy()
    for name in AMOUNTS[1:]:
        person, _ = on.run_node(composed[True].node(name), person, weights, surface)
    return person.assign(order=order, euros=euros), weights


def test_mapped_amounts_follow_the_bands_of_each_sex(paid, compiled):
    person, weights = paid
    values = {spec.name: spec.value for spec in compiled[2].specs}
    for sex in ("female", "male"):
        mask = ((person["sex"] == sex) & person["receives_legal_pension"]).to_numpy()
        targets = np.array(
            [values[generator.pension_band_name(sex, index)] for index in range(49)]
        )
        bands = np.minimum(person["euros"].to_numpy()[mask] // 125, 48).astype(int)
        shares = np.bincount(bands, weights[mask], minlength=49) / weights[mask].sum()
        heaviest = weights[mask].max() / weights[mask].sum()
        assert shares == pytest.approx(targets / targets.sum(), abs=2 * heaviest)
        table = person[mask].sort_values("order")
        assert table["euros"].is_monotonic_increasing
    assert (person.loc[~person["receives_legal_pension"], "euros"] == 0).all()


def test_the_boundary_holds_cents_and_the_year(paid):
    person, _ = paid
    has = person["receives_legal_pension"]
    monthly = person["legal_pension_gross_monthly_cents"]
    assert (monthly == np.round(person["euros"] * 100)).all()
    assert (
        abs(person["legal_pension_gross_annual_cents"] - monthly * 12.2198) <= 0.51
    ).all()
    sources = np.where(
        ~has,
        "none",
        np.where(
            person["pension_order_is_us"],
            "belgian_bands_us_order",
            "belgian_bands_random_order",
        ),
    )
    assert (person["legal_pension_amount_source"] == sources).all()
    euros = person["legal_pension_gross_annual_cents"] / 100
    assert (person[builder.PENSIONER_GROSS] == euros).all()
    assert (person[builder.PENSIONER_LEGAL] == euros).all()


def test_two_thousand_euros_a_month(composed):
    """Not times 12, and not euros for cents."""
    person = _people(age=[70, 70]).assign(
        receives_legal_pension=[True, False],
        legal_pension_receipt_source=pd.array(["us_record", "none"], TEXT),
        legal_pension_type=pd.array(["not_known", "none"], TEXT),
        pension_order_is_us=[True, False],
        pension_standin_order=[2_000.0, 0.0],
    )
    for name in AMOUNTS[1:]:
        person, _ = on.run_node(composed[True].node(name), person, np.ones(2))
    assert person["legal_pension_gross_monthly_cents"].tolist() == [200_000, 0]
    assert person["legal_pension_gross_annual_cents"].tolist() == [2_443_960, 0]
    assert person[builder.PENSIONER_GROSS].tolist() == [24_439.60, 0]
    assert person[builder.PENSIONER_LEGAL].tolist() == [24_439.60, 0]


def test_the_parked_file_names_no_fact_and_keeps_two_constants_open():
    text = builder.LEGAL_PENSIONS.read_text()
    parked = json.loads(text)
    assert not builder.FACT_KEY.search(text)
    assert not builder.carries_other_references(parked)
    constants = parked["constants"]
    assert constants["removed_share"]["values"] == {"female": None, "male": None}
    assert constants["tail_exponent"]["value"] is None
    assert constants["holiday_pay_2025"]["value"] is None
    # PensionStat's averages, with a civil-service pension over without.
    assert constants["civil_service_stretch"]["values"] == {
        "female": round(3_050.45 / 1_621.00, 3),
        "male": round(3_548.76 / 2_014.04, 3),
    }
    assert constants["january_to_year"]["value"] == "12.2198"
    assert round(1 + 11 * 1.7410 / 1.7069, 4) == 12.2198
    assert constants["groups"]["receipt"] == constants["groups"]["amount"] == []
    assert all(entry["basis"] for entry in constants.values())
    root = paths_for("microcosm-build").tests.parents[2]
    assert builder.LEGAL_PENSIONS == root / "tools/be_legal_pensions.json"
