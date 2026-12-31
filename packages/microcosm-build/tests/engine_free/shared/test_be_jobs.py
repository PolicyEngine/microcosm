"""Belgium's job step: who has a Belgian job, decided before calibration.

The package holds the step's 360 rows parked and exempt, so the step is off. These
tests switch it on in memory, on the facts that ``be_jobs_on`` makes up. Every person,
weight and count here is made up, except table 17's class counts, which the pay map
reads from the same fixture as in ``test_be_pay_map``.
"""

from __future__ import annotations

import ast
import gzip
import inspect
import json
import textwrap
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from microcosm.build.ledger_targets import compile_ledger_target_references
from microcosm.build.reference_profiles import reference_document_sha256
from microcosm.build.transport.compose import (
    TransportGraphConfig,
    compose_transport_graph,
    load_transport_spec,
)
from microcosm.build.transport.ordered_take_up import cell_rate
from microcosm.build.transport.receipt_contract import receipt_draw_key
from microcosm.build.transport.registry import register_transport_population_kernels
from microcosm.build.transport.target_kernels import (
    TARGET_SURFACE_TYPE,
    decode_target_surface,
    encode_target_surface,
    parse_reference_document,
)
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.frame.concepts import derive_take_up_draws
from microcosm.frame.transport import derive_transport_seed
from microcosm.graph import KernelRegistry, Owned, Population, compile_graph
from microcosm.graph.canonical import canonical_json
from microcosm.graph.executor import _project_context
from microcosm.graph.kernel import ArtifactValue, NumericScope
from test_support.microcosm_build import be_self_employment_on as self_on
from test_support.microcosm_build.be_jobs_on import (
    activate,
    job_facts,
    turn_jobs_on,
)
from test_support.microcosm_build.be_pay_off import (
    packaged_without_steps,
    pay_off_documents,
    serve,
)
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator
from tools import report_be_jobs as report

T17 = (
    paths_for("microcosm-build").tests
    / "fixtures/be_rsz_t17_daily_wage_2025q1_q4.jsonl.gz"
)
READ = builder.read
JOB_NODES = ["be.jobs.flags", "be.jobs.pool", "be.jobs.choose"]
MAP = "be.earnings.map"

# The cells, written by hand: ONSS's label, our name, the first age and the last.
AGES = [
    ("-20", "15_19", 15, 19),
    ("20-24", "20_24", 20, 24),
    ("25-29", "25_29", 25, 29),
    ("30-34", "30_34", 30, 34),
    ("35-39", "35_39", 35, 39),
    ("40-44", "40_44", 40, 44),
    ("45-49", "45_49", 45, 49),
    ("50-54", "50_54", 50, 54),
    ("55-59", "55_59", 55, 59),
    ("60-64", "60_64", 60, 64),
    ("65-69", "65_69", 65, 69),
    ("70+", "70_plus", 70, 120),
]
SEXES = [("Man-Homme", "male"), ("Vrouw-Femme", "female")]
REGIONS = ["BE1", "BE2", "BE3"]
OLD = ["70_74", "75_79", "80_84", "85_plus"]
DISTRICTS = {
    "BE1": [21],
    "BE2": [11, 12, 13, 23, 24, 31, 32, 33, 34, 35, 36, 37, 38]
    + [41, 42, 43, 44, 45, 46, 71, 72, 73],
    "BE3": [25, 51, 52, 53, 55, 56, 57, 58, 61, 62, 63, 64]
    + [81, 82, 83, 84, 85, 91, 92, 93],
}
ABROAD = [
    "neighbouring_countries",
    "not_locatable",
    "other_european_countries",
    "outside_europe",
]


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------


def _place(fact):
    return fact["dimensions"].get("rsz.residence_district")


def _table_17(fact):
    return "rsz.daily_wage_class" in fact["dimensions"]


def _statbel(fact):
    return "person.sex" in fact["dimensions"]


def _rows(facts):
    return generator.job_references(generator.Inventory(facts))[0]


@pytest.fixture(scope="module")
def compiled():
    """Compile job rows on some facts, through the shared compiler."""

    def run(facts, rows=None):
        rows = activate(_rows(facts)) if rows is None else rows
        labels = {
            generator.WAGE_CONTRACT: "RSZ/ONSS workers by daily-wage class",
            **generator.JOB_LABELS,
        }
        document = {
            "country": "be",
            "schema_version": 2,
            "target_references": rows,
            "hierarchy": generator._hierarchy(rows, labels),
        }
        parsed = parse_reference_document(document, country="be")
        registry = compile_ledger_target_references(facts, parsed, country="be")
        return document, parsed, registry

    return run


def _rates_by_hand(facts):
    """Each cell's rate, from the facts alone: a mean of quarters over residents."""
    names = {label: name for label, name, _, _ in AGES}
    sexes = dict(SEXES)
    employees, residents = Counter(), Counter()
    for fact in facts:
        read = fact["dimensions"]
        if "rsz.residence_region" in read:
            cell = (
                read["rsz.residence_region"],
                sexes[read["rsz.sex"]],
                names[read["rsz.age_class"]],
            )
            employees[*cell, fact["period"]["value"]] += fact["value"]
        elif _statbel(fact):
            band = read["person.age_band"]
            cell = (
                fact["geography"]["id"],
                read["person.sex"],
                "70_plus" if band in OLD else band,
            )
            residents[cell] += fact["value"]
    return {
        cell: np.mean([employees[*cell, f"2025-Q{quarter}"] for quarter in range(1, 5)])
        / people
        for cell, people in residents.items()
    }


def test_the_packaged_step_is_off():
    references, selection = READ("precal_references"), READ("reference_selection")
    assert builder.jobs_step_released(references, selection) is False
    rows = [
        row
        for row in references["target_references"]
        if row["metadata"]["contract_target_id"] in generator.JOB_LABELS
    ]
    contracts = Counter(row["metadata"]["contract_target_id"] for row in rows)
    assert contracts == {
        generator.JOB_CONTRACT: 288,
        generator.JOB_RESIDENTS_CONTRACT: 72,
    }
    parked = {"requires_job_step_release"}
    assert {row["metadata"]["activation_status"] for row in rows} == parked
    exempt = {
        entry["name"]: entry["activation_status"]
        for entry in selection["resources"]["precal_references"]["exempt"]
    }
    assert {exempt[row["name"]] for row in rows} == parked
    graph = READ("transport_graph")
    assert len(graph["nodes"]) == 61
    assert not any(row["id"].startswith("be.jobs.") for row in graph["nodes"])
    (pay_map,) = (row for row in graph["nodes"] if row["id"] == MAP)
    assert pay_map["kernel"] == "transport.quantile_map@2"
    assert pay_map == json.loads(json.dumps(builder.pay_nodes(True)[0]))
    assert builder.pay_nodes(True, False) == builder.pay_nodes(True)


def test_the_helper_takes_out_the_four_steps_rows_and_nothing_else():
    documents = packaged_without_steps()
    made, packaged = documents["precal_references"], READ("precal_references")
    assert len(packaged["target_references"]) == 596 + 360 + 21 + 545 + 138
    assert made["target_references"] == packaged["target_references"][:596]
    taken = {row["name"] for row in packaged["target_references"][596:]}
    assert len(taken) == 360 + 21 + 545 + 138

    # Put back what a step adds, and the rest is the package's.
    said, job, rate = (
        made["description"],
        *(
            getattr(generator, name)
            for name in ("JOB_SENTENCE", "UNEMPLOYMENT_SENTENCE")
        ),
    )
    assert job not in said and rate not in said
    said = said.replace(generator.IDENTITY_SENTENCE, rate) + job
    said += generator.work_sentence()
    said += f" {generator.PENSION_AIMS} {generator.PENSION_LIMITS}"
    assert said == packaged["description"]
    assert made["allowed_value_operations"] == ["identity", "sum"]
    assert packaged["hierarchy"]["target_labels"] == (
        made["hierarchy"]["target_labels"]
        | generator.JOB_LABELS
        | generator.UNEMPLOYMENT_LABELS
        | generator.SELF_LABELS
        | {
            name: generator.PENSION_STEP_LABELS[name]
            for name in (
                generator.PENSIONERS_CONTRACT,
                generator.PENSION_RESIDENTS_CONTRACT,
            )
        }
    )
    changed = {
        "description",
        "allowed_value_operations",
        "hierarchy",
        "target_references",
    }
    assert {key for key in packaged if made[key] != packaged[key]} == changed

    reads = READ("reference_inventory")
    del reads["self_employment"]
    kept = [entry for entry in reads["resolved_reads"] if entry["name"] not in taken]
    assert len(reads["resolved_reads"]) - len(kept) == len(taken)
    assert documents["reference_inventory"] == reads | {"resolved_reads": kept}
    selection = READ("reference_selection")
    held = selection["resources"]["precal_references"]
    held["exempt"] = [row for row in held["exempt"] if row["name"] not in taken]
    assert documents["reference_selection"] == selection and len(held["exempt"]) == 26
    assert documents["donor_profile"] == READ("donor_profile")


@pytest.mark.parametrize("found", ["nothing", "residents", "all_but_table_6"])
def test_no_facts_means_no_rows(found):
    facts = {
        "nothing": [],
        "residents": [fact for fact in job_facts() if _statbel(fact)],
        "all_but_table_6": [fact for fact in job_facts() if _place(fact) is None],
    }[found]
    assert len(facts) == {"nothing": 0, "residents": 90, "all_but_table_6": 666}[found]
    assert generator.job_references(generator.Inventory(facts)) == ([], {})


def test_the_made_up_facts_have_the_shape_the_step_will_read():
    """And their 72 rates differ enough to show a row that reads the wrong cell."""
    facts = job_facts()
    assert len(facts) == 4_512 + 54 + 36 + 576
    assert sum(_place(fact) in ABROAD for fact in facts) == 4 * 2 * 12 * 4
    for field in ("aggregate_fact_key", "semantic_fact_key"):
        assert len({fact[field] for fact in facts}) == len(facts)
    sets = {
        fact["layout"]["record_set_id"]
        for fact in facts
        if _place(fact) == "nis_21000"
        and fact["dimensions"]["rsz.sex"] == "Man-Homme"
        and fact["dimensions"]["rsz.age_class"] == "20-24"
    }
    # The build brief gives this one, for the first quarter.
    assert "rsz.t6.2025Q1.1c422db5b5705f2b.employed_workers" in sets
    rates = sorted(_rates_by_hand(facts).values())
    assert len(rates) == 72 and rates[0] > 0.05 and rates[-1] < 0.8
    assert np.diff(rates).min() > 0.01


def test_the_rule_makes_360_rows():
    rows, labels = generator.job_references(generator.Inventory(job_facts()))
    assert set(labels) == {
        "rsz_employees_by_residence_region_sex_age",
        "statbel_residents_by_region_sex_job_age",
    }
    cells = [
        (region, sex, age)
        for region in ("be1", "be2", "be3")
        for sex in ("male", "female")
        for _, age, _, _ in AGES
    ]
    employees = [
        f"rsz_employees_by_residence_region_sex_age__{'__'.join(cell)}__2025q{quarter}"
        for cell in cells
        for quarter in (1, 2, 3, 4)
    ]
    residents = [
        f"statbel_residents_by_region_sex_job_age__{'__'.join(cell)}" for cell in cells
    ]
    assert [row["name"] for row in rows] == employees + residents
    assert (len(employees), len(residents)) == (288, 72)

    members = Counter()
    for row in rows:
        selector, metadata = row["ledger_selector"], row["metadata"]
        read = selector["dimension_values"]
        counts = [len(value) for value in read.values() if isinstance(value, list)]
        if counts:
            assert row["value_operation"] == "sum"
            assert counts == [row["expected_member_count"]]
            assert "aggregate_fact_key" not in selector
        else:
            assert "value_operation" not in row and "expected_member_count" not in row
            assert selector["aggregate_fact_key"]
        members[metadata["precal_use"], counts[0] if counts else 1] += 1
        assert (row["entity"], row["measure"], row["family"]) == (
            *("person", "people"),
            "employee_rates",
        )
        assert row["period_match_policy"] == "exact"
        assert metadata["activation_status"] == "requires_job_step_release"
        assert metadata["method_card_status"] == "pending_session_decision"
        assert metadata["method_card_row"] == "BE-MC3"
        assert metadata["parking_reason"] == row["notes"] == generator.JOB_REASON
        added = {"precal_use", "ageing", "source_snapshot", "parking_reason"}
        assert set(metadata) - added == {
            *("contract_target_id", "activation_status", "criticality"),
            *("measure_kind", "publisher", "target_role", "reference_set"),
            *("method_card_row", "method_card_status"),
        } | (
            {"geography_vintage", "geography_vintage_authority"}
            if metadata["publisher"] == "Statbel"
            else set()
        )
        if row["name"] in employees:
            quarter = f"2025-Q{row['name'][-1]}"
            assert row["category_id"] == "onss.employment"
            assert row["period"] == selector["period_value"] == quarter
            assert metadata["ageing"] == f"none: quarter-end stock, {quarter}"
            assert metadata["source_snapshot"] == (
                f"RSZ/ONSS employees living in the region at the end of {quarter}"
            )
            places = read["rsz.residence_district"]
            assert ([places] if isinstance(places, str) else places) == [
                f"nis_{code}000" for code in DISTRICTS[read["rsz.residence_region"]]
            ]
        else:
            assert row["category_id"] == "statbel.demography"
            assert row["period"] == 2025
            assert metadata["ageing"] == "none: residents on 1 January 2025"
            assert metadata["source_snapshot"] == (
                "Statbel residents of the region on 1 January 2025"
            )
    assert members == {
        ("job_rate:employees", 1): 96,
        ("job_rate:employees", 22): 96,
        ("job_rate:employees", 20): 96,
        ("job_rate:residents", 1): 66,
        ("job_rate:residents", 4): 6,
    }
    assert 96 + 66 == 162 and 96 + 96 + 6 == 198


def test_the_generator_adds_the_rows_at_the_end():
    packaged = packaged_without_steps()["precal_references"]
    rows, text = packaged["target_references"], packaged["description"]
    labels = packaged["hierarchy"]["target_labels"]
    nothing = generator.Inventory([fact for fact in job_facts() if _statbel(fact)])
    unchanged = generator.add_job_references(rows, labels, text, nothing)
    assert unchanged[0] is rows and unchanged[1] is labels and unchanged[2] is text

    before = deepcopy((rows, labels))
    inventory = generator.Inventory(job_facts())
    added, names, longer = generator.add_job_references(rows, labels, text, inventory)
    assert (rows, labels) == before
    assert added[: len(rows)] == rows and len(rows) == 596
    assert added[len(rows) :] == _rows(job_facts())
    assert names == labels | generator.JOB_LABELS
    assert longer == text + (
        " The job step's 360 rows are RSZ/ONSS employees living in Belgium at the four "
        "quarter ends of 2025, by region, sex and age, and Statbel's residents on 1 "
        "January 2025. be.jobs.choose reads them before calibration, and only when all "
        "are active."
    )

    # Nobody can build the documents without the feed, so read how they are built.
    source = textwrap.dedent(inspect.getsource(generator.build_reference_documents))
    steps = ast.parse(source).body[0].body
    (place,) = (
        index
        for index, step in enumerate(steps)
        if "add_job_references" in ast.unparse(step)
    )
    ((target,), call) = steps[place].targets, steps[place].value
    names = ["precal", "precal_labels", "description['precal']"]
    assert call.func.id == "add_job_references" and not call.keywords
    assert [ast.unparse(item) for item in target.elts] == names
    assert [ast.unparse(item) for item in call.args] == [*names, "inventory"]
    # After the description is made, and before the loop that builds the documents.
    made = [ast.unparse(step).partition(" = ")[0] for step in steps[:place]]
    assert "description" in made
    # Another step may add its own rows in between.
    loop = next(step for step in steps[place:] if isinstance(step, ast.For))
    assert "documents[REFERENCE_FILES[reference_set]]" in ast.unparse(loop)


def test_an_active_row_is_what_the_generator_would_write(monkeypatch):
    """So the tests switch on the rows that a release will hold."""
    switched = activate(_rows(job_facts()))
    monkeypatch.setattr(generator, "JOB_STATUS", "active")
    assert switched == _rows(job_facts())
    assert {row["notes"] for row in switched} == {generator.JOB_NOTE}
    assert not any("parking_reason" in row["metadata"] for row in switched)


def _first(facts, chosen):
    return next(fact for fact in facts if chosen(fact))


def _drop_a_cell(facts):
    facts.remove(_first(facts, lambda fact: _place(fact) == "nis_56000"))


def _repeat_a_cell(facts):
    facts.append(deepcopy(_first(facts, lambda fact: _place(fact) == "nis_56000")))


def _move_a_district(facts):
    fact = _first(facts, lambda fact: _place(fact) == "nis_25000")
    fact["dimensions"]["rsz.residence_region"] = "BE2"


def _place_people_abroad(facts):
    fact = _first(facts, lambda fact: _place(fact) == "outside_europe")
    fact["dimensions"]["rsz.residence_region"] = "BE1"


def _read_the_label_as_a_number(facts):
    for fact in facts:
        if _place(fact) and fact["dimensions"]["rsz.age_class"] == "-20":
            fact["dimensions"]["rsz.age_class"] = -20


def _lose_the_youngest_in_one_quarter(facts):
    for fact in facts:
        if (
            _place(fact)
            and fact["dimensions"]["rsz.age_class"] == "-20"
            and fact["period"]["value"] == "2025-Q3"
        ):
            fact["value"] = 0


def _drop_a_resident_band(facts):
    facts.remove(
        _first(
            facts,
            lambda fact: fact["dimensions"].get("person.age_band") == "80_84",
        )
    )


def _drop_every_young_resident(facts):
    facts[:] = [
        fact
        for fact in facts
        if "15_to_59" not in fact["layout"]["record_set_id"] or not _statbel(fact)
    ]


def _project_a_cell(facts):
    _first(facts, _place)["assertion"] = "source_projection"


def _count_posts(facts):
    _first(facts, _place)["observed_measure"]["source_measure_id"] = "jobs"


def _count_households(facts):
    _first(facts, _statbel)["entity"]["name"] = "household"


def _count_euros(facts):
    _first(facts, _place)["observed_measure"]["unit"] = "eur"


def _average_a_year(facts):
    _first(facts, _place)["period"]["type"] = "calendar_year"


def _count_jobs_not_people(facts):
    _first(facts, _place)["entity"]["name"] = "job"


def _count_another_country(facts):
    """No row reads this place, so only the check of table 6 itself can see it."""
    fact = _first(facts, lambda fact: _place(fact) == "not_locatable")
    fact["geography"]["id"] = "FR"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_drop_a_cell, r"1 missing: .*'nis_56000'.* 0 extra"),
        (_repeat_a_cell, r"0 missing: .* 1 extra: .*'nis_56000'"),
        (_move_a_district, r"'nis_25000'\) must have .*'BE3'.* not .*'BE2'"),
        (_place_people_abroad, r"'outside_europe'\) must have the dimensions"),
        # 4 quarters x 2 sexes x 47 places.
        (_read_the_label_as_a_number, r"376 missing: .*'-20'.* 376 extra: .* -20,"),
        (_lose_the_youngest_in_one_quarter, r"In 2025-Q3, .*'Man-Homme', '-20'"),
        (_drop_a_resident_band, r"Expected one source cell .*80_84.* found 0"),
        (_drop_every_young_resident, r"Expected one source cell .*15_19.* found 0"),
        (_project_a_cell, "isn't an observed quarterly count of employees"),
        (_count_posts, "isn't an observed quarterly count of employees"),
        (_count_households, "aren't an observed count of persons"),
        (_count_euros, "isn't an observed quarterly count of employees"),
        (_average_a_year, "isn't an observed quarterly count of employees"),
        (_count_jobs_not_people, "isn't an observed quarterly count of employees"),
        (_count_another_country, "read Belgian facts only; got country 'FR'"),
    ],
)
def test_a_feed_with_a_missing_or_moved_cell_is_refused(change, message):
    facts = job_facts()
    assert len(_rows(facts)) == 360
    change(facts)
    with pytest.raises(ValueError, match=message):
        _rows(facts)


def test_table_17s_unknown_pay_counts_towards_its_total():
    """The places of table 6 hold employees whose pay class nobody knows, too."""
    facts = job_facts()
    counts = {
        (
            fact["period"]["value"],
            fact["dimensions"]["rsz.sex"],
            fact["dimensions"]["rsz.age_class"],
            fact["dimensions"]["rsz.daily_wage_class"],
        ): fact
        for fact in facts
        if _table_17(fact)
    }
    for cell, fact in counts.items():
        if cell[-1] == "<100":
            unknown = counts[*cell[:-1], "Onbekend-Inconnu"]
            fact["value"], unknown["value"] = 5, fact["value"] - 5
    assert _rows(facts) == _rows(job_facts())
    counts["2025-Q2", "Man-Homme", "20-24", "Onbekend-Inconnu"]["value"] += 1
    with pytest.raises(ValueError, match="In 2025-Q2, .*'Man-Homme', '20-24'"):
        _rows(facts)


def test_people_abroad_are_never_counted(compiled):
    facts, more = job_facts(), job_facts()
    added = Counter()
    for fact in more:
        if _place(fact) in ABROAD:
            fact["value"] += 1_000_000
            read = fact["dimensions"]
            added[fact["period"]["value"], read["rsz.sex"], read["rsz.age_class"]] += (
                1_000_000
            )
    with pytest.raises(ValueError, match="less the places of table 6 must be zero"):
        _rows(more)
    for fact in more:
        read = fact["dimensions"]
        if read.get("rsz.daily_wage_class") == "<100":
            fact["value"] += added[
                fact["period"]["value"], read["rsz.sex"], read["rsz.age_class"]
            ]
    values = [
        {spec.name: spec.value for spec in compiled(found)[2].specs}
        for found in (facts, more)
    ]
    assert len(values[0]) == 360 and values[0] == values[1]
    text = json.dumps(_rows(facts))
    assert not any(place in text for place in ABROAD)


def test_each_rate_is_the_mean_of_four_quarters(compiled):
    facts = job_facts()
    rows = compiled(facts)[2].specs
    by_hand = _rates_by_hand(facts)
    cells = builder.job_cells()
    assert [cell["name"] for cell in cells] == [
        f"{region.lower()}__{sex}__{age}"
        for region in REGIONS
        for _, sex in SEXES
        for _, age, _, _ in AGES
    ]
    for cell in cells:
        region, sex, age = cell["name"].split("__")
        expected = by_hand[region.upper(), sex, age]
        assert cell_rate(cell, rows) == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------
# The switch and the guards
# ---------------------------------------------------------------------------


@pytest.fixture
def switched_on(monkeypatch, tmp_path):
    """The served documents. A later change to one counts too."""
    return turn_jobs_on(monkeypatch, tmp_path)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """What the builder makes with the step on, and the documents it read."""
    with pytest.MonkeyPatch.context() as patch:
        changed = turn_jobs_on(patch, tmp_path_factory.mktemp("on"))
        return changed, builder.documents()


@pytest.fixture
def graph(made):
    """A copy of the graph with the step on, as a file would hold it."""
    return json.loads(json.dumps(made[1]["transport_graph.json"]))


def _node(graph, name):
    (row,) = (row for row in graph["nodes"] if row["id"] == name)
    return row


def _job_rows(documents):
    return documents["precal_references"]["target_references"][-360:]


def _change(name, **fields):
    """Change one employee row's selector, or its dimension values."""

    def apply(rows):
        (row,) = (row for row in rows if row["name"].endswith(name))
        selector = row["ledger_selector"]
        for field, value in fields.items():
            if field in selector:
                selector[field] = value
            elif field in row:
                row[field] = value
            else:
                selector["dimension_values"][f"rsz.{field}"] = value

    return apply


FLEMISH = [f"nis_{code}000" for code in DISTRICTS["BE2"]]
Q1 = "be2__male__20_24__2025q1"


@pytest.mark.parametrize(
    ("name", "change", "field"),
    [
        (Q1, {"source_concept": "rsz.jobs"}, "source_concept"),
        (Q1, {"source_measure_id": "jobs"}, "source_measure_id"),
        (Q1, {"source_name": "rsz_employment_daily_wage_class"}, "source_name"),
        (Q1, {"entity_name": "job"}, "entity_name"),
        (Q1, {"sex": "Vrouw-Femme"}, "dimension_values"),
        (Q1, {"residence_region": "BE3"}, "dimension_values"),
        (Q1, {"age_class": "25-29"}, "dimension_values"),
        (Q1, {"period_value": "2025-Q2"}, "period_value"),
        (Q1, {"residence_district": FLEMISH[:-1]}, "dimension_values"),
        (Q1, {"residence_district": [*FLEMISH, "nis_25000"]}, "dimension_values"),
        (Q1, {"residence_district": [*FLEMISH[1:], "nis_54000"]}, "dimension_values"),
        (Q1, {"expected_member_count": 21}, "expected_member_count"),
        (Q1, {"value_operation": "identity"}, "value_operation"),
        ("be1__female__70_plus__2025q4", {"sex": "Man-Homme"}, "dimension_values"),
        ("job_age__be3__male__20_24", {"geography_id": "BE2"}, "geography_id"),
        ("job_age__be3__male__20_24", {"period_value": 2026}, "period_value"),
        (
            "job_age__be3__male__70_plus",
            {
                "dimension_values": {
                    "person.age_band": OLD[:3],
                    "person.sex": "male",
                }
            },
            "dimension_values",
        ),
    ],
)
def test_each_rate_reads_employees_of_its_own_cell(name, change, field):
    """The kernel sees only that both sides count something."""
    references = {"target_references": activate(_rows(job_facts()))}
    builder.check_job_rows(references)
    _change(name, **change)(references["target_references"])
    with pytest.raises(ValueError, match=f"{name} doesn't read its own.*'{field}'"):
        builder.check_job_rows(references)


@pytest.mark.parametrize("name", [Q1, "job_age__be3__male__20_24"])
def test_a_row_may_not_ask_for_more_than_its_cell(name):
    """A field too many would read fewer facts, and operands would replace them all."""
    for field, wrong in (("label", "ledger_selector"), ("value_operands", None)):
        rows = activate(_rows(job_facts()))
        (row,) = (row for row in rows if row["name"].endswith(name))
        (row[wrong] if wrong else row)[field] = "another"
        with pytest.raises(ValueError, match=f"{name} doesn't read .*'{field}'"):
            builder.check_job_rows({"target_references": rows})


def test_men_and_women_cannot_trade_rows():
    rows = activate(_rows(job_facts()))
    men, women = (
        next(row for row in rows if row["name"].endswith(f"be3__{sex}__40_44__2025q2"))
        for sex in ("male", "female")
    )
    men["ledger_selector"], women["ledger_selector"] = (
        women["ledger_selector"],
        men["ledger_selector"],
    )
    with pytest.raises(ValueError, match="be3__male__40_44__2025q2 doesn't read"):
        builder.check_job_rows({"target_references": rows})


def test_none_of_the_360_rows_may_read_its_neighbours_cell():
    rows = activate(_rows(job_facts()))
    selectors = [row["ledger_selector"] for row in rows]
    for row, own, other in zip(
        rows, selectors, [*selectors[1:], selectors[0]], strict=True
    ):
        row["ledger_selector"] = other
        with pytest.raises(ValueError, match=f"^{row['name']} doesn't read its own"):
            builder.check_job_rows({"target_references": rows})
        row["ledger_selector"] = own
    builder.check_job_rows({"target_references": rows})


def test_every_cell_divides_employees_by_residents():
    cells = builder.job_cells()
    above = [name for cell in cells for name in cell["numerator"]]
    below = [name for cell in cells for name in cell["denominator"]]
    assert (len(set(above)), len(set(below))) == (288, 72)
    assert all(name.startswith(f"{generator.JOB_CONTRACT}__") for name in above)
    assert all(
        name.startswith(f"{generator.JOB_RESIDENTS_CONTRACT}__") for name in below
    )


def test_the_builder_checks_what_each_row_reads(switched_on):
    builder.documents()
    _change(Q1, source_concept="rsz.jobs")(_job_rows(switched_on))
    with pytest.raises(ValueError, match=f"{Q1} doesn't read its own cell"):
        builder.documents()


def _park(rows, exempt, status="requires_job_step_release", held=True):
    for row in rows:
        row["metadata"]["activation_status"] = status
        if held:
            exempt.append(
                {"name": row["name"], "activation_status": status, "reason": "test"}
            )


def _one_row(rows, exempt):
    del rows[1:]


def _all_but_one(rows, exempt):
    del rows[200]


def _one_twice(rows, exempt):
    rows.append(deepcopy(rows[0]))


def _one_parked(rows, exempt):
    _park(rows[-1:], exempt)


def _one_active(rows, exempt):
    _park(rows[1:], exempt)


def _all_active_one_exempt(rows, exempt):
    _park(rows[:1], exempt, "active")


def _all_active_all_exempt(rows, exempt):
    _park(rows, exempt, "active")


def _parked_but_not_exempt(rows, exempt):
    _park(rows, exempt, held=False)


def _parked_under_two_statuses(rows, exempt):
    _park(rows[1:], exempt)
    _park(rows[:1], exempt, "another_status")


def _one_renamed(rows, exempt):
    rows[5]["name"] += "_v2"


def _one_loses_its_labels(rows, exempt):
    rows[5]["metadata"]["precal_use"] = "job_rate"
    rows[5]["metadata"]["contract_target_id"] = "rsz_employees"


@pytest.mark.parametrize(
    "change",
    [
        _one_row,
        _all_but_one,
        _one_twice,
        _one_parked,
        _one_active,
        _all_active_one_exempt,
        _all_active_all_exempt,
        _parked_but_not_exempt,
        _parked_under_two_statuses,
        _one_renamed,
        _one_loses_its_labels,
    ],
)
def test_some_job_rows_never_release_the_step(change):
    rows, exempt = activate(_rows(job_facts())), []
    references = {"target_references": rows}
    selection = {
        "schema_version": 1,
        "resources": {"precal_references": {"exempt": exempt}},
    }
    assert builder.jobs_step_released(references, selection) is True
    change(rows, exempt)
    with pytest.raises(ValueError, match="360 job rows switch together"):
        builder.jobs_step_released(references, selection)


@pytest.mark.parametrize("label", ["precal_use", "contract_target_id"])
def test_either_label_makes_a_job_row(label):
    """The switch finds a row by its use or by its contract."""
    rows = activate(_rows(job_facts()))
    selection = {"schema_version": 1, "resources": {}}
    for row in rows:
        row["metadata"][label] = "another"
    references = {"target_references": rows}
    assert builder.jobs_step_released(references, selection) is True
    del rows[1:]
    with pytest.raises(ValueError, match="Found 1 rows"):
        builder.jobs_step_released(references, selection)


@pytest.mark.parametrize("status", ["", None])
@pytest.mark.parametrize("parked", [False, True])
def test_a_job_row_without_a_status_is_named(status, parked):
    rows, exempt = activate(_rows(job_facts())), []
    if parked:
        _park(rows, exempt)
    row = rows[7]
    if status is None:
        del row["metadata"]["activation_status"]
    else:
        row["metadata"]["activation_status"] = status
    selection = {
        "schema_version": 1,
        "resources": {"precal_references": {"exempt": exempt}},
    }
    with pytest.raises(ValueError, match="must state activation_status") as error:
        builder.jobs_step_released({"target_references": rows}, selection)
    assert row["name"] in str(error.value)
    assert rows[8]["name"] not in str(error.value)


def test_parked_rows_that_are_all_exempt_keep_the_step_off(switched_on):
    """As the package holds them: the facts arrived before the decision."""
    selection = switched_on["reference_selection"]
    exempt = selection["resources"]["precal_references"]["exempt"]
    references = switched_on["precal_references"]
    assert builder.jobs_step_released(references, selection) is True
    _park(_job_rows(switched_on), exempt)
    assert builder.jobs_step_released(references, selection) is False
    # The donor profile stays as it is, since nothing reads the new columns.
    switched_on["donor_profile"] = READ("donor_profile")
    made = json.loads(json.dumps(builder.documents()["transport_graph.json"]))
    assert made == READ("transport_graph")


def test_the_step_needs_the_job_search_answers(switched_on):
    profile, packaged = switched_on["donor_profile"], READ("donor_profile")
    assert (profile["version"], packaged["version"]) == (4, 2)
    builder.check_job_profile(profile)
    refuses = deepcopy(profile)
    refuses["choices"]["weeks_looking_not_asked"] = "refuse"
    message = "must choose weeks_looking_not_asked: read_zero"
    for wrong in (packaged, refuses):
        with pytest.raises(ValueError, match=message):
            builder.check_job_profile(wrong)
    builder.documents()
    switched_on["donor_profile"] = packaged
    with pytest.raises(ValueError, match=message):
        builder.documents()


def test_the_step_needs_the_pay_step(monkeypatch, tmp_path):
    documents = pay_off_documents()
    rows = documents["precal_references"]["target_references"]
    rows += activate(_rows(job_facts()))
    serve(monkeypatch, tmp_path, documents)
    with pytest.raises(ValueError, match="The job step needs the pay step"):
        builder.documents()


def test_the_graph_holds_the_job_nodes_or_none(graph):
    packaged = READ("transport_graph")
    ids = [row["id"] for row in graph["nodes"]]
    assert len(ids) == 64
    start = ids.index("be.jobs.flags")
    assert ids[start - 1 : start + 4] == [
        "be.central",
        *JOB_NODES,
        "be.targets.prepare",
    ]
    kept = {row["id"]: row for row in packaged["nodes"]}
    assert [name for name in ids if name not in kept] == JOB_NODES
    assert [name for name in ids if name in kept] == list(kept)
    assert [row["id"] for row in graph["nodes"] if kept.get(row["id"], row) != row] == [
        MAP
    ]
    changed = [key for key in graph if graph[key] != packaged[key]]
    assert changed == ["nodes", "pending_outputs"]
    lines = zip(
        [*graph["pending_outputs"][:3], *graph["pending_outputs"][4:]],
        packaged["pending_outputs"],
        strict=True,
    )
    assert [new == old for new, old in lines] == [True, True, False, True]
    assert graph["pending_outputs"][2:4] == [
        "The export leaves out pay, contributions and income tax. Pay is mapped to "
        "RSZ's 2025 pay classes for people with a Belgian job and is zero for everyone "
        "else. Before calibration, one node reads whether pay and self-employment "
        "income are above zero, and no amount.",
        "Employees living in Belgium only: people who work across the border, staff of "
        "international bodies and students with a student contract have no Belgian job "
        "here.",
    ]
    pay_map = _node(graph, MAP)
    assert pay_map["population"] == "be.family_benefits"
    old = kept[MAP]
    assert pay_map == {
        **old,
        "kernel": "transport.quantile_map@3",
        "inputs": [
            {
                "entity": "person",
                "columns": ["employment_income", "has_belgian_job", "belgian_job_draw"],
            }
        ],
        "params": {
            **old["params"],
            "flag_column": "has_belgian_job",
            "fill_column": "belgian_job_draw",
        },
    }
    # Nothing exports what the step writes, and no target or gate reads it.
    written = {
        item["column"] for name in JOB_NODES for item in _node(graph, name)["outputs"]
    }
    assert len(written) == 7
    readers = {
        row["id"]
        for row in graph["nodes"]
        for item in row.get("inputs", ())
        if written.intersection(item["columns"])
    }
    assert readers == {"be.jobs.pool", "be.jobs.choose", MAP}


def _check_nodes(graph, jobs=True):
    builder.check_jobs_nodes(graph, jobs, READ("receipt_contract")["receipts"])


def _missing_node(graph):
    graph["nodes"].remove(_node(graph, "be.jobs.pool"))


def _another_class_order(graph):
    params = _node(graph, "be.jobs.choose")["params"]
    params["assignment"] = params["assignment"].replace("[1,2,3,", "[1,3,2,")


def _another_order_of_nodes(graph):
    rows = graph["nodes"]
    place = rows.index(_node(graph, "be.jobs.pool"))
    rows[place], rows[place + 1] = rows[place + 1], rows[place]


def _an_extra_node(graph):
    graph["nodes"].append(EXTRA)


EXTRA = builder.node(
    "jobs.extra",
    "transport.group_columns@1",
    population="be.central",
    inputs=[builder.slice_("person", ("age",))],
    outputs=[],
)


@pytest.mark.parametrize(
    "change",
    [
        _missing_node,
        _another_class_order,
        _another_order_of_nodes,
        _an_extra_node,
    ],
)
def test_the_job_nodes_are_exactly_the_steps_own(graph, change):
    _check_nodes(graph)
    change(graph)
    with pytest.raises(ValueError, match="must be exactly the step's own"):
        _check_nodes(graph)


@pytest.mark.parametrize(
    "column",
    [
        *("has_us_pay", "has_us_nonfarm_profit", "has_us_farm_profit"),
        *("us_work_class", "has_belgian_job", "belgian_job_class", "belgian_job_draw"),
    ],
)
def test_no_other_node_may_write_what_the_step_writes(graph, column):
    outputs = [builder.owned("person", column, "float64")]
    graph["nodes"].append({**EXTRA, "id": "be.toy.jobs", "outputs": outputs})
    with pytest.raises(ValueError, match="'be.toy.jobs'.*must be exactly the step's"):
        _check_nodes(graph)


def test_no_job_node_runs_while_the_step_is_off(graph):
    packaged = READ("transport_graph")
    _check_nodes(packaged, jobs=False)
    for wrong, jobs in ((graph, False), (packaged, True)):
        with pytest.raises(ValueError, match="must be exactly the step's own"):
            _check_nodes(wrong, jobs)
    _an_extra_node(packaged)
    with pytest.raises(ValueError, match=r"are \['be.jobs.extra'\]"):
        _check_nodes(packaged, jobs=False)


def test_the_pay_map_follows_the_same_switch(graph):
    packaged = READ("transport_graph")
    _node(graph, MAP)["kernel"] = "transport.quantile_map@2"
    with pytest.raises(ValueError, match="step is on, the pay map must run .*@3"):
        _check_nodes(graph)
    _node(packaged, MAP)["kernel"] = "transport.quantile_map@3"
    with pytest.raises(ValueError, match="step is off, the pay map must run .*@2"):
        _check_nodes(packaged, jobs=False)


@pytest.mark.parametrize("on", [False, True])
def test_the_builder_checks_the_job_nodes(monkeypatch, tmp_path, on):
    if on:
        turn_jobs_on(monkeypatch, tmp_path)
    calibration = builder.calibration_nodes
    monkeypatch.setattr(
        builder, "calibration_nodes", lambda **on: [*calibration(**on), EXTRA]
    )
    with pytest.raises(ValueError, match="'be.jobs.extra'.*exactly the step's own"):
        builder.documents()


FLAGS = "be.jobs.flags"
OWN = "must be exactly the job step's own node"


def _pool_reads_pay(graph):
    _node(graph, "be.jobs.pool")["inputs"][0]["columns"].append("employment_income")


def _flags_read_interest(graph):
    _node(graph, FLAGS)["inputs"][0]["columns"].append("interest_income")


def _flags_read_less(graph):
    _node(graph, FLAGS)["inputs"][0]["columns"].pop()


def _flags_run_elsewhere(graph):
    _node(graph, FLAGS)["population"] = "be.open"


def _flags_run_after_calibration(graph):
    _node(graph, FLAGS)["population"] = "be.family_benefits"


def _flags_run_another_kernel(graph):
    _node(graph, FLAGS)["kernel"] = "transport.group_columns@1"


def _flags_write_an_amount(graph):
    _node(graph, FLAGS)["outputs"][0]["dtype"] = "float64"


def _second_flags_node(graph):
    graph["nodes"].append({**_node(graph, FLAGS), "id": "be.toy.flags"})


def _flags_after_calibration(graph):
    """Also where every other reader of money may run."""
    graph["nodes"].append(
        {
            **_node(graph, FLAGS),
            "id": "be.toy.flags",
            "population": "be.family_benefits",
        }
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_pool_reads_pay, r"be.jobs.pool reads money column person.employment_income"),
        (_flags_read_interest, OWN),
        (_flags_read_less, OWN),
        (_flags_run_elsewhere, OWN),
        (_flags_run_after_calibration, OWN),
        (_flags_run_another_kernel, OWN),
        (_flags_write_an_amount, OWN),
        (_second_flags_node, "be.toy.flags runs transport.positive_flags@1. Only"),
        (_flags_after_calibration, "be.toy.flags runs transport.positive_flags@1."),
    ],
)
def test_only_the_flags_node_reads_money_before_calibration(graph, change, message):
    rules = READ("geography_assignment"), READ("money_normalization")
    builder.validate_rules(graph, *rules)
    change(graph)
    with pytest.raises(ValueError, match=message):
        builder.validate_rules(graph, *rules)


def test_the_builder_refuses_a_second_flags_node(monkeypatch, switched_on):
    calibration = builder.calibration_nodes
    second = {**builder.job_flags_node(), "id": "be.toy.flags"}
    monkeypatch.setattr(
        builder, "calibration_nodes", lambda **on: [*calibration(**on), second]
    )
    with pytest.raises(ValueError, match="be.toy.flags runs transport.positive_flags"):
        builder.documents()


def test_no_two_draws_share_a_stream(graph, switched_on):
    receipts = READ("receipt_contract")["receipts"]
    streams = [program["program"] for program in receipts["programs"]]
    assert len({*streams, "be:jobs:v0"}) == 5
    assignment = json.loads(_node(graph, "be.jobs.choose")["params"]["assignment"])
    assert assignment["stream"] == "be:jobs:v0"
    builder.check_jobs_nodes(graph, True, receipts)

    message = r"stream of its own. Several use \['be:jobs:v0'\]"
    renamed = deepcopy(receipts)
    renamed["programs"][2]["program"] = "be:jobs:v0"
    with pytest.raises(ValueError, match=message):
        builder.check_jobs_nodes(graph, True, renamed)
    # Without the step, nothing else draws on that name.
    builder.check_jobs_nodes(READ("transport_graph"), False, renamed)
    renamed["programs"][1]["program"] = "be:jobs:v0"
    with pytest.raises(ValueError, match=message):
        builder.check_jobs_nodes(READ("transport_graph"), False, renamed)

    second = deepcopy(_node(graph, "be.jobs.choose"))
    second["id"] = "be.toy.pensions"
    for output in second["outputs"]:
        output["column"] = f"toy_{output['column']}"
    graph["nodes"].append(second)
    with pytest.raises(ValueError, match=message):
        builder.check_jobs_nodes(graph, True, receipts)
    assignment["stream"] = "be:pensions:v0"
    second["params"]["assignment"] = json.dumps(assignment)
    builder.check_jobs_nodes(graph, True, receipts)

    contract = switched_on["receipt_contract"] = READ("receipt_contract")
    builder.documents()
    contract["receipts"]["programs"][0]["program"] = "be:jobs:v0"
    with pytest.raises(ValueError, match=message):
        builder.documents()


# ---------------------------------------------------------------------------
# The composed graph
# ---------------------------------------------------------------------------


def _compose(changed, made):
    """Compose the real spec with these documents, and its shared activation check.

    A document in neither argument is the packaged one.
    """
    spec = load_transport_spec("be")
    documents = {
        **changed,
        **{name.removesuffix(".json"): value for name, value in made.items()},
    }
    programs = READ("receipt_contract")["receipts"]["programs"]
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
    nodes = documents["transport_graph"]["nodes"]
    made = {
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
    }
    bindings = spec["resources"]["axiom_rules_bindings"]["bindings"]
    return compose_transport_graph(
        spec,
        TransportGraphConfig(
            engine_refs={row["id"]: f"test:{row['id']}" for row in bindings},
            create_outputs=tuple(
                Owned(entity, column, dtypes.get(column, "float64"))
                for entity, column in sorted(read - made)
            ),
        ),
    )


@pytest.fixture(scope="module")
def composed(made):
    return _compose(*made)


def _ancestors(compiled, calibration="be.calibrate"):
    ancestors, waiting = set(), [calibration]
    while waiting:
        new = set(compiled.predecessors[waiting.pop()]) - ancestors
        ancestors |= new
        waiting += new
    return ancestors


def test_the_step_composes_before_calibration(composed, graph):
    ancestors = _ancestors(compile_graph(composed))
    assert ancestors.issuperset(JOB_NODES)
    assert ancestors.isdisjoint({MAP, "be.earnings.cents", "be.money.normalize"})
    assert builder.calibration_ancestors(graph) == ancestors | {"be.calibrate"}


@pytest.mark.parametrize(
    "run", list(json.loads(builder.PAY_SCENARIOS.read_text())["runs"])
)
def test_the_seven_pay_runs_still_build(switched_on, run):
    documents = builder.run_documents(run)
    graph = (
        documents.get("transport_graph.json")
        or builder.documents()["transport_graph.json"]
    )
    assert [row["id"] for row in graph["nodes"]][9:12] == JOB_NODES
    assert _node(graph, MAP)["kernel"] == "transport.quantile_map@3"
    # No pay run changes a job row, so be.jobs.choose reads the main run's rates.
    rows = documents["precal_references.json"]["target_references"]
    assert rows[-360:] == _job_rows(switched_on)
    assert builder.jobs_step_released(
        documents["precal_references.json"], switched_on["reference_selection"]
    )


def test_there_are_seven_pay_runs():
    assert len(json.loads(builder.PAY_SCENARIOS.read_text())["runs"]) == 7


@pytest.mark.parametrize("run", ["merged_classes", "random_in_cell"])
def test_each_control_changes_only_the_pool(switched_on, run):
    main = builder.documents()["transport_graph.json"]
    documents = builder.job_run_documents(run)
    assert list(documents) == ["transport_graph.json"]
    control = documents["transport_graph.json"]
    assert [key for key in main if main[key] != control[key]] == ["nodes"]
    pairs = [
        pair
        for pair in zip(main["nodes"], control["nodes"], strict=True)
        if pair[0] != pair[1]
    ]
    ((before, after),) = pairs
    assert before["id"] == after["id"] == "be.jobs.pool"
    before["params"].pop("declaration")
    after["params"].pop("declaration")
    # The same columns go in, whether or not the run uses them.
    assert before == after
    assert len(before["inputs"][0]["columns"]) == 8


def test_a_control_run_needs_the_step_and_a_known_name(monkeypatch, tmp_path):
    for name in ("merged_classes", "random_in_cell", "nope"):
        with pytest.raises(ValueError, match="refused while the job step is off"):
            builder.job_run_documents(name)
    turn_jobs_on(monkeypatch, tmp_path)
    for name in ("nope", "main", "q4_classes"):
        with pytest.raises(ValueError, match=f"Unknown job run '{name}'"):
            builder.job_run_documents(name)
    for name in builder.JOB_RUNS:
        with pytest.raises(ValueError, match="Unknown pay run"):
            builder.run_documents(name)


# ---------------------------------------------------------------------------
# The nodes, run on made-up people
# ---------------------------------------------------------------------------

KERNELS = register_transport_population_kernels(KernelRegistry())


@pytest.fixture(scope="module")
def surface(made, compiled):
    """be.facts.precal's surface: the five pay rows and the 360 job rows.

    The pay classes come from Belgium's own table 17, because the made-up one leaves
    the top classes empty and the map would refuse to fit its tail.
    """
    with gzip.open(T17, "rt", encoding="utf-8") as lines:
        facts = [json.loads(line) for line in lines]
    facts += [fact for fact in job_facts() if not _table_17(fact)]
    uses = {builder.PAY_USE, "job_rate:employees", "job_rate:residents"}
    rows = [
        row
        for row in made[0]["precal_references"]["target_references"]
        if row["metadata"].get("precal_use") in uses
    ]
    assert len(rows) == 365
    document, parsed, registry = compiled(facts, rows)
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


def _run(node, person, weights, surface=None):
    """Run one composed node as the executor would, and add what it writes.

    Each person here is a household of their own, which carries their weight.
    """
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


def _people(**columns):
    """People who say that they work 38 hours a week and nothing else."""
    count = len(columns["age"])
    ids = np.arange(1, count + 1, dtype="int64")
    given = {
        "region_nuts1": "BE2",
        "sex": "female",
        "employment_income": 0.0,
        "nonfarm_self_employment_income": 0.0,
        "farm_self_employment_income": 0.0,
        "usual_weekly_hours": 38.0,
        "labour_force_status": "employed",
        "weeks_looking_for_work": 0,
        "enrolled_full_time": False,
        "take_up_seed": derive_transport_seed(ids, "be:takeup:v0"),
    } | columns
    person = pd.DataFrame({"person_id": ids, "person_household_id": ids, **given})
    return person.astype(
        {
            "age": "int64",
            "weeks_looking_for_work": "int64",
            "enrolled_full_time": "bool",
            "region_nuts1": pd.StringDtype("python"),
            "sex": pd.StringDtype("python"),
            "labour_force_status": pd.StringDtype("python"),
            "employment_income": "float64",
            "nonfarm_self_employment_income": "float64",
            "farm_self_employment_income": "float64",
            "usual_weekly_hours": "float64",
        }
    )


NO_PAY, PAID = 0.0, 30_000.0
#: Main, merged and random code, age, US pay, usual hours, and what else differs.
CLASSES = [
    (1, 1, 1, 15, PAID, 10, {}),
    (1, 1, 9, 40, PAID, 38, {"nonfarm": 500}),
    (1, 1, 1, 70, PAID, 20, {}),
    (2, 1, 1, 40, PAID, 38, {"weeks": 1}),
    (3, 1, 1, 40, PAID, 38, {"status": "unemployed"}),
    (3, 1, 1, 40, PAID, 20, {"status": "not_classified"}),
    (3, 1, 1, 64, PAID, 20, {"status": "retired"}),
    (4, 1, 1, 22, PAID, 15, {"student": True}),
    (4, 1, 1, 40, PAID, 0, {}),
    (5, 5, 1, 40, NO_PAY, 0, {}),
    (6, 6, 1, 40, NO_PAY, 20, {}),
    (6, 6, 1, 40, NO_PAY, 20, {"status": "not_classified"}),
    (6, 6, 1, 40, NO_PAY, 20, {"nonfarm": -500}),
    (7, 7, 1, 40, NO_PAY, 0, {"status": "unemployed"}),
    (8, 8, 1, 64, NO_PAY, 0, {"status": "other_inactive"}),
    (9, 9, 9, 14, PAID, 10, {}),
    (9, 9, 9, 14, NO_PAY, 0, {"status": "other_inactive"}),
    (9, 9, 1, 65, NO_PAY, 0, {"status": "other_inactive"}),
    (9, 9, 1, 70, NO_PAY, 20, {}),
    (9, 9, 1, 40, NO_PAY, 0, {"status": "not_classified"}),
    (9, 9, 1, 40, NO_PAY, 20, {"status": "disabled"}),
    (9, 9, 1, 60, NO_PAY, 0, {"status": "retired"}),
    (9, 9, 1, 60, NO_PAY, 20, {"status": "retired"}),
    (9, 9, 1, 20, NO_PAY, 10, {"student": True}),
    (9, 9, 9, 40, NO_PAY, 20, {"nonfarm": 500}),
    (9, 9, 9, 40, NO_PAY, 20, {"farm": 1, "nonfarm": -500}),
    # These meet two tests of the table, so the order of the tests decides.
    (4, 1, 1, 40, PAID, 0, {"status": "unemployed"}),
    (4, 1, 1, 40, PAID, 0, {"weeks": 30}),
    (4, 1, 9, 22, PAID, 38, {"student": True, "farm": 2_000}),
    (3, 1, 1, 40, PAID, 38, {"status": "unemployed", "weeks": 5}),
    (6, 6, 1, 40, NO_PAY, 20, {"status": "unemployed"}),
    (6, 6, 1, 64, NO_PAY, 20, {"status": "other_inactive"}),
]


@pytest.fixture(scope="module")
def table():
    """The people of the class table."""
    _, _, _, age, pay, hours, others = zip(*CLASSES, strict=True)

    def column(name, usual):
        return [other.get(name, usual) for other in others]

    return _people(
        age=age,
        employment_income=pay,
        usual_weekly_hours=hours,
        nonfarm_self_employment_income=column("nonfarm", 0),
        farm_self_employment_income=column("farm", 0),
        labour_force_status=column("status", "employed"),
        weeks_looking_for_work=column("weeks", 0),
        enrolled_full_time=column("student", False),
    )


def _codes(composed, table, pool):
    person, _ = _run(composed.node("be.jobs.flags"), table, np.ones(len(table)))
    person, _ = _run(pool, person, np.ones(len(table)))
    assert person["us_work_class"].dtype == "int64"
    return person["us_work_class"].tolist()


def test_the_class_of_each_person(composed, table):
    codes = _codes(composed, table, composed.node("be.jobs.pool"))
    assert codes == [row[0] for row in CLASSES]
    assert set(codes) == set(range(1, 10))


def test_each_flag_says_whether_its_own_amount_is_above_zero(composed):
    """A loss, a zero and one cent of each kind of income."""
    person = _people(
        age=[40] * 5,
        employment_income=[0.01, 0, 0, 0, 0],
        nonfarm_self_employment_income=[0, 0.01, 0, -500, 0],
        farm_self_employment_income=[0, 0, 0.01, 0, -500],
    )
    person, _ = _run(composed.node("be.jobs.flags"), person, np.ones(5))
    for name, only in (
        ("has_us_pay", 0),
        ("has_us_nonfarm_profit", 1),
        ("has_us_farm_profit", 2),
    ):
        assert person[name].dtype == "bool"
        assert np.flatnonzero(person[name]).tolist() == [only]


@pytest.mark.parametrize("run", ["merged_classes", "random_in_cell"])
def test_each_control_pool_gives_its_codes(composed, table, switched_on, run):
    control = _compose(
        switched_on,
        builder.job_run_documents(run)
        | {"concept_mapping.json": builder.documents()["concept_mapping.json"]},
    )
    codes = _codes(composed, table, control.node("be.jobs.pool"))
    assert codes == [row[builder.JOB_RUNS.index(run) + 1] for row in CLASSES]


#: A cell's people, over and over. Half of them have US pay.
CROWD = [
    {"pay": 1},
    {"pay": 1, "weeks": 4},
    {"pay": 1, "status": "unemployed"},
    {"pay": 1, "hours": 0},
    {"pay": 1, "nonfarm": 900},
    {"hours": 0},
    {"hours": 25},
    {"hours": 0, "status": "unemployed"},
    {"hours": 0, "status": "other_inactive"},
    {"status": "disabled"},
]


def _crowd(per_cell=200, seed=11):
    """People in all 72 cells and under 15, two copies of each, with uneven weights.

    Nobody past 65 without US pay may be chosen, so there nearly everybody has pay.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for region in REGIONS:
        for _, sex in SEXES:
            for _, _, first, last in [("", "", 0, 14), *AGES]:
                for person in range(per_cell // 2):
                    said = CROWD[person % (len(CROWD) if first < 65 else 4)]
                    rows.append(
                        {
                            "region_nuts1": region,
                            "sex": sex,
                            "age": int(rng.integers(first, min(last, 95) + 1)),
                            "employment_income": said.get("pay", 0)
                            * max(1.0, round(rng.lognormal(10, 1), 2)),
                            "nonfarm_self_employment_income": said.get("nonfarm", 0),
                            "usual_weekly_hours": said.get("hours", 38),
                            "labour_force_status": said.get("status", "employed"),
                            "weeks_looking_for_work": said.get("weeks", 0),
                        }
                    )
    people = pd.DataFrame(rows)
    source = np.repeat(np.arange(len(people)), 2)
    people = people.iloc[source].reset_index(drop=True)
    person = _people(
        **{name: people[name].to_numpy() for name in people},
        take_up_seed=derive_transport_seed(source, "be:takeup:v0"),
    )
    order = rng.permutation(len(person))
    person = person.iloc[order].reset_index(drop=True)
    return person, rng.uniform(1, 2, len(person)), source[order]


def _choose(composed, surface, person, weights):
    """The three nodes before calibration."""
    for name in JOB_NODES:
        person, receipt = _run(composed.node(name), person, weights, surface)
    return person, receipt


def _pay(composed, surface, person, weights):
    return _run(composed.node(MAP), person, weights, surface)[0]


@pytest.fixture(scope="module")
def chosen(composed, surface):
    """The crowd after the whole step, with its weights and the kernel's receipt."""
    person, weights, source = _crowd()
    given = person["employment_income"].to_numpy()
    person, receipt = _choose(composed, surface, person, weights)
    assert (person["employment_income"] == given).all()
    after = _pay(composed, surface, person, weights)
    return after.assign(us_pay=given, source=source), weights, receipt


def test_every_cell_gets_its_number(chosen):
    person, weights, receipt = chosen
    job = person["has_belgian_job"].to_numpy()
    by_hand = _rates_by_hand(job_facts())
    assert len(by_hand) == len(receipt["cells"]) == 72
    for region in REGIONS:
        for _, sex in SEXES:
            for _, age, first, last in AGES:
                cell = (
                    (person["region_nuts1"] == region)
                    & (person["sex"] == sex)
                    & person["age"].between(first, last)
                ).to_numpy()
                assert cell.sum() == 200
                rate, people = by_hand[region, sex, age], weights[cell].sum()
                heaviest = weights[cell].max()
                got = weights[cell & job].sum()
                assert abs(got - rate * people) <= heaviest / 2 + 1e-9
                # Any other cell's rate would miss that limit.
                others = [other for other in by_hand.values() if other != rate]
                assert len(others) == 71
                assert min(abs(other - rate) for other in others) * people > heaviest
    young = person["age"] < 15
    assert young.sum() == 1_200 and not job[young].any()


def test_each_cell_is_filled_in_the_order_of_the_classes(chosen):
    """A class gives people a job only when everybody in the classes before has one."""
    person, _, _ = chosen
    grown = person[person["age"] >= 15]
    band = np.searchsorted([first for _, _, first, _ in AGES], grown["age"], "right")
    last = []
    for _, cell in grown.groupby(["region_nuts1", "sex", band]):
        codes, job = cell["us_work_class"], cell["has_belgian_job"]
        last.append(codes[job].max())
        assert job[codes < last[-1]].all()
    # The 72 cells end in different classes, the last resort among them.
    assert len(last) == 72 and len(set(last)) > 4 and max(last) > 4


def test_the_class_column_is_the_pool_and_zero_for_children(chosen):
    person, _, _ = chosen
    young = person["age"] < 15
    assert (person.loc[young, "belgian_job_class"] == 0).all()
    assert (
        person.loc[~young, "belgian_job_class"] == person.loc[~young, "us_work_class"]
    ).all()
    assert not person.loc[person["us_work_class"] == 9, "has_belgian_job"].any()


def test_a_cell_that_runs_out_stops_and_names_itself(composed, surface):
    person, weights, _ = _crowd()
    cell = (
        (person["region_nuts1"] == "BE3")
        & (person["sex"] == "female")
        & person["age"].between(50, 54)
    )
    few = person.index[cell][:-5]
    person.loc[few, "nonfarm_self_employment_income"] = 500.0
    person.loc[few, "employment_income"] = 0.0
    with pytest.raises(
        ValueError, match="cell 'be3__female__50_54' runs out of people"
    ):
        _choose(composed, surface, person, weights)


def test_pay_follows_the_job(chosen):
    person, _, _ = chosen
    paid = person["employment_income"] > 0
    assert (paid == person["has_belgian_job"]).all()
    assert (person.loc[~paid, "employment_income"] == 0).all()
    # The step takes US pay from some people and gives Belgian pay to others.
    had = person["us_pay"] > 0
    assert (had & ~paid).any() and (paid & ~had).any()


def test_people_without_us_pay_rank_last(chosen):
    person, _, _ = chosen
    codes = person["belgian_job_class"].where(person["has_belgian_job"])
    with_pay = person.loc[codes.between(1, 4), "employment_income"]
    without = person.loc[codes.between(5, 8), "employment_income"]
    assert len(with_pay) > 100 and len(without) > 100
    assert (person.loc[codes.between(1, 4), "us_pay"] >= 1).all()
    assert (person.loc[codes.between(5, 8), "us_pay"] == 0).all()
    assert without.max() <= with_pay.min()


def test_doubling_every_us_dollar_changes_nothing(composed, surface, chosen):
    """Mark F: the same people with a job, and the same euros."""
    person, weights, _ = _crowd()
    amounts = [
        "employment_income",
        "nonfarm_self_employment_income",
        "farm_self_employment_income",
    ]
    doubled = person.assign(**{name: 2 * person[name] for name in amounts})
    assert (doubled["employment_income"] != person["employment_income"]).any()
    after, _ = _choose(composed, surface, doubled, weights)
    after = _pay(composed, surface, after, weights)
    main, _, _ = chosen
    for column in ("has_belgian_job", "belgian_job_class", "employment_income"):
        assert (after[column].to_numpy() == main[column].to_numpy()).all()


def test_both_copies_of_a_person_get_one_number(chosen):
    person, _, _ = chosen
    draws = person.groupby("source")["belgian_job_draw"]
    assert (draws.size() == 2).all() and (draws.nunique() == 1).all()
    assert draws.first().nunique() == len(person) // 2
    assert person["belgian_job_draw"].between(0, 1, inclusive="left").all()
    # The number comes from the surveyed person, the step's own stream and seed 0.
    expected = derive_take_up_draws(
        person["take_up_seed"].to_numpy(), receipt_draw_key("be:jobs:v0", "0")
    )
    assert (person["belgian_job_draw"].to_numpy() == expected).all()


def test_the_report_reads_what_the_kernels_write(composed, surface, chosen):
    """The main run and both controls, with the kernel's own receipt and surface."""
    person, weights, receipt = chosen
    nobody = pd.array([None] * len(person), "Int64")
    more = {
        "partner_person_id": nobody,
        "parent_1_person_id": nobody,
        "parent_2_person_id": nobody,
        report.SELF_EMPLOYED: 0.0,
    }
    controls = {}
    for run in builder.JOB_RUNS:
        crowd, same, _ = _crowd()
        assert (same == weights).all()
        pool = composed.node("be.jobs.pool")
        declaration = builder.job_pool_node(run)["params"]["declaration"]
        crowd, _ = _run(composed.node("be.jobs.flags"), crowd, weights)
        crowd, _ = _run(
            replace(pool, params={**pool.params, "declaration": declaration}),
            crowd,
            weights,
        )
        crowd, _ = _run(composed.node("be.jobs.choose"), crowd, weights, surface)
        controls[run] = _pay(composed, surface, crowd, weights).assign(**more)
    homes = sorted(person["person_household_id"])
    found = report.jobs_report(
        person.assign(**more),
        pd.DataFrame(
            {
                "household_id": homes,
                "source_household_id": [
                    f'[["int","2024"],["int","{home}"]]' for home in homes
                ],
            }
        ),
        starting=weights,
        calibrated=weights,
        rates={
            spec.name: spec.value
            for spec in decode_target_surface(surface.payload).registry.specs
        },
        receipt=receipt,
        controls=controls,
        annual_factor=READ("earnings_bands")["annual_factor"],
        state="off",
        internal=True,
    )
    # Every run keeps the cells and the numbers, so each cell gets its number.
    for marks in found["marks"]["A"]["runs"].values():
        assert marks["verdict"] == "pass" and len(marks["lines"]) == 72
        assert max(line["distance"] for line in marks["lines"]) <= 1
    # The controls choose other people, though.
    jobs = [table["has_belgian_job"].to_numpy() for table in controls.values()]
    main = person["has_belgian_job"].to_numpy()
    assert (jobs[0] != main).any() and (jobs[1] != main).any()
    assert (jobs[0] != jobs[1]).any()
    # The random control takes people whom the main run bars, whatever their US work.
    assert (jobs[1] & (person["us_work_class"] == 9).to_numpy()).any()
    alone = sum(
        next(row["available"] for row in cell["classes"] if row["class"] == 1)
        >= cell["wanted"]
        for cell in receipt["cells"]
    )
    assert 0 < alone < 72 and f"In {alone} of 72 cells" in found["first_class"]
    assert json.loads(json.dumps(found)) == found


# ---------------------------------------------------------------------------
# Two job draws, while the step of main self-employment is on
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_draws(tmp_path_factory):
    """The graph with a first job draw, by the rule for all mothers together.

    ``test_be_mothers.py`` tests the split. The rule stays as long as the graph.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generator, "SPLIT_MOTHERS", False)
        path = tmp_path_factory.mktemp("two")
        self_on.turn_self_employment_on(patch, path, unemployment=False)
        yield builder.documents()["transport_graph.json"]


def test_the_first_draw_and_the_order_of_the_second(two_draws):
    first, second = (
        json.loads(_node(two_draws, name)["params"]["assignment"])
        for name in ("be.jobs.choose_women", "be.jobs.choose")
    )
    assert first["stream"] == "be:jobs:women:v0" and first["mode"] == "ordered"
    assert (first["class_column"], first["barred_class"]) == ("us_work_class", 9)
    assert first["classes"] == list(range(1, 9)) and len(first["cells"]) == 18
    assert first["outputs"] == {
        "flag": "wins_first_job_draw",
        "class": "first_job_draw_class",
    }
    # Only the classes of the second draw change, not its cells, rates or stream.
    assert second == builder.job_assignment() | {
        "class_column": "second_job_draw_class",
        "classes": list(range(1, 10)),
        "barred_class": 10,
    }
    receipts = READ("receipt_contract")["receipts"]
    builder.check_jobs_nodes(two_draws, True, receipts, "who")
    with pytest.raises(ValueError, match="must be exactly the step's own"):
        builder.check_jobs_nodes(two_draws, True, receipts)


def test_first_draw_winners_keep_their_jobs(two_draws):
    made = self_on.country()
    receipts = self_on.who_works(two_draws, made)
    person = made["person"]
    group, order = person["women_household_group"], person["second_job_draw_class"]
    winner, job = person["wins_first_job_draw"], person["has_belgian_job"]
    lone_or_childless = group.isin([1, 2])
    assert winner.any() and job[winner].all()
    builder.check_first_draw_jobs(person)

    # The winners come first, and nobody else of their two groups gets a job.
    assert (order[winner] == 1).all()
    assert (order[lone_or_childless & ~winner] == 10).all()
    assert not job[lone_or_childless & ~winner].any()
    others = ~lone_or_childless
    assert (order[others] == person.loc[others, "us_work_class"] + 1).all()
    assert (order[person["us_work_class"] == 9] == 10).all()
    assert not winner[others].any()

    # Lone mothers are one cell in each region, and childless women one for each age.
    for cell in receipts["be.jobs.choose_women"]["cells"]:
        region, kind, _ = cell["cell"].split("__")
        size = 100 if kind == "lone_mothers" else 20
        assert (cell["people"], cell["got"]) == (size, 0.4 * size)
    # Each cell of the second draw still gets its own number of jobs.
    for cell in receipts["be.jobs.choose"]["cells"]:
        assert abs(cell["got"] - cell["wanted"]) <= 0.5
    women = (person["sex"] == "female") & person["age"].between(25, 29)
    assert women.sum() == 180 and job[women].sum() == 3 * 27
    assert job[women & (group == 3)].sum() == 81 - winner[women].sum()


@pytest.mark.filterwarnings("ignore:overflow encountered")
def test_a_winner_who_loses_the_job_is_refused(two_draws):
    """Too few jobs in a cell for its winners. The kernel says nothing about it."""
    rates = {"be2__female__25_29": 0.1}
    made = self_on.country()
    self_on.who_works(two_draws, made, rates, stop="be.self.pool")
    person = made["person"]
    assert (person["wins_first_job_draw"] & ~person["has_belgian_job"]).any()
    with pytest.raises(ValueError, match="won the first job draw and has no Belgian"):
        builder.check_first_draw_jobs(person)
    with pytest.raises(ValueError, match="non-finite person.main_work_class"):
        self_on.who_works(two_draws, self_on.country(), rates)
