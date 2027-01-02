"""Belgium's unemployment step: who receives the benefit, decided before calibration.

The package holds the step's 21 rate rows and ONEM's 2025 target parked and exempt.
These tests switch it on in memory, on the facts that ``be_unemployment_on`` makes up.
Every person, weight and count here is made up. The tables are typed by hand.
"""

from __future__ import annotations

import ast
import inspect
import json
import textwrap
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport.compose import (
    TransportGraphConfig,
    _support_roster,
    compose_transport_graph,
    load_transport_spec,
)
from microcosm.build.transport.ordered_take_up import assign_ordered, cell_rate
from microcosm.build.transport.registry import register_transport_population_kernels
from microcosm.build.transport.target_kernels import (
    TARGET_SURFACE_TYPE,
    TARGETS_COMPILE,
    TARGETS_PROBLEM,
    decode_target_surface,
)
from microcosm.calibrate.artifacts import PROBLEM_TYPE, decode_problem
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.frame.transport import derive_transport_seed
from microcosm.graph import (
    ArtifactOutput,
    KernelContext,
    KernelRegistry,
    Node,
    Owned,
    Population,
    compile_graph,
)
from microcosm.graph.canonical import canonical_json
from microcosm.graph.executor import _project_context
from microcosm.graph.kernel import ArtifactValue, NumericScope
from test_support.microcosm_build.be_pay_off import packaged_without_steps, serve
from test_support.microcosm_build.be_self_employment_on import turn_self_employment_on
from test_support.microcosm_build.be_unemployment_on import (
    activate,
    turn_unemployment_on,
    unemployment_facts,
    unemployment_on_documents,
)
from test_support.microcosm_build.transport_graph import write_facts
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

READ = builder.read
POOL, JOBSEEKERS, REST, OTHERS, RECEIVES = NODES = [
    "be.unemployment.pool",
    "be.unemployment.jobseekers",
    "be.unemployment.rest",
    "be.unemployment.others",
    "be.unemployment.receives",
]
SEEKER = "receives_unemployment_benefit_as_jobseeker"
OTHER = "receives_unemployment_benefit_other"
FINAL = "receives_unemployment_benefit"
TARGET = "onem_complete_unemployment_recipients"
KERNELS = register_transport_population_kernels(KernelRegistry())
#: Each cell, its rate, and the number chosen among 100 people of 18 to 64.
RATES = {
    "be1_male": (0.09, 9),
    "be1_female": (0.05, 5),
    "be2_male": (0.06, 6),
    "be2_female": (0.05, 5),
    "be3_male": (0.12, 12),
    "be3_female": (0.06, 6),
}
AREAS = {
    "BE1": ["brussels"],
    "BE2": ["flanders"],
    "BE3": ["wallonia_excl_dg", "german_speaking_community"],
}


# ---------------------------------------------------------------------------
# The step switched on
# ---------------------------------------------------------------------------


@pytest.fixture
def switched_on(monkeypatch, tmp_path):
    """The served documents. A later change to one counts too."""
    return turn_unemployment_on(monkeypatch, tmp_path)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """What the builder makes with the step on, and the documents it read."""
    with pytest.MonkeyPatch.context() as patch:
        changed = turn_unemployment_on(patch, tmp_path_factory.mktemp("on"))
        return changed, builder.documents()


@pytest.fixture
def graph(made):
    """A copy of the graph with the step on, as a file would hold it."""
    return json.loads(json.dumps(made[1]["transport_graph.json"]))


def _node(graph, name):
    (row,) = (row for row in graph["nodes"] if row["id"] == name)
    return row


def _spec(changed, made):
    """The real spec with these documents, and rates for the takeup programs."""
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
    return spec


#: What CREATE writes that isn't a decimal number.
CREATED = {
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


def _compose(changed, made):
    spec = _spec(changed, made)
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
    bindings = spec["resources"]["axiom_rules_bindings"]["bindings"]
    return compose_transport_graph(
        spec,
        TransportGraphConfig(
            engine_refs={row["id"]: f"test:{row['id']}" for row in bindings},
            create_outputs=tuple(
                Owned(entity, column, CREATED.get(column, "float64"))
                for entity, column in sorted(read - written)
            ),
        ),
    )


@pytest.fixture(scope="module")
def composed(made):
    return _compose(*made)


def _context(node, **given):
    return KernelContext(
        node=node,
        params=node.params,
        rng=np.random.default_rng(0),
        **{
            "tables": {},
            "weights": {},
            "strata": pd.Series([], dtype=object, name="stratum"),
            "sources": {},
            "artifacts": {},
            **given,
        },
    )


def _artifact(payload, kind):
    return ArtifactValue(payload, kind, "0" * 64, "1" * 64, NumericScope())


def _compiled(document, rows, path):
    """Some rows of a document through targets.compile@1, on the made-up facts."""
    labels = document["hierarchy"]["target_labels"]
    document = {
        "country": "be",
        "schema_version": 2,
        "target_references": rows,
        "hierarchy": generator._hierarchy(rows, labels),
    }
    text = canonical_json(document)
    node = Node(
        "compile",
        "targets.compile@1",
        population="be.open",
        sources=("facts",),
        params={
            "country": "be",
            "references": text.decode(),
            "references_sha256": sha256(text).hexdigest(),
        },
        artifact_outputs=(ArtifactOutput("surface", TARGET_SURFACE_TYPE),),
    )
    facts = write_facts(path / "facts.jsonl", unemployment_facts())
    result = TARGETS_COMPILE.run(_context(node, sources={"facts": facts}))
    return _artifact(result.artifacts["surface"], TARGET_SURFACE_TYPE)


@pytest.fixture(scope="module")
def surface(made, tmp_path_factory):
    """The part of be.facts.precal's surface that the step reads."""
    document = made[0]["precal_references"]
    rows = document["target_references"][-21:]
    return _compiled(document, rows, tmp_path_factory.mktemp("surface"))


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------


def _generated(facts=None):
    facts = unemployment_facts() if facts is None else facts
    return generator.unemployment_references(generator.Inventory(facts))


def test_the_rates_are_onem_over_statbel(surface):
    specs = decode_target_surface(surface.payload).registry.specs
    assert len(specs) == 21
    cells = builder.unemployment_assignment("jobseekers")["cells"]
    assert [cell["name"] for cell in cells] == list(RATES)
    for cell in cells:
        expected, _ = RATES[cell["name"]]
        assert cell_rate(cell, specs) == pytest.approx(expected, rel=1e-12)
    (others,) = builder.unemployment_assignment("other_payments")["cells"]
    assert others["name"] == "be"
    assert cell_rate(others, specs) == pytest.approx(90 / 16_200, rel=1e-12)


SEARCH = "onem_rva.job_search_status"
SCOPES = {
    "brussels": ("nuts1", "BE1", "NUTS_2024"),
    "flanders": ("nuts1", "BE2", "NUTS_2024"),
    "wallonia_excl_dg": (
        "statistical_scope",
        "onem_rva:wallonia_excluding_german_speaking_community",
        "current",
    ),
    "german_speaking_community": (
        "statistical_scope",
        "ostbelgien:deutschsprachige_gemeinschaft",
        "nis_2025",
    ),
}


def _place(selector):
    return tuple(selector[f"geography_{name}"] for name in ("level", "id", "vintage"))


def test_the_rows_name_the_right_onem_facts():
    rows, labels = _generated()
    names = [
        *(
            f"onem_jobseekers_by_area_sex__{area}__{sex}"
            for area in SCOPES
            for sex in ("male", "female")
        ),
        "onem_other_payments",
        *(
            f"statbel_people_18_64_for_{use}__{region}__{sex}"
            for use in ("jobseekers", "other_payments")
            for region in ("be1", "be2", "be3")
            for sex in ("male", "female")
        ),
    ]
    assert [row["name"] for row in rows] == names and len(names) == 21
    assert set(labels) == {row["metadata"]["contract_target_id"] for row in rows}
    assert len(labels) == 4
    for row in rows:
        metadata = row["metadata"]
        assert metadata["precal_use"] == "unemployment_receipt_rate"
        assert metadata["activation_status"] == "requires_unemployment_step"
        assert metadata["method_card_status"] == "pending_session_decision"
        assert metadata["method_card_row"] == "BE-MC6"
        assert metadata["parking_reason"] == row["notes"]
        assert "fit_tolerance" not in metadata
        assert (row["measure"], row["period"], row["period_match_policy"]) == (
            *("people", 2025),
            "exact",
        )
        assert "filter" not in row
    by_name = {row["name"]: row for row in rows}
    national = ("country", "BE", "current")
    payments = "onem_rva.complete_unemployment.monthly_average_payments"
    for area, place in SCOPES.items():
        for sex in ("male", "female"):
            row = by_name[f"onem_jobseekers_by_area_sex__{area}__{sex}"]
            base = row["ledger_selector"]
            assert row["value_operation"] == "scaled_by_ratio"
            assert _place(base) == place
            assert base["source_concept"] == payments
            assert base["record_set_id"] == (
                f"onem_rva.unemployment_region_status.cy2025.{area}"
            )
            assert base["dimension_values"] == {SEARCH: "jobseeker"}
            assert row["metadata"]["ageing"] == (
                "none: average of the twelve months of 2025"
            )
            own, above, below = row["value_operands"]
            assert own == {"role": "base"}
            table = {
                SEARCH: "jobseeker",
                "onem_rva.admission_basis": "work_sex_household_table",
            }
            for operand, role, part, pins in (
                (above, "numerator", sex, {**table, "person.sex": sex}),
                (below, "denominator", "all", table),
            ):
                assert operand["role"] == role and _place(operand) == national
                assert operand["source_concept"] == payments
                assert operand["dimension_values"] == pins
                assert operand["record_set_id"] == (
                    f"onem_rva.unemployment_sex_household.cy2025.{part}.country"
                )
    others = by_name["onem_other_payments"]
    assert (others["value_operation"], others["expected_member_count"]) == ("sum", 2)
    assert others["ledger_selector"]["record_set_id"] == [
        "onem_rva.unemployment.cy2025.complete_unemployment.parts.country"
    ]
    assert others["ledger_selector"]["dimension_values"] == {
        SEARCH: ["non_jobseeker", "specific_exemption"]
    }
    assert _place(others["ledger_selector"]) == national
    for name in names[9:]:
        row = by_name[name]
        region, sex = name.split("__")[1:]
        (operand,) = row["value_operands"]
        assert row["value_operation"] == "linear_combination"
        assert _place(row["ledger_selector"]) == ("nuts1", region.upper(), "NUTS_2024")
        assert row["ledger_selector"]["record_set_id"] == (
            "statbel.population_structure.cy2025.people.by_nuts1_age_sex"
        )
        assert operand["dimension_values"] == {
            "person.age_band": "18_64",
            "person.sex": sex,
        }


def test_the_rule_never_reads_its_tests():
    """The facts of the marks: other ages, long spells and types of household."""
    rows, _ = _generated()
    read = {
        record_set
        for row in rows
        for selector in (row["ledger_selector"], *row.get("value_operands", ()))
        for record_set in np.atleast_1d(selector.get("record_set_id", []))
    }
    assert len(read) == 4 + 3 + 1 + 1
    for held_out in (
        "under_25",
        "two_years_or_more",
        "age_50_plus",
        "region_household",
    ):
        assert not [name for name in read if held_out in name]
    # The table by sex also counts by household. The rows take its totals.
    assert "household_category" not in json.dumps(rows)


def _is_2025_onem(fact):
    return (
        fact["layout"]["record_set_id"].startswith("onem_rva.")
        and fact["period"]["value"] == 2025
    )


def _needed(facts):
    """The positions of the 2025 facts that the step reads: none may be missing."""

    def reads(fact):
        table, dimensions = fact["layout"]["record_set_id"], fact["dimensions"]
        if "under_25" in table:
            return False
        if "parts" in table:
            return dimensions[SEARCH] != "jobseeker"
        return not dimensions.keys() & {
            "onem_rva.unemployment_status",
            "onem_rva.household_category",
        }

    return [
        place for place, fact in enumerate(facts) if _is_2025_onem(fact) and reads(fact)
    ]


def test_the_generator_makes_nothing_without_the_facts():
    old = generator.Inventory([f for f in unemployment_facts() if not _is_2025_onem(f)])
    assert generator.onem_facts(old) is None
    assert generator.unemployment_references(old) == ([], {})
    # Without 2025's facts the target falls back to 2024's total, parked for good.
    row, label = generator.unemployment_target(old)
    assert row["ledger_selector"]["record_set_id"] == (
        "onem_rva.unemployment.cy2024.complete_unemployment.country"
    )
    assert row["period"] == row["ledger_selector"]["period_value"] == 2024
    assert row["metadata"]["activation_status"] == (
        "requires_ageing_ruling_and_receipt_binding"
    )
    assert label.endswith("2024 monthly average (parked, unaged)")

    # Last year's total is still there, under the same specification id.
    facts = unemployment_facts()
    specs = [fact["layout"]["record_set_spec_id"] for fact in facts]
    assert specs.count("onem_rva.unemployment.complete_unemployment.country.v1") == 2
    assert len(_generated(facts)[0]) == 21
    row, label = generator.unemployment_target(generator.Inventory(facts))
    assert label == "ONEM/RVA complete-unemployment payments, 2025 monthly average"
    assert (row["name"], row["measure"]) == (TARGET, FINAL)
    assert row["period"] == row["ledger_selector"]["period_value"] == 2025
    assert row["ledger_selector"]["record_set_id"] == (
        "onem_rva.unemployment.cy2025.complete_unemployment.country"
    )
    assert row["period_match_policy"] == "exact" and row["family"] == "caseloads"
    metadata = row["metadata"]
    assert metadata["fit_tolerance"] == "0.05"
    assert metadata["measure_kind"] == "receipt_flag"
    assert metadata["activation_status"] == "requires_unemployment_step"
    assert metadata["ageing"] == "none: average of the twelve months of 2025"
    assert row["notes"] == generator.UNEMPLOYMENT_REASON

    needed = _needed(facts)
    # The total, two parts, four areas and three rows of the table by sex.
    assert len(needed) == 1 + 2 + 4 + 3
    for place in needed:
        for make in (generator.unemployment_references, generator.unemployment_target):
            with pytest.raises(ValueError, match="Expected one source cell"):
                make(generator.Inventory(facts[:place] + facts[place + 1 :]))


def test_an_area_with_another_geography_is_refused():
    facts = unemployment_facts()
    (fact,) = (
        fact
        for fact in facts
        if fact["layout"]["record_set_id"].endswith("region_status.cy2025.flanders")
        and fact["dimensions"] == {SEARCH: "jobseeker"}
    )
    fact["geography"]["id"] = "BE1"
    with pytest.raises(ValueError, match="ONEM's area flanders has another geography"):
        _generated(facts)


def test_an_active_row_is_what_the_generator_would_write(monkeypatch):
    """So these tests switch on the rows that a release will hold."""
    inventory = generator.Inventory(unemployment_facts())
    rows = activate(_generated()[0], generator.UNEMPLOYMENT_NOTE)
    target, _ = generator.unemployment_target(inventory)
    activate([target], generator.UNEMPLOYMENT_TARGET_NOTE)
    monkeypatch.setattr(generator, "UNEMPLOYMENT_STATUS", "active")
    assert rows == _generated()[0]
    assert target == generator.unemployment_target(inventory)[0]


def _calls(function, name):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == name
    ]


def test_the_generator_adds_the_rows_at_the_end():
    packaged = packaged_without_steps()["precal_references"]
    rows, labels = packaged["target_references"], packaged["hierarchy"]["target_labels"]
    text, operations = packaged["description"], packaged["allowed_value_operations"]
    given = rows, labels, text, operations
    nothing = generator.Inventory([])
    same = generator.add_unemployment_references(*given, nothing)
    assert all(new is old for new, old in zip(same, given, strict=True))

    before = deepcopy(given)
    inventory = generator.Inventory(unemployment_facts())
    added = generator.add_unemployment_references(*given, inventory)
    assert given == before
    assert added[0] == rows + _generated()[0]
    assert added[1] == labels | _generated()[1] and len(added[1]) == len(labels) + 4
    assert added[2] == text.replace(
        "Identity and sums only; no observation is carried.",
        "No observation is carried. 21 rows give the unemployment step its rates: "
        "ONEM's payments over Statbel's residents.",
    )
    assert added[2] != text
    assert added[3] == ["identity", "sum", "scaled_by_ratio", "linear_combination"]
    once = generator.add_unemployment_references(
        rows, labels, text, added[3], inventory
    )
    assert once[3] == added[3]
    with pytest.raises(ValueError, match="The description must say once"):
        generator.add_unemployment_references(rows, labels, "", operations, inventory)

    # Nobody can build the documents without the feed, so read how they are built.
    build = generator.build_reference_documents
    (call,) = _calls(build, "add_unemployment_references")
    (jobs,) = _calls(build, "add_job_references")
    assert jobs.lineno < call.lineno
    source = inspect.getsource(build)
    assert 'precal, precal_labels, description["precal"], precal_operations = (' in (
        source
    )
    # Once from this step, then into the self-employment step's parts and out again.
    assert source.count("precal_operations") == 4
    (later,) = _calls(build, "add_self_references")
    assert call.lineno < later.lineno
    assert len(_calls(generator.calibration_references, "unemployment_target")) == 1


# ---------------------------------------------------------------------------
# The nodes, run on made-up people
# ---------------------------------------------------------------------------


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
    written = {
        name: values.reindex(person["person_id"]).to_numpy()
        for (_, name), values in result.columns.items()
    }
    return person.assign(**written), result.receipt


def _people(rows, **columns):
    """People of 40 in Flanders without work, a Belgian job or a course, unless said."""
    count = len(rows)
    ids = np.arange(1, count + 1, dtype="int64")
    usual = {
        "region_nuts1": "BE2",
        "sex": "female",
        "age": 40,
        "usual_weekly_hours": 0.0,
        "labour_force_status": "other_inactive",
        "weeks_looking_for_work": 0,
        "enrolled_full_time": False,
        "has_belgian_job": False,
    }
    person = pd.DataFrame([{**usual, **row} for row in rows])
    person = person.astype(
        {
            "age": "int64",
            "weeks_looking_for_work": "int64",
            "usual_weekly_hours": "float64",
            **dict.fromkeys(("enrolled_full_time", "has_belgian_job"), "bool"),
            **dict.fromkeys(
                ("region_nuts1", "sex", "labour_force_status"),
                pd.StringDtype("python"),
            ),
        }
    )
    given = {
        "person_id": ids,
        "person_household_id": ids,
        "take_up_seed": derive_transport_seed(ids, "be:takeup:v0"),
    } | columns
    return person.assign(**given)


STATUSES = [
    "employed",
    "unemployed",
    "disabled",
    "other_inactive",
    "not_classified",
    "retired",
]
#: The people of the pool table, and each one's code.
POOL_TABLE = [
    *(({"age": 40, "labour_force_status": s}, 2) for s in STATUSES[:-1]),
    ({"age": 40, "labour_force_status": "retired"}, 4),
    ({"age": 24, "labour_force_status": "unemployed"}, 3),
    *(
        ({"age": 24, "labour_force_status": s}, 4)
        for s in STATUSES
        if s != "unemployed"
    ),
    ({"age": 17, "labour_force_status": "unemployed"}, 4),
    ({"age": 65, "labour_force_status": "unemployed"}, 4),
    ({"age": 18, "labour_force_status": "unemployed"}, 3),
    ({"age": 25}, 2),
    ({"age": 64}, 2),
    ({"age": 20, "usual_weekly_hours": 20, "labour_force_status": "employed"}, 4),
    ({"age": 40, "usual_weekly_hours": 20, "labour_force_status": "employed"}, 4),
    ({"age": 20, "usual_weekly_hours": 20, "weeks_looking_for_work": 1}, 1),
    ({"age": 40, "usual_weekly_hours": 20, "weeks_looking_for_work": 1}, 1),
]
POOL_TABLE += [
    ({**person, barred: True}, 4)
    for person, code in POOL_TABLE
    if code != 4
    for barred in ("enrolled_full_time", "has_belgian_job")
]


def test_the_pool_table(composed):
    person = _people([row for row, _ in POOL_TABLE])
    person, _ = _run(composed.node(POOL), person, np.ones(len(person)))
    assert person["unemployment_pool_group"].dtype == "int64"
    found = person["unemployment_pool_group"].tolist()
    assert found == [code for _, code in POOL_TABLE]
    assert {code: found.count(code) for code in (1, 2, 3)} == {1: 2, 2: 7, 3: 2}


LOOKED = {"usual_weekly_hours": 30, "weeks_looking_for_work": 10}
NO_WORK = {"usual_weekly_hours": 0}
YOUNG = {"age": 20, "labour_force_status": "unemployed"}
AT_WORK = {"usual_weekly_hours": 38, "labour_force_status": "employed"}


def _country(pool=40, people=100):
    """In each cell ``people`` of 18 to 64, ``pool`` of them in the pool, and more.

    The others work, have a Belgian job or study. Two are 17 or 65.
    """
    kinds = [LOOKED, NO_WORK, YOUNG]
    barred = [
        AT_WORK,
        {**LOOKED, "has_belgian_job": True},
        {**YOUNG, "enrolled_full_time": True},
    ]
    rows = []
    for name in RATES:
        region, sex = name.split("_")
        place = {"region_nuts1": region.upper(), "sex": sex}
        size = pool[name] if isinstance(pool, dict) else pool
        rows += [{**place, **kinds[n % 3]} for n in range(size)]
        rows += [{**place, **barred[n % 3]} for n in range(people - size)]
        rows += [{**place, **LOOKED, "age": age} for age in (17, 65) for _ in "abc"]
    return _people(rows)


def _choose(composed, surface, person, weights, nodes=NODES, changed=None):
    receipts = {}
    for name in nodes:
        node = (changed or {}).get(name) or composed.node(name)
        person, receipts[name] = _run(node, person, weights, surface)
    return person, receipts


def _ages():
    return [
        {"column": "age", "operator": "ge", "value": 18},
        {"column": "age", "operator": "lt", "value": 65},
    ]


def test_a_cell_takes_its_number(composed, surface):
    person = _country()
    weights = np.full(len(person), 10.0)
    person, receipts = _choose(composed, surface, person, weights, NODES[:4])
    inside = person["age"].between(18, 64)
    for name, (_, wanted) in RATES.items():
        region, sex = name.split("_")
        cell = (person["region_nuts1"] == region.upper()) & (person["sex"] == sex)
        assert (cell & inside).sum() == 100
        assert (person.loc[cell & inside, "unemployment_pool_group"] < 4).sum() == 40
        assert person.loc[cell, SEEKER].sum() == wanted
    assert person[OTHER].sum() == 3
    assert not person.loc[~inside, [SEEKER, OTHER]].any().any()
    assert (~inside).sum() == 36
    taken = [row["got"] for row in receipts[JOBSEEKERS]["cells"]]
    assert taken == [10 * wanted for _, wanted in RATES.values()]
    assert receipts[OTHERS]["cells"][0]["wanted"] == pytest.approx(6_000 * 90 / 16_200)

    # Each cell against a table typed by hand.
    first = json.loads(composed.node(JOBSEEKERS).params["assignment"])
    assert first["cells"] == [
        {
            "name": f"{region.lower()}_{sex}",
            "predicates": [
                {"column": "region_nuts1", "operator": "eq", "value": region},
                {"column": "sex", "operator": "eq", "value": sex},
                *_ages(),
            ],
            "numerator": [
                f"onem_jobseekers_by_area_sex__{area}__{sex}" for area in AREAS[region]
            ],
            "denominator": [
                f"statbel_people_18_64_for_jobseekers__{region.lower()}__{sex}"
            ],
        }
        for region in ("BE1", "BE2", "BE3")
        for sex in ("male", "female")
    ]
    second = json.loads(composed.node(OTHERS).params["assignment"])
    assert second["cells"] == [
        {
            "name": "be",
            "predicates": _ages(),
            "numerator": ["onem_other_payments"],
            "denominator": [
                f"statbel_people_18_64_for_other_payments__{region}__{sex}"
                for region in ("be1", "be2", "be3")
                for sex in ("male", "female")
            ],
        }
    ]
    assert (first["mode"], second["mode"]) == ("control", "control")
    assert first["eligible"] == second["eligible"] == _ages()
    with pytest.raises(ValueError, match="Unknown unemployment program 'all'"):
        builder.unemployment_assignment("all")


def _with_assignment(composed, name, change):
    """The composed draw with another declaration."""
    node = composed.node(name)
    assignment = json.loads(node.params["assignment"])
    change(assignment)
    text = canonical_json(assignment)
    params = {
        **node.params,
        "assignment": text.decode(),
        "assignment_sha256": sha256(text).hexdigest(),
    }
    return replace(node, params=params)


def test_the_chance_is_equal(composed, surface):
    """One cell of 12,000 people, half of them in the pool: 20%, 50% and 30%."""
    kinds = [LOOKED] * 2 + [NO_WORK] * 5 + [YOUNG] * 3 + [AT_WORK] * 10
    place = {"region_nuts1": "BE3", "sex": "male"}
    person = _people([{**place, **kinds[n % 20]} for n in range(12_000)])
    weights = np.ones(len(person))

    def shares(changed=None):
        after, _ = _choose(composed, surface, person, weights, NODES[:2], changed)
        codes = after.loc[after[SEEKER], "unemployment_pool_group"]
        assert len(codes) == 1_440
        return codes.value_counts(normalize=True).reindex([1, 2, 3], fill_value=0)

    # Three standard errors of a share among 1,440 people are about 4 points.
    assert np.abs(shares() - [0.2, 0.5, 0.3]).max() < 0.04
    node = _with_assignment(composed, JOBSEEKERS, lambda a: a.update(mode="ordered"))
    assert shares({JOBSEEKERS: node})[1] > 0.8


def test_a_cell_that_runs_short_stops_the_build(composed, surface):
    pool = {name: wanted for name, (_, wanted) in RATES.items()}
    person = _country(pool)
    weights = np.full(len(person), 10.0)
    after, _ = _choose(composed, surface, person, weights, NODES[:2])
    assert after[SEEKER].sum() == 43
    for name in ("be2_female", "be3_male"):
        person = _country({**pool, name: pool[name] - 1})
        with pytest.raises(ValueError, match=f"cell '{name}' runs out of people"):
            _choose(composed, surface, person, weights, NODES[:2])


@pytest.fixture(scope="module")
def tight():
    """A country whose pool holds one person more than each cell needs."""
    person = _country({name: wanted + 1 for name, (_, wanted) in RATES.items()})
    return person, np.full(len(person), 10.0)


def test_nobody_has_two_flags(composed, surface, tight):
    person, _ = _choose(composed, surface, *tight)
    seeker, other, final = (person[name] for name in (SEEKER, OTHER, FINAL))
    assert (seeker.sum(), other.sum()) == (43, 3)
    assert (final == (seeker | other)).all() and final.sum() == 46
    assert not (seeker & other).any()
    assert not (final & person["has_belgian_job"]).any()
    assert (person.loc[seeker, "unemployment_rest_group"] == 4).all()
    # The second draw on the first draw's pool would pay some people twice.
    node = _with_assignment(
        composed,
        OTHERS,
        lambda a: a.update(class_column="unemployment_pool_group"),
    )
    reads = replace(
        node.inputs[0],
        columns=tuple(
            "unemployment_pool_group" if name == "unemployment_rest_group" else name
            for name in node.inputs[0].columns
        ),
    )
    wrong = {OTHERS: replace(node, inputs=(reads,))}
    person, _ = _choose(composed, surface, *tight, changed=wrong)
    assert (person[SEEKER] & person[OTHER]).any()


def _pension_node(id_="toy.pensions"):
    """Everybody of 62 and over receives a legal pension."""
    return builder.person_columns_node(
        id_,
        ("age",),
        [("receives_legal_pension", "bool", ["ge", ["column", "age"], 62])],
        population="be.central",
    )


def test_the_pool_may_not_read_a_pension_that_nobody_writes(monkeypatch, switched_on):
    """test_be_steps_together covers the real pension step beside this one."""
    nodes = builder.unemployment_nodes
    monkeypatch.setattr(
        builder,
        "unemployment_nodes",
        lambda released, **on: nodes(released, **{**on, "pensions": True}),
    )
    with pytest.raises(ValueError, match="differs in .'receives_legal_pension'"):
        builder.documents()


def test_copies_share_their_number(composed, surface):
    """Two copies of everybody. Neither their order nor their ids move a draw."""
    person = _country()
    source = np.repeat(np.arange(len(person)), 2)
    copies = person.iloc[source].reset_index(drop=True)
    ids = np.arange(1, len(copies) + 1, dtype="int64")
    copies = copies.assign(person_id=ids, person_household_id=ids, source=source)
    order = np.random.default_rng(3).permutation(len(copies))
    # The copies of one person trade ids: 1 with 2, 3 with 4, and so on.
    traded = ((ids - 1) ^ 1) + 1
    moved = (
        copies.assign(person_id=traded, person_household_id=traded)
        .iloc[order]
        .reset_index(drop=True)
    )

    def chosen(table):
        weights = np.full(len(table), 5.0)
        after, _ = _choose(composed, surface, table, weights)
        return after.groupby("source")[[SEEKER, OTHER]].sum()

    first = chosen(copies)
    assert first[SEEKER].sum() == 86
    pd.testing.assert_frame_equal(first, chosen(moved))

    specs = decode_target_surface(surface.payload).registry.specs
    draws = []
    for program in ("jobseekers", "other_payments"):
        assignment = builder.unemployment_assignment(program)
        assignment["outputs"]["draw"] = "draw"
        for table in (copies, moved):
            group = np.full(len(table), 2)
            found, _ = assign_ordered(
                table.assign(**{assignment["class_column"]: group}),
                assignment,
                weights=np.ones(len(table)),
                rows=specs,
            )
            by_person = found["draw"].groupby(table["source"].to_numpy())
            assert (by_person.nunique() == 1).all()
            draws.append(by_person.first())
    pd.testing.assert_series_equal(draws[0], draws[1])
    pd.testing.assert_series_equal(draws[2], draws[3])
    # The two draws are on two streams, so a person's numbers differ.
    assert (draws[0] != draws[2]).all()


def test_money_changes_nothing(composed, surface):
    person = _country().assign(
        employment_income=1_000.0,
        interest_income=50.0,
        has_disability=False,
        weeks_unemployed=0,
    )
    weights = np.full(len(person), 10.0)
    other = person.assign(
        employment_income=2_000.0,
        interest_income=100.0,
        has_disability=True,
        weeks_unemployed=26,
    )
    one, two = (_choose(composed, surface, p, weights)[0] for p in (person, other))
    for flag in (SEEKER, OTHER, FINAL):
        assert one[flag].any() and (one[flag] == two[flag]).all()
    read = {
        column
        for name in NODES
        for item in composed.node(name).inputs
        for column in item.columns
    }
    assert not read & {"has_disability", "weeks_unemployed"}
    money = READ("money_normalization")["columns"]
    assert not read & {name for columns in money.values() for name in columns}


def test_the_problem_measures_the_flag(made, composed, surface, tmp_path):
    """The national row's estimate is the weight of the people with the final flag."""
    document = made[0]["target_references"]
    rows = [row for row in document["target_references"] if row["name"] == TARGET]
    compiled = _compiled(document, rows, tmp_path)
    person = _country()
    weights = np.random.default_rng(5).uniform(5, 15, len(person))
    person, _ = _choose(composed, surface, person, weights)
    homes = person["person_household_id"].to_numpy()
    frame = Frame(
        {"person": person, "household": pd.DataFrame({"household_id": homes})},
        EntitySchema(group_entities=("household",)),
        {"household": Weights(weights, WeightKind.DESIGN)},
    )
    entities = ("person", "household")
    node = Node(
        "problem",
        "targets.problem@1",
        population="be.central",
        params={"entities": entities, "weight_entity": "household"},
        artifact_outputs=(ArtifactOutput("problem", PROBLEM_TYPE),),
    )
    result = TARGETS_PROBLEM.run(
        _context(
            node,
            tables={entity: frame.table(entity).copy() for entity in entities},
            weights={"household": frame.weights_for("household")},
            strata=frame.strata.copy(),
            artifacts={"surface": compiled},
        )
    )
    problem = decode_problem(result.artifacts["problem"]).problem
    assert problem.n_targets == 1
    (estimate,) = problem.matrix @ weights
    assert estimate == pytest.approx(weights[person[FINAL]].sum(), rel=1e-12)
    assert np.ravel(problem.target_vector).tolist() == [1_130]


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


def _ancestors(compiled):
    ancestors, waiting = set(), ["be.calibrate"]
    while waiting:
        new = set(compiled.predecessors[waiting.pop()]) - ancestors
        ancestors |= new
        waiting += new
    return ancestors


def test_the_graph_composes_with_the_step_on(composed):
    compiled = compile_graph(composed)
    order = list(compiled.order)
    places = [order.index(name) for name in ["be.jobs.choose", *NODES]]
    assert places == sorted(places)
    assert _ancestors(compiled).issuperset(NODES)


def test_the_step_runs_before_the_fit(graph):
    ids = [row["id"] for row in graph["nodes"]]
    start = ids.index("be.jobs.choose")
    assert ids[start + 1 : start + 7] == [*NODES, "be.targets.prepare"]
    assert builder.calibration_ancestors(graph).issuperset(NODES)
    (person,) = (
        item
        for item in _node(graph, "be.targets.problem")["inputs"]
        if item["entity"] == "person"
    )
    assert person["columns"][-1] == FINAL
    assert not {SEEKER, OTHER} & set(person["columns"])
    line = (
        "Unemployment benefit is a true-or-false column for an average month of 2025. "
        "It has no amount, and the export leaves it out."
    )
    assert graph["pending_outputs"][-1] == line
    assert line not in READ("transport_graph")["pending_outputs"]


def test_the_packaged_graph_is_unchanged():
    made = json.loads(json.dumps(builder.documents()["transport_graph.json"]))
    assert made == READ("transport_graph")
    assert builder.unemployment_nodes(False) == []
    assert not any(row["id"] in NODES for row in made["nodes"])


@pytest.mark.parametrize(
    "run", list(json.loads(builder.PAY_SCENARIOS.read_text())["runs"])
)
def test_pay_runs_still_compose(switched_on, run):
    documents = builder.run_documents(run)
    graph = (
        documents.get("transport_graph.json")
        or builder.documents()["transport_graph.json"]
    )
    assert [row["id"] for row in graph["nodes"] if row["id"] in NODES] == NODES
    main = builder.documents()
    _compose(switched_on, {**main, **documents})


def test_the_support_roster_names_the_flag(made):
    """A gate to expect: the walk goes on from the job flag to US pay and profit."""
    roster = _support_roster(_spec(*made))["columns"]
    (row,) = (row for row in roster if row["column"] == FINAL)
    assert row["class"] == "derived"
    pending = [
        (item["entity"], item["column"])
        for item in row["sources"]
        if item["class"] in ("pending", "uncovered")
    ]
    assert sorted(pending) == [
        ("person", "employment_income"),
        ("person", "farm_self_employment_income"),
        ("person", "nonfarm_self_employment_income"),
    ]


def _swap(graph, first, second):
    rows = graph["nodes"]
    one, two = (rows.index(_node(graph, name)) for name in (first, second))
    rows[one], rows[two] = rows[two], rows[one]


def _reads(graph, name, column):
    _node(graph, name)["inputs"][0]["columns"].append(column)


def _reads_less(graph, name, column):
    _node(graph, name)["inputs"][0]["columns"].remove(column)


def _another_writer(graph, column, population="be.central"):
    graph["nodes"].append(
        builder.node(
            "toy.writer",
            "transport.group_columns@1",
            population=population,
            inputs=[builder.slice_("person", ("age",))],
            outputs=[builder.owned("person", column, "bool")],
        )
    )


EXTRA = builder.node(
    "unemployment.extra",
    "transport.group_columns@1",
    population="be.central",
    inputs=[builder.slice_("person", ("age",))],
    outputs=[],
)

BREAKS = {
    "a node too few": (
        lambda g: g["nodes"].remove(_node(g, REST)),
        "They must be exactly",
    ),
    "a node too many": (lambda g: g["nodes"].append(EXTRA), "They must be exactly"),
    "another order": (lambda g: _swap(g, REST, OTHERS), "They must be exactly"),
    "after calibration": (
        lambda g: _node(g, RECEIVES).update(population="be.family_benefits"),
        "receives must run on be.central, before calibration",
    ),
    "a fit that waits for none": (
        lambda g: (
            _node(g, "be.calibrate").update(base="be.open"),
            _reads_less(g, "be.targets.problem", FINAL),
        ),
        "pool must run on be.central, before calibration",
    ),
    "on the first population": (
        lambda g: _node(g, POOL).update(population="be.open"),
        "pool must run on be.central, before calibration",
    ),
    "a column too many": (
        lambda g: _reads(g, POOL, "has_disability"),
        r"pool must read exactly .* differs in \['has_disability'\]",
    ),
    "money": (
        lambda g: _reads(g, JOBSEEKERS, "employment_income"),
        r"jobseekers must read exactly .* differs in \['employment_income'\]",
    ),
    "a column too few": (
        lambda g: _reads_less(g, POOL, "has_belgian_job"),
        r"differs in \['has_belgian_job'\]",
    ),
    "the first pool twice": (
        lambda g: (
            _reads_less(g, OTHERS, "unemployment_rest_group"),
            _reads(g, OTHERS, "unemployment_pool_group"),
        ),
        "others must read exactly",
    ),
    "a second writer": (
        lambda g: _another_writer(g, FINAL),
        "be.toy.writer writes .*'receives_unemployment_benefit'",
    ),
    "a second writer after the fit": (
        lambda g: _another_writer(g, SEEKER, "be.family_benefits"),
        "be.toy.writer writes",
    ),
    "one node writes another's column": (
        lambda g: _node(g, REST)["outputs"].append(
            builder.owned("person", FINAL, "bool")
        ),
        "be.unemployment.rest writes",
    ),
    "the battery reads the flag": (
        lambda g: _reads(g, "be.gates.terminal", FINAL),
        "be.gates.terminal reads .* only be.targets.problem may",
    ),
    "the export reads the flag": (
        lambda g: _reads(g, "be.export.prepare", FINAL),
        "be.export.prepare reads",
    ),
    "a pension that the pool ignores": (
        lambda g: g["nodes"].insert(g["nodes"].index(_node(g, POOL)), _pension_node()),
        r"differs in \['receives_legal_pension'\]",
    ),
    "a pension after the pool": (
        lambda g: (
            _reads(g, POOL, "receives_legal_pension"),
            g["nodes"].append(_pension_node()),
        ),
        r"pool must run after \['be.toy.pensions'\]",
    ),
}


@pytest.mark.parametrize("name", BREAKS)
def test_the_graph_holds_the_five_nodes_or_none(graph, name):
    change, message = BREAKS[name]
    builder.check_unemployment_nodes(graph, True)
    change(graph)
    with pytest.raises(ValueError, match=message):
        builder.check_unemployment_nodes(graph, True)


def test_the_nodes_follow_the_switch(graph):
    packaged = READ("transport_graph")
    builder.check_unemployment_nodes(packaged, False)
    for wrong, released in ((graph, False), (packaged, True)):
        with pytest.raises(ValueError, match="They must be exactly"):
            builder.check_unemployment_nodes(wrong, released)
    _another_writer(packaged, FINAL)
    with pytest.raises(ValueError, match="be.toy.writer writes"):
        builder.check_unemployment_nodes(packaged, False)


@pytest.mark.parametrize("on", [False, True])
def test_the_builder_checks_the_nodes(monkeypatch, tmp_path, on):
    if on:
        turn_unemployment_on(monkeypatch, tmp_path)
    made = builder.calibration_nodes
    monkeypatch.setattr(
        builder, "calibration_nodes", lambda **options: [*made(**options), EXTRA]
    )
    with pytest.raises(ValueError, match="'be.unemployment.extra'.*must be exactly"):
        builder.documents()


@pytest.mark.parametrize("name", [JOBSEEKERS, OTHERS])
@pytest.mark.parametrize("stream", ["be:jobs:v0", "be:unemployment:%s:v0"])
def test_every_draw_has_its_own_stream(monkeypatch, switched_on, graph, name, stream):
    """check_jobs_nodes compares every draw in the graph, so these two as well."""
    receipts = READ("receipt_contract")["receipts"]
    builder.check_jobs_nodes(graph, True, receipts)
    streams = [
        json.loads(row["params"]["assignment"])["stream"]
        for row in graph["nodes"]
        if row["kernel"] == "takeup.assign_ordered@1"
    ]
    assert streams == [
        "be:jobs:v0",
        "be:unemployment:jobseekers:v0",
        "be:unemployment:other_payments:v0",
    ]
    if "%s" in stream:
        stream %= "other_payments" if name == JOBSEEKERS else "jobseekers"
    declared = builder.unemployment_assignment
    program = "jobseekers" if name == JOBSEEKERS else "other_payments"
    monkeypatch.setattr(
        builder,
        "unemployment_assignment",
        lambda which: (
            declared(which) | ({"stream": stream} if which == program else {})
        ),
    )
    with pytest.raises(ValueError, match=f"Several use .*{stream}"):
        builder.documents()


# ---------------------------------------------------------------------------
# The switch
# ---------------------------------------------------------------------------


def _hold(selection, resource, row):
    exempt = selection["resources"].setdefault(resource, {"exempt": []})["exempt"]
    status = row["metadata"]["activation_status"]
    exempt.append({"name": row["name"], "activation_status": status, "reason": "test"})


def _park(state, rows, resource, *, held=True):
    for row in rows:
        row["metadata"]["activation_status"] = "requires_unemployment_step"
        if held:
            _hold(state.selection, resource, row)


def _park_rates(state, count=21, held=True):
    _park(state, state.rates[:count], "precal_references", held=held)


def _park_target(state, held=True):
    _park(state, [state.target], "target_references", held=held)


def _drop(state, count):
    rows = state.documents["precal_references"]["target_references"]
    del rows[len(rows) - count :]


def _a_state():
    documents = unemployment_on_documents()
    (target,) = (
        row
        for row in documents["target_references"]["target_references"]
        if row["name"] == TARGET
    )
    return SimpleNamespace(
        documents=documents,
        rates=documents["precal_references"]["target_references"][-21:],
        target=target,
        selection=documents["reference_selection"],
    )


def _released(documents):
    return builder.unemployment_step_released(
        *(
            documents[name]
            for name in (
                "precal_references",
                "target_references",
                "reference_selection",
            )
        )
    )


def _all_parked(state):
    _park_rates(state)
    _park_target(state)


def _both(*changes):
    def apply(state):
        for change in changes:
            change(state)

    return apply


SWITCH = "switch together"
MIXES = {
    "20 on": (lambda s: _drop(s, 1), SWITCH),
    "one twice": (
        lambda s: s.documents["precal_references"]["target_references"].append(
            deepcopy(s.rates[0])
        ),
        SWITCH,
    ),
    "one renamed": (lambda s: s.rates[3].update(name="onem_v2"), SWITCH),
    "one parked": (lambda s: _park_rates(s, 1), SWITCH),
    "one parked and not exempt": (lambda s: _park_rates(s, 1, held=False), SWITCH),
    "one exempt": (
        lambda s: _hold(s.selection, "precal_references", s.rates[0]),
        SWITCH,
    ),
    "all parked, none exempt": (
        _both(lambda s: _park_rates(s, held=False), _park_target),
        SWITCH,
    ),
    "all but one parked": (_both(lambda s: _park_rates(s, 20), _park_target), SWITCH),
    "target off": (_park_target, SWITCH),
    "target exempt": (
        lambda s: _hold(s.selection, "target_references", s.target),
        SWITCH,
    ),
    "target of 2024": (lambda s: s.target.update(period=2024), SWITCH),
    "target on, rates off": (_park_rates, SWITCH),
    "target parked and not exempt": (
        _both(_park_rates, lambda s: _park_target(s, held=False)),
        SWITCH,
    ),
    "no target": (
        lambda s: s.documents["target_references"]["target_references"].remove(
            s.target
        ),
        SWITCH,
    ),
    "target on alone": (lambda s: _drop(s, 21), "is active without the unemployment"),
    "a missing status": (
        lambda s: s.rates[2]["metadata"].pop("activation_status"),
        "must state activation_status",
    ),
    "an empty status": (
        lambda s: s.rates[2]["metadata"].update(activation_status=""),
        "must state activation_status",
    ),
    "a target without a status": (
        lambda s: s.target["metadata"].pop("activation_status"),
        f"must state activation_status: .'{TARGET}'",
    ),
    "target of another column": (
        lambda s: s.target.update(measure="people"),
        f"must count {FINAL} without a filter. It counts people",
    ),
    "target with a filter": (
        lambda s: s.target.update(filter="individual_declaration_indicator"),
        f"must count {FINAL} without a filter. .* individual_declaration_indicator",
    ),
    "a row without its use": (
        lambda s: s.rates[2]["metadata"].update(
            precal_use="other", contract_target_id="other"
        ),
        SWITCH,
    ),
}


def test_the_switch_takes_all_or_nothing(monkeypatch, tmp_path):
    packaged = {
        name: READ(name)
        for name in ("precal_references", "target_references", "reference_selection")
    }
    assert _released(packaged) is False
    assert _released(_a_state().documents) is True
    parked = _a_state()
    _all_parked(parked)
    assert _released(parked.documents) is False
    # The rows may arrive parked, before the step is switched on.
    serve(monkeypatch, tmp_path, parked.documents)
    ids = [row["id"] for row in builder.documents()["transport_graph.json"]["nodes"]]
    assert "be.jobs.pool" in ids and not set(NODES) & set(ids)


@pytest.mark.parametrize("name", MIXES)
def test_a_mix_is_neither_on_nor_off(name):
    change, message = MIXES[name]
    state = _a_state()
    change(state)
    with pytest.raises(ValueError, match=message):
        _released(state.documents)


@pytest.mark.parametrize(
    "name",
    [
        *("20 on", "target off", "target on alone"),
        *("target of another column", "target with a filter"),
    ],
)
def test_the_builder_refuses_a_mix(monkeypatch, tmp_path, name):
    change, message = MIXES[name]
    state = _a_state()
    serve(monkeypatch, tmp_path, state.documents)
    builder.documents()
    change(state)
    with pytest.raises(ValueError, match=message):
        builder.documents()


def test_the_step_needs_the_jobs_step(monkeypatch, tmp_path):
    documents = unemployment_on_documents()
    rows = documents["precal_references"]["target_references"]
    kept = [row for row in rows if "job_rate" not in row["metadata"]["precal_use"]]
    assert len(rows) - len(kept) == 360
    documents["precal_references"]["target_references"] = kept
    serve(monkeypatch, tmp_path, documents)
    with pytest.raises(ValueError, match="The unemployment step needs the job step"):
        builder.documents()


def test_the_step_needs_the_job_search_answers(monkeypatch, switched_on):
    """The choice counts, not the profile's version."""
    del switched_on["donor_profile"]["choices"]["weeks_looking_not_asked"]
    # Not even when the jobs step alone would let it pass.
    checked = builder.check_job_profile
    calls = []

    def second_only(profile):
        calls.append(profile)
        if len(calls) == 2:
            checked(profile)

    monkeypatch.setattr(builder, "check_job_profile", second_only)
    with pytest.raises(ValueError, match="weeks_looking_not_asked: read_zero"):
        builder.documents()
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# With the draw of main self-employment
# ---------------------------------------------------------------------------

MAIN_WORK = "self_employed_main_work"


@pytest.fixture(scope="module")
def made_with_main_work(tmp_path_factory):
    """What the builder makes with that draw on too, and the documents it read."""
    with pytest.MonkeyPatch.context() as patch:
        changed = turn_self_employment_on(patch, tmp_path_factory.mktemp("main"))
        return changed, builder.documents()


@pytest.fixture(scope="module")
def composed_with_main_work(made_with_main_work):
    return _compose(*made_with_main_work)


def test_the_draw_of_main_work_runs_before_the_pool(
    graph, composed_with_main_work, made_with_main_work
):
    compiled = compile_graph(composed_with_main_work)
    order = list(compiled.order)
    names = ["be.jobs.choose_women", "be.jobs.order", "be.jobs.choose"]
    names += ["be.self.pool", "be.self.choose", *NODES]
    places = [order.index(name) for name in names]
    assert places == sorted(places)
    assert _ancestors(compiled).issuperset(names)
    # Only the pool changes. Both draws and the union stay as they are.
    other = json.loads(json.dumps(made_with_main_work[1]["transport_graph.json"]))
    for name in NODES[1:]:
        assert _node(graph, name) == _node(other, name)
    assert other["pending_outputs"][-1].startswith(
        "Who is self-employed as main work is a Belgian draw"
    )


def test_the_pool_bars_main_workers(composed_with_main_work):
    pool = composed_with_main_work.node(POOL)
    person = _people([row for row, _ in POOL_TABLE])
    for main, expected in (
        (False, [code for _, code in POOL_TABLE]),
        (True, [4] * len(POOL_TABLE)),
    ):
        after, _ = _run(pool, person.assign(**{MAIN_WORK: main}), np.ones(len(person)))
        assert after["unemployment_pool_group"].tolist() == expected


def test_main_work_bars_both_draws(composed, composed_with_main_work, surface):
    person = _country()
    weights = np.full(len(person), 10.0)
    before, _ = _choose(composed, surface, person, weights)
    # Everybody whom either draw would pay now works for themselves.
    main = before[FINAL].to_numpy()
    assert before[SEEKER].sum() == 43 and before[OTHER].sum() == 3 and main.sum() == 46
    after, receipts = _choose(
        composed_with_main_work, surface, person.assign(**{MAIN_WORK: main}), weights
    )
    assert not (after[FINAL] & main).any()
    # As many people are paid, because the numbers come from ONEM's rates.
    assert (after[SEEKER].sum(), after[OTHER].sum()) == (43, 3)
    # The seventh pool is what the six draws leave of the first pool.
    pool, rest = after["unemployment_pool_group"], after["unemployment_rest_group"]
    assert (pool[main] == 4).all()
    assert (rest == pool.where(~after[SEEKER], 4)).all()
    # Each of the seven draws ends within half of the heaviest person.
    cells = [cell for name in (JOBSEEKERS, OTHERS) for cell in receipts[name]["cells"]]
    assert len(cells) == 7
    assert all(abs(cell["got"] - cell["wanted"]) <= 5 for cell in cells)


def _bars_nobody(graph):
    params = _node(graph, POOL)["params"]
    flag = f'["column","{MAIN_WORK}"]'
    before = params["declaration"]
    params["declaration"] = before.replace(
        f'["eq",{flag},false]', f'["eq",{flag},{flag}]'
    )
    assert params["declaration"] != before


def _the_pool_without_the_draw(graph):
    rows = graph["nodes"]
    rows[rows.index(_node(graph, POOL))] = builder.unemployment_nodes(True)[0]


def _the_draw_after_the_pool(graph):
    rows = graph["nodes"]
    draw = _node(graph, "be.self.choose")
    rows.remove(draw)
    rows.insert(rows.index(_node(graph, POOL)) + 1, draw)


def _no_draw(graph):
    graph["nodes"].remove(_node(graph, "be.self.choose"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_bars_nobody, "must match the step's declarations"),
        (_the_pool_without_the_draw, "differs in .'self_employed_main_work'"),
        (_the_draw_after_the_pool, "must run after the one draw of main self-emp"),
        (_no_draw, r"must run after the one draw .* Found \[\]"),
    ],
)
def test_a_pool_that_misses_main_work_is_refused(made_with_main_work, change, message):
    graph = json.loads(json.dumps(made_with_main_work[1]["transport_graph.json"]))
    builder.check_unemployment_nodes(graph, True, "who")
    change(graph)
    with pytest.raises(ValueError, match=message):
        builder.check_unemployment_nodes(graph, True, "who")


def test_the_pool_reads_main_work_only_with_that_step(graph, made_with_main_work):
    with pytest.raises(ValueError, match="must run after the one draw"):
        builder.check_unemployment_nodes(graph, True, "who")
    other = made_with_main_work[1]["transport_graph.json"]
    with pytest.raises(ValueError, match="differs in .'self_employed_main_work'"):
        builder.check_unemployment_nodes(other, True)
