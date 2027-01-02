"""Belgium's draw of main self-employment switched on, in memory only.

The step is off in the package. ``turn_self_employment_on`` starts from the unemployment
step switched on (``be_unemployment_on``), or from the pension step too
(``be_pensions_on``). It lets the generator write the work rows from the made-up feed of
``be_self_employment_facts``, marks them active and serves the documents to the builder.

``country`` makes up households, and ``who_works`` runs the step's nodes on them with
made-up rates. No value here is a published count or comes from a survey.
"""

from __future__ import annotations

import functools
import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

from microcosm.build.transport.ordered_take_up import assign_ordered
from microcosm.frame.transport import derive_transport_seed
from test_support.microcosm_build.be_income_engines import run_node
from test_support.microcosm_build.be_jobs_on import job_facts, turn_jobs_on
from test_support.microcosm_build.be_pensions_on import turn_pensions_on
from test_support.microcosm_build.be_self_employment_facts import self_facts
from test_support.microcosm_build.be_unemployment_on import turn_unemployment_on
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

PARKED = generator.SELF_PARKED
#: The step's nodes, in the graph's order.
FIRST_DRAW = ["be.jobs.family", "be.jobs.choose_women", "be.jobs.order"]
SELF_NODES = ["be.self.pool", "be.self.choose"]
JOB_NODES = ["be.jobs.flags", "be.jobs.pool", *FIRST_DRAW, "be.jobs.choose"]


def _inventory(split):
    return generator.Inventory([*job_facts(), *self_facts(split=split)])


@functools.cache
def _made(split):
    rows, _ = generator.self_employment_references(_inventory(split))
    return json.dumps(rows)


def generated_rows():
    """The rows as the generator writes them: parked, from the made-up feed."""
    return json.loads(_made(generator.SPLIT_MOTHERS))


def _activated(rows, note):
    for row in rows:
        row["metadata"]["activation_status"] = "active"
        # A row that the generator writes active has no reason.
        row["metadata"].pop("parking_reason", None)
        row["notes"] = note
    return rows


def is_work_row(row):
    contract = row["metadata"].get("contract_target_id")
    return (
        contract in generator.SELF_LABELS and contract != generator.SELF_INCOME_CONTRACT
    )


def work_rows():
    """The rows that say who works, active."""
    rows = [row for row in generated_rows() if is_work_row(row)]
    return _activated(rows, generator.SELF_NOTE)


def income_rows():
    """The 14 income rows, active."""
    rows = [row for row in generated_rows() if not is_work_row(row)]
    return _activated(rows, generator.SELF_INCOME_NOTE)


def add_rows(documents, rows):
    """Put rows into served documents, with all that the generator adds for them."""
    references = documents["precal_references"]
    labels = references["hierarchy"]["target_labels"]
    text, operations = references["description"], references["allowed_value_operations"]
    # Rows of the step may be there already, so the text is added once.
    added, labels, longer, operations = generator.add_self_references(
        references["target_references"], labels, text, operations, rows
    )
    references |= {
        "description": text if generator.work_sentence() in text else longer,
        "allowed_value_operations": operations,
        "hierarchy": generator._hierarchy(added, labels),
        "target_references": added,
    }
    inventory = _inventory(generator.SPLIT_MOTHERS)
    documents["reference_inventory"]["resolved_reads"] += [
        generator._resolved_row(inventory, row, "precal") for row in rows
    ]
    return documents


def add_work_rows(documents):
    return add_rows(documents, work_rows())


def park(documents, rows=None):
    """Park the work rows, or the given ones, and exempt each under one status."""
    if rows is None:
        rows = [
            row
            for row in documents["precal_references"]["target_references"]
            if is_work_row(row)
        ]
    resources = documents["reference_selection"]["resources"]
    for row in rows:
        row["metadata"]["activation_status"] = PARKED
        resources["precal_references"]["exempt"].append(
            {"name": row["name"], "activation_status": PARKED, "reason": "test"}
        )
    return documents


def turn_self_employment_on(
    monkeypatch, tmp_path, *, unemployment=True, pensions=False, amounts=False
):
    """Switch the draw on for every document the builder reads, and return them.

    ``pensions`` switches the pension step on as well, and ``amounts`` its tax.
    """
    if pensions:
        documents = turn_pensions_on(
            monkeypatch, tmp_path, amounts, unemployment=unemployment
        )
    elif unemployment:
        documents = turn_unemployment_on(monkeypatch, tmp_path)
    else:
        documents = turn_jobs_on(monkeypatch, tmp_path)
    return add_work_rows(documents)


def turn_income_on(monkeypatch, tmp_path, **options):
    """Serve both sets of active rows and the income bands in memory."""
    documents = turn_self_employment_on(monkeypatch, tmp_path, **options)
    documents[builder.SELF_BANDS_NAME] = generator.self_employment_bands_document()
    return add_rows(documents, income_rows())


#: What people in ``country`` said, over and over. Two in ten have a US profit.
ANSWERS = [
    {"pay": 30_000},
    {"pay": 20_000, "weeks": 4},
    {"pay": 10_000, "status": "unemployed"},
    {"pay": 5_000, "student": True},
    {"nonfarm": 9_000},
    {"nonfarm": -9_000, "farm": 100},
    {"nonfarm": -4_000, "hours": 20},
    {"hours": 25},
    {"hours": 0, "status": "unemployed"},
    {"hours": 0, "status": "disabled"},
]


def tables(homes):
    """Household and person tables. ``homes``: a list of people for each household."""
    text = pd.StringDtype("python")
    usual = {
        "region": "BE2",
        "sex": "female",
        "pay": 0,
        "nonfarm": 0,
        "farm": 0,
        "hours": 38,
        "status": "employed",
        "weeks": 0,
        "student": False,
    }
    rows = [
        {**usual, **person, "home": home}
        for home, people in enumerate(homes, start=1)
        for person in people
    ]
    said = pd.DataFrame(rows)
    ids = np.arange(1, len(said) + 1, dtype="int64")
    homes = said["home"].to_numpy(dtype="int64")
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": homes,
            "person_family_benefit_unit_id": homes,
            "age": said["age"].astype("int64"),
            "sex": said["sex"].astype(text),
            "region_nuts1": said["region"].astype(text),
            "employment_income": said["pay"].astype("float64"),
            "nonfarm_self_employment_income": said["nonfarm"].astype("float64"),
            "farm_self_employment_income": said["farm"].astype("float64"),
            "usual_weekly_hours": said["hours"].astype("float64"),
            "labour_force_status": said["status"].astype(text),
            "weeks_looking_for_work": said["weeks"].astype("int64"),
            "enrolled_full_time": said["student"].astype("bool"),
            "take_up_seed": derive_transport_seed(ids, "be:takeup:v0"),
        }
    )
    numbers = np.unique(homes)
    household = pd.DataFrame(
        {
            "household_id": numbers,
            "source_household_id": pd.array(numbers.astype(str), dtype=text),
        }
    )
    return {"person": person, "household": household}


def country(count=20, *, child_ages=(8,), men_alone=()):
    """In each region: ``count`` homes of each kind, and people of other ages alone.

    For every age band from 25 to 49 there are lone mothers, childless women, and
    couples with a child. The children take the ``child_ages`` in turn. ``men_alone``
    are ages of more men who live alone.
    """
    homes = []
    for region in builder.REGIONS:

        def adult(age, number, sex="female", region=region):
            answer = ANSWERS[number % len(ANSWERS)]
            return {**answer, "region": region, "sex": sex, "age": age}

        idle = {"region": region, "hours": 0, "status": "other_inactive"}
        for _, first, _ in builder.WOMEN_AGES:
            for number in range(count):
                age = first + number % 5
                child = {**idle, "age": child_ages[number % len(child_ages)]}
                homes += [
                    [adult(age, number), child],
                    [adult(age, number)],
                    [adult(age, number), adult(age, number + 3, "male"), child],
                ]
        homes += [
            [adult(age, number, sex)]
            for age in (17, 18, 22, 52, 57, 62, 67)
            for sex in ("male", "female")
            for number in range(count)
        ]
        homes += [
            [adult(age, number, "male")] for age in men_alone for number in range(count)
        ]
    return tables(homes)


def family_country():
    """Ten women per group, age band and region, with every US answer."""
    homes = []
    for region in builder.REGIONS:
        for _, age, _ in builder.WOMEN_AGES:
            for index, answer in enumerate(ANSWERS):
                woman = {**answer, "age": age, "region": region}
                man = {**woman, "sex": "male"}
                young = {"region": region, "age": (0, 2, 5)[index % 3]}
                older = {"region": region, "age": 12}
                school = {"region": region, "age": (6, 11)[index % 2]}
                # Vary family size while keeping the same number of people per answer.
                extra = {0: 1, 8: 2}.get(index, 0)
                homes += [
                    [woman, young, *([] if extra else [older])],
                    [woman, older, older, older],
                    [woman, man, young, *([] if extra == 2 else [older])],
                    [woman, man, older, young, older, *([school] * extra)],
                    [woman, man, school if index in (2, 9) else older, older],
                    [woman],
                ]
        homes += [
            [{**answer, "region": region, "age": age, "sex": sex}]
            for age in (18, 22, 50, 55, 60, 65)
            for sex in ("male", "female")
            for answer in ANSWERS
        ]
    return tables(homes)


#: Made-up rates. A cell that isn't named takes its node's general one. From 65 only
#: people with US pay may get a job. Those cells want fewer, so some are left over.
RATES = {
    "be.jobs.choose_women": 0.4,
    "be.jobs.choose": 0.45,
    "be.self.choose": 0.1,
    **{
        f"{region.lower()}__{sex}__65_69": 0.1
        for region in builder.REGIONS
        for sex in ("male", "female")
    },
}


def run_draw(row, made, rates, weights=None):
    """Run one declared draw through the kernel's own function. Returns its receipt."""
    assignment = json.loads(row["params"]["assignment"])
    general = rates[row["id"]]
    rows = {}
    for cell in assignment["cells"]:
        rate = rates.get(cell["name"], general)
        for side, value in (("numerator", 1_000 * rate), ("denominator", 1_000)):
            for name in cell[side]:
                # Two main-work cells can read the same row.
                if name in rows:
                    assert rows[name].value == value
                rows[name] = SimpleNamespace(
                    name=name,
                    value=value,
                    entity="person",
                    metadata={"ledger_measure_unit": "count"},
                )
    person = made["person"]
    (reads,) = (item["columns"] for item in row["inputs"])
    found, receipt = assign_ordered(
        person[["person_id", *reads]],
        assignment,
        weights=np.ones(len(person)) if weights is None else weights,
        rows=list(rows.values()),
    )
    written = [item["column"] for item in row["outputs"]]
    assert set(found.columns) == {"person_id", *written}
    made["person"] = person.assign(**{name: found[name].to_numpy() for name in written})
    return receipt


def who_works(graph, made, rates=None, weights=None, stop=None):
    """Run the job nodes and the two of main self-employment. Returns the receipts.

    ``stop`` names a node to end before.
    """
    nodes = {row["id"]: row for row in graph["nodes"]}
    rates = {**RATES, **(rates or {})}
    receipts = {}
    for name in [*JOB_NODES, *SELF_NODES]:
        if name == stop:
            break
        row = nodes[name]
        if name == "be.jobs.flags":
            flags = json.loads(row["params"]["flags"])
            made["person"] = made["person"].assign(
                **{flag: made["person"][column] > 0 for flag, column in flags.items()}
            )
        elif row["kernel"] == "takeup.assign_ordered@1":
            receipts[name] = run_draw(row, made, rates, weights)
        else:
            run_node(row, made, {})
    return receipts


def assert_income_disclosure(document):
    """Look for forbidden breakdowns in nested report keys and named lines.

    Marks I, Y and L compare men with women. Each may give one verdict per run, with
    no lines and no parts.
    """

    def one_verdict(mark):
        assert mark is None or isinstance(mark, bool), "a part of Y or L"

    def visit(item, path):
        if isinstance(item, list):
            for row in item:
                visit(row, path)
        elif isinstance(item, dict):
            if isinstance(item.get("name"), str):
                path = (*path, item["name"])
            for key, value in item.items():
                if key in ("Y", "L"):
                    one_verdict(value)
                if key == "I" and isinstance(value, dict) and "runs" in value:
                    assert not any(run["lines"] for run in value["runs"].values())
                here = (*path, str(key))
                words = set(re.findall("[a-z]+", " ".join(here).lower()))
                sex = words & {"sex", "gender", "men", "women", "male", "female"}
                money = words & {
                    "pay",
                    "wage",
                    "wages",
                    "earnings",
                    "income",
                    "contribution",
                    "contributions",
                    "tax",
                    "taxes",
                }
                family = words & {
                    "family",
                    "families",
                    "couple",
                    "couples",
                    "partner",
                    "spouse",
                    "parents",
                    "children",
                }
                order = words & {
                    "order",
                    "rank",
                    "ranks",
                    "ranking",
                    "earnings",
                    "earner",
                    "earners",
                }
                income = words & {
                    "income",
                    "decile",
                    "deciles",
                    "quintile",
                    "quintiles",
                    "percentile",
                    "percentiles",
                }
                changes = words & {
                    "gain",
                    "gains",
                    "winners",
                    "loss",
                    "losses",
                    "losers",
                    "gainers",
                    "loses",
                }
                assert not (sex and money), here
                assert not (income and words & {"household", "households"}), here
                assert not (income and changes), here
                assert not (family and order), here
                if key in ("model", "modelled"):
                    assert value in (None, "withheld"), here
                visit(value, here)

    visit(document, ())
