"""Exercise the parked nodes on invented people and the packaged unit rule."""

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport.column_kernels import (
    GroupColumnsKernel,
    UnitAttributesKernel,
)
from microcosm.build.transport.compose import (
    TransportGraphConfig,
    _node,
    load_transport_spec,
)
from microcosm.frame.unit_construction import MultiUnitRule, build_declared_units
from microcosm.graph import KernelContext, Owned
from tools import be_family_facts as facts
from tools import build_be_transport_graph as graph

UNIT = "family_benefit_unit"
INPUTS = [
    "flanders_family_benefits_family_annual_income",
    "flanders_family_benefits_qualifying_children_in_family_count",
    "wallonia_family_benefits_household_annual_income",
    "wallonia_family_benefits_qualifying_children_in_household_count",
    "wallonia_family_benefits_single_parent",
    "brussels_family_benefits_social_supplement_household_annual_income",
    "brussels_family_benefits_social_supplement_beneficiary_child_count",
    "brussels_family_benefits_social_supplement_child_in_single_parent_family",
    "brussels_family_benefits_single_child_without_article_8_9_or_12_supplement",
]


def _nodes():
    return [*facts.family_facts_nodes(), facts.brussels_only_child_node("social_euros")]


def _run(people, households):
    spec = load_transport_spec("be")
    rule = MultiUnitRule.from_dict(graph.read("unit_declarations"))
    family = build_declared_units(people, households, rule)[UNIT]
    people[f"person_{UNIT}_id"] = family.person_unit
    tables = {"person": people, "household": households, UNIT: family.units}
    structural = {
        "person": ["person_id", "person_household_id", f"person_{UNIT}_id"],
        "household": ["household_id"],
        UNIT: [f"{UNIT}_id"],
    }
    config = TransportGraphConfig({}, (Owned("person", "age", "int64"),))
    kernels = {k.ref: k for k in (UnitAttributesKernel(), GroupColumnsKernel())}
    for row in _nodes():
        node = _node(spec, row, config, {})
        context = KernelContext(
            node=node,
            params=node.params,
            tables={
                item.entity: tables[item.entity][
                    [*structural[item.entity], *item.columns]
                ]
                for item in node.inputs
            },
            weights={},
            strata=pd.Series([], dtype=object, name="stratum"),
            sources={},
            artifacts={},
            rng=np.random.default_rng(0),
        )
        result = kernels[node.kernel].run(context)
        for (entity, name), values in result.columns.items():
            table = tables[entity]
            table[name] = table[f"{entity}_id"].map(values)
    return people.set_index("person_id")[INPUTS].sort_index()


@pytest.mark.parametrize("reverse", [False, True], ids=["original", "reversed"])
def test_family_facts_by_person_id(reverse):
    # One household. The reference couple also takes the unparented youth.
    # A second couple, a young parent and a grandparent have separate units.
    # id, age, partner, parent, enrolled, pay, farm, other profit, social amount
    rows = [
        (1, 41, 2, 10, False, 30000, 500, -700, 0),
        (2, 42, 1, None, False, 0, 0, 0, 0),
        (3, 17, None, 1, False, 5000, 100, 200, 0),
        (4, 20, None, None, True, 0, 0, 0, 0),
        (5, 20, None, 1, False, 6000, 0, 0, 0),
        (6, 34, 7, None, False, 10000, 0, 0, 50),
        (7, 32, 6, None, False, 2000, -3000, 100, 50),
        (8, 24, None, 6, True, 0, 0, 0, 50),
        (9, 20, None, 1, True, 4000, -5000, 0, 0),
        (10, 70, None, None, False, 900, 0, 0, 0),
        (11, 2, None, 9, False, 0, 0, 0, 0),
        (12, 45, None, None, False, 12000, 0, 0, 0),
        (13, 18, None, 12, False, 0, 0, 0, 0),
        # A student who lives alone, in a household of their own.
        (14, 20, None, None, True, 0, 0, 0, 0),
    ]
    people = pd.DataFrame(
        rows[::-1] if reverse else rows,
        columns=[
            "person_id",
            "age",
            "partner_person_id",
            "parent_1_person_id",
            "enrolled",
            "employment_income",
            "farm_self_employment_income",
            "nonfarm_self_employment_income",
            "social_euros",
        ],
    )
    people["education_enrollment"] = np.where(
        people.pop("enrolled"), "tertiary", "not_enrolled"
    )
    people["enrolled_full_time"] = people["person_id"].isin([8, 9])
    people["parent_2_person_id"] = None
    for name in ("partner_person_id", "parent_1_person_id", "parent_2_person_id"):
        people[name] = people[name].astype("Int64")
    people["person_household_id"] = np.where(people["person_id"] == 14, 200, 100)
    households = pd.DataFrame(
        {
            "household_id": [100, 200],
            "reference_person_id": [1, 14],
            graph.SOURCE_HOUSEHOLD_ID_COLUMN: [100, 200],
        }
    )
    actual = _run(people, households)
    expected = {}
    for members, income, count, lone, only in [
        ([1, 2, 3, 4, 5], 29800.0, 2, False, False),
        ([6, 7, 8], 9100.0, 1, False, False),
        ([9, 11], 0.0, 1, True, True),
        # Nobody qualifies as a child here. The count stays one, and nobody is a
        # lone parent.
        ([10], 900.0, 1, False, True),
        ([12, 13], 12000.0, 1, False, True),
        ([14], 0.0, 1, False, True),
    ]:
        for member in members:
            expected[member] = [
                income,
                count,
                income,
                count,
                lone,
                income,
                count,
                lone,
                only,
            ]
    frame = pd.DataFrame.from_dict(expected, orient="index", columns=INPUTS)
    frame.index.name = "person_id"
    pd.testing.assert_frame_equal(actual, frame.sort_index(), check_exact=True)


def test_german_count_stays_defaulted():
    outputs = {item["column"] for row in _nodes() for item in row["outputs"]}
    assert not any(name.startswith("german_speaking_community_") for name in outputs)


def test_family_facts_stay_unwired():
    for path in graph.BE.rglob("*"):
        if path.is_file():
            assert b"be_family_facts" not in path.read_bytes(), path
    packaged = {row["id"] for row in graph.read("transport_graph")["nodes"]}
    assert packaged.isdisjoint(row["id"] for row in _nodes())
    graph.main(["--check"])
