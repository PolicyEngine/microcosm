"""Parked Belgian family-benefit inputs, to run after pay mapping.

Income uses model year 2025. Wallonia and Flanders use an earlier year.
Benefits and pensions are absent from income.
We cannot see parents living apart or shared custody.
Wallonia treats ages 18 to 20 differently from this enrolment test.
The count is at least one: a student who lives alone is the child who gets the
benefit, and a rule given zero would pay the three-child supplement (218).
The Brussels only-child flag reads one supplement. No bound rule gives those of
articles 8 and 12.
Keep this off until rulespec-be fixes amounts (163, 210, 211, 213, 218).
Keep the German-speaking Community count at one because the pinned rule
pays the large-family supplement for every child (rulespec-be 212).
"""

from microcosm.frame.concept_mapping import UnitRole
from microcosm.graph.canonical import canonical_json
from tools import build_be_transport_graph as graph

UNIT = "family_benefit_unit"
ROLE = f"{UNIT}_role"
BRUSSELS_COUNT = "brussels_family_benefits_social_supplement_beneficiary_child_count"
ONLY_CHILD = (
    "brussels_family_benefits_single_child_without_article_8_9_or_12_supplement"
)


def family_facts_nodes():
    """Read the existing partition, then aggregate and broadcast in unit order."""
    roles = graph.node(
        "family_benefits.roles",
        "transport.unit_attributes@1",
        population=graph.FAMILY_BENEFITS,
        inputs=[
            graph.slice_("person", ("age", "partner_person_id")),
            graph.slice_("household", (graph.SOURCE_HOUSEHOLD_ID_COLUMN,)),
            graph.slice_(UNIT, (graph.UNIT_HEAD, f"{UNIT}_household_id")),
        ],
        outputs=[
            graph.owned("person", ROLE, "string"),
            graph.owned(UNIT, "n_adults", "int64"),
        ],
        params=graph.document("unit_rule", "unit_declarations"),
    )

    pay, farm, other = (key[1] for key in (graph.PAY, graph.FARM, graph.NONFARM))
    child = ["eq", ["column", ROLE], UnitRole.DEPENDENT_CHILD.value]
    age = ["column", "age"]
    # The Belgian education bindings include part-time enrolment.
    absent = ["eq", ["column", "education_enrollment"], "not_enrolled"]
    studying = ["and", ["le", age, 24], ["eq", absent, False]]
    qualifies = ["and", child, ["or", ["le", age, 17], studying]]
    # group_columns has subtraction only. Subtract the negative of each profit.
    earnings = ["column", pay]
    for profit in (farm, other):
        earnings = ["subtract", earnings, ["subtract", 0.0, ["column", profit]]]

    total = ["column", "net_earnings"]
    income = ["broadcast", "annual_income"]
    count = ["broadcast", "counted_children"]
    lone = ["broadcast", "lone_parent"]
    one_adult = ["eq", ["column", "n_adults"], 1]
    has_child = ["gt", ["column", "qualifying_children"], 0]
    at_least_one = ["where", has_child, ["column", "qualifying_children"], 1]
    flanders = "flanders_family_benefits"
    wallonia = "wallonia_family_benefits"
    brussels = "brussels_family_benefits_social_supplement"
    columns = [
        ("person", "adult_earnings", "float64", ["where", child, 0.0, earnings]),
        ("person", "qualifying_child", "bool", qualifies),
        (UNIT, "net_earnings", "float64", ["sum", "adult_earnings"]),
        (UNIT, "annual_income", "float64", ["where", ["gt", total, 0], total, 0.0]),
        (UNIT, "qualifying_children", "int64", ["sum", "qualifying_child"]),
        (UNIT, "counted_children", "int64", at_least_one),
        (UNIT, "lone_parent", "bool", ["and", one_adult, has_child]),
        ("person", f"{flanders}_family_annual_income", "float64", income),
        ("person", f"{flanders}_qualifying_children_in_family_count", "int64", count),
        ("person", f"{wallonia}_household_annual_income", "float64", income),
        (
            "person",
            f"{wallonia}_qualifying_children_in_household_count",
            "int64",
            count,
        ),
        ("person", f"{wallonia}_single_parent", "bool", lone),
        ("person", f"{brussels}_household_annual_income", "float64", income),
        ("person", BRUSSELS_COUNT, "int64", count),
        ("person", f"{brussels}_child_in_single_parent_family", "bool", lone),
    ]
    declaration = {
        "columns": [
            {"entity": entity, "column": name, "expression": expression}
            for entity, name, _, expression in columns
        ]
    }
    facts = graph.node(
        "family_benefits.facts",
        "transport.group_columns@1",
        population=graph.FAMILY_BENEFITS,
        inputs=[
            graph.slice_(
                "person", (ROLE, "age", "education_enrollment", pay, farm, other)
            ),
            graph.slice_(UNIT, ("n_adults",)),
        ],
        outputs=[
            graph.owned(entity, name, dtype) for entity, name, dtype, _ in columns
        ],
        params={"group": UNIT, "declaration": canonical_json(declaration).decode()},
    )
    return [roles, facts]


def brussels_only_child_node(supplement_column):
    """Run after the Brussels social supplement amount is available per person."""
    only = ["eq", ["column", BRUSSELS_COUNT], 1]
    no_supplement = ["eq", ["column", supplement_column], 0]
    return graph.person_columns_node(
        "family_benefits.brussels_only_child",
        (BRUSSELS_COUNT, supplement_column),
        [(ONLY_CHILD, "bool", ["and", only, no_supplement])],
    )
