"""Belgium's income comparisons, with roles, labels and overlaps."""

import json
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport.artifact_types import COMPARISON_TYPE
from microcosm.build.transport.target_kernels import TAKEUP_COMPARE
from microcosm.frame import WeightKind, Weights
from microcosm.graph import ArtifactOutput, KernelContext, Node, Slice
from test_support.microcosm_build.be_pay_off import turn_pay_off
from test_support.microcosm_build.be_pensions_on import turn_pensions_on
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import report_be_work_income as report

FACTS = paths_for("microcosm-build").tests / "fixtures/be_work_income_comparators.jsonl"
#: Every compared row but the two RSZ rows, whose facts aren't in the fixture.
COMPARED = {
    "holdout_references": [
        "eurostat_d51a_c1_individual_income_tax",
        "fpb_net_mixed_income",
        "onss_worker_personal_contributions",
    ],
    "diagnostic_references": ["fpb_gross_wages_and_salaries"],
}
PUBLISHED = {
    "eurostat_d51a_c1_individual_income_tax": 75_791_100_000,
    "fpb_net_mixed_income": 39_834_000_000,
    "onss_worker_personal_contributions": 21_567_379_042.37,
    "fpb_gross_wages_and_salaries": 240_536_000_000,
}


READ = builder.read


@pytest.fixture
def switch_on():
    """The packaged pay rows and exemptions, which hold the switch on."""
    references, selection = READ("precal_references"), READ("reference_selection")
    assert builder.pay_step_released(references, selection) is True
    return {"precal_references": references, "reference_selection": selection}


@pytest.fixture
def references():
    """Copies with only the compared rows active."""
    documents = {name: builder.read(name) for name in builder.COMPARISON_NODES}
    for resource, document in documents.items():
        for row in document["target_references"]:
            active = row["name"] in COMPARED[resource]
            row["metadata"]["activation_status"] = "active" if active else "parked"
    return documents


NOTHING_EXEMPT = {"schema_version": 1, "resources": {}}


def _compare(row, person):
    node = Node(
        row["id"],
        row["kernel"],
        population=row["population"],
        sources=("facts",),
        inputs=tuple(Slice(i["entity"], tuple(i["columns"])) for i in row["inputs"]),
        params={
            **row["params"],
            "references_sha256": "a" * 64,
            "entities": tuple(row["params"]["entities"]),
        },
        artifact_outputs=(ArtifactOutput("comparison", COMPARISON_TYPE),),
    )
    result = TAKEUP_COMPARE.run(
        KernelContext(
            node=node,
            tables={
                "person": person,
                "household": pd.DataFrame(
                    {"household_id": [1, 2], "source_household_id": ["a", "b"]}
                ),
            },
            weights={
                "household": Weights(
                    np.array([1_000.0, 2_000.0]), WeightKind.CALIBRATED
                )
            },
            strata=pd.Series(["s"] * 3, name="stratum"),
            params=node.params,
            rng=np.random.default_rng(0),
            sources={"facts": FACTS},
            artifacts={},
        )
    )
    return json.loads(result.artifacts["comparison"])


def test_the_facts_match_their_provenance_and_the_feed():
    provenance = json.loads(
        FACTS.with_name(FACTS.name + ".provenance.json").read_text()
    )
    raw = FACTS.read_bytes()
    assert sha256(raw).hexdigest() == provenance["output_sha256"]
    # Each recorded hash leaves out the line's newline.
    assert [
        (json.loads(line)["aggregate_fact_key"], sha256(line).hexdigest())
        for line in raw.splitlines()
    ] == [(row["aggregate_fact_key"], row["sha256"]) for row in provenance["lines"]]
    # A feed repin fails here until the facts are extracted again.
    feed = READ("chronicle_feed")
    for key in ("facts_sha256", "manifest_sha256"):
        assert provenance["source"][key] == feed[key]


def test_each_role_compares_its_own_rows(references):
    nodes = builder.comparison_nodes(references, NOTHING_EXEMPT)
    assert [row["id"] for row in nodes] == [
        "be.evidence.work_income_holdouts",
        "be.evidence.work_income_diagnostics",
    ]
    documents, people = [], {}
    for row, names in zip(nodes, COMPARED.values(), strict=True):
        person = pd.DataFrame(
            {
                "person_id": [1, 2, 3],
                "person_household_id": [1, 1, 2],
                **{
                    name: [10_000.0, -500.0, 20_000.0]
                    for name in row["inputs"][0]["columns"]
                },
            }
        )
        people.update(person)
        document = _compare(row, person)
        assert {item["name"] for item in document["comparisons"]} == set(names)
        documents.append(document)
    notice, *rows = report.comparison_rows(
        *documents, pd.DataFrame(people), internal=True, state="off"
    )
    assert notice == {"notice": "Internal: not for publication"}
    # 1,000 x (10,000 - 500) + 2,000 x 20,000.
    model = 49_500_000
    for row in rows:
        published = PUBLISHED[row["name"]]
        assert row["published"] == pytest.approx(published, abs=0.01)
        assert row["modelled"] == pytest.approx(model)
        assert row["difference"] == pytest.approx(model - published)
        assert row["ratio"] == pytest.approx(model / published)
        assert row["label"] and row["overlaps"] and row["caveats"]
    assert [row["role"] for row in rows] == ["holdout"] * 3 + ["dependent diagnostic"]
    assert "reuses our inputs" in rows[-1]["label"]
    with pytest.raises(ValueError, match="has no report entry as a holdout"):
        report.comparison_rows(
            documents[1], documents[0], pd.DataFrame(people), state="off"
        )


def test_no_active_row_means_no_node(references):
    for document in references.values():
        for row in document["target_references"]:
            row["metadata"]["activation_status"] = "parked"
    assert builder.comparison_nodes(references, NOTHING_EXEMPT) == []


def test_an_active_exempt_row_is_refused(references):
    selection = builder.read("reference_selection")
    name = "eurostat_d51a_c1_individual_income_tax"
    changed = deepcopy(references)
    (row,) = (
        row
        for row in changed["holdout_references"]["target_references"]
        if row["name"] == name
    )
    assert row["metadata"]["activation_status"] == "active"
    held = selection["resources"]["holdout_references"]["exempt"]
    assert name not in {entry["name"] for entry in held}
    held.append({"name": name, "activation_status": "active", "reason": "test"})
    with pytest.raises(
        ValueError, match="holdout_references rows are active and exempt"
    ):
        builder.comparison_nodes(changed, selection)


def test_a_household_row_is_refused_by_name(references):
    name = "nbb_household_gross_disposable_income"
    for row in references["holdout_references"]["target_references"]:
        if row["name"] == name:
            row["metadata"]["activation_status"] = "active"
    with pytest.raises(ValueError, match=f"must measure a person column.*{name}"):
        builder.comparison_nodes(references, NOTHING_EXEMPT)


@pytest.mark.parametrize("resource", builder.COMPARISON_NODES)
def test_no_compared_row_is_active_while_the_switch_is_off(
    monkeypatch, tmp_path, resource
):
    # The builder reads whatever this dictionary holds.
    off = turn_pay_off(monkeypatch, tmp_path)
    builder.documents()
    row = off[resource]["target_references"][0]
    assert row["metadata"]["activation_status"] != "active"
    row["metadata"]["activation_status"] = "active"
    with pytest.raises(
        ValueError,
        match=f"{resource} rows are active while the pay switch is off.*{row['name']}",
    ):
        builder.documents()


def test_every_compared_row_has_a_report_entry():
    roles = {
        "holdout_references": "holdout",
        "diagnostic_references": "dependent diagnostic",
    }
    names = {
        row["name"]: roles[resource]
        for resource in roles
        for row in builder.read(resource)["target_references"]
        # Five household-account rows stay parked and unreported.
        if row["entity"] == "person"
    }
    assert names == {name: row["role"] for name, row in report.ROWS.items()}


def test_the_tax_row_says_what_it_leaves_out():
    made = {
        "name": "eurostat_d51a_c1_individual_income_tax",
        "measure": report.TAX,
        "comparator": 100.0,
        "model": 40.0,
        "difference": -60.0,
        "ratio": 0.4,
    }
    (row,) = report.comparison_rows(
        {"comparisons": [made]},
        {"comparisons": []},
        pd.DataFrame({report.TAX: [1.0] * 1_000}),
        state="off",
    )
    assert row["label"] == "income tax on work income, each person assessed alone"
    assert row["leaves_out"] == [
        "pensions, unemployment, sickness and other replacement income",
        "couples: the marital quotient and transfers between spouses",
        "children, dependants and disability",
        "movable income, savings, and regional reductions and credits",
        "the refundable credit for own funds",
        "the credit for low activity income of helping spouses, tenured civil servants and people past pension age",
        "the tax increase for self-employed people who pay too little in advance",
        "part-time and part-year work, beyond one average number of paid days",
        "the 108% base of manual workers with a holiday fund, and civil servants' lower rate",
        "the special social security contribution",
        "double holiday pay",
        "self-employed starters, students and helping spouses",
    ]
    assert any("rulespec-be#162" in text for text in row["caveats"])
    texts = json.dumps([report.ROWS, report.TOTALS, report.RUNS])
    assert "belgian income tax" not in texts.lower()


def test_the_tax_row_with_state_pensions_has_its_own_words():
    name, total = "eurostat_d51a_c1_individual_income_tax", report.TOTAL_TAX
    before = deepcopy(report.ROWS)
    (row,) = report.comparison_rows(
        {
            "comparisons": [
                {
                    "name": name,
                    "measure": total,
                    "comparator": 100.0,
                    "model": 60.0,
                    "difference": -40.0,
                    "ratio": 0.6,
                }
            ]
        },
        {"comparisons": []},
        pd.DataFrame({total: [1.0] * 1_000}),
        state="off",
    )
    assert row["label"] == (
        "income tax on work income and state pensions, each person assessed alone"
    )
    assert row["leaves_out"] == [
        "private pensions, unemployment, sickness and other replacement income",
        *report.TAX_LEAVES_OUT[1:],
    ]
    # The block of corrections holds no tax on pensions.
    assert report.HOLDS_THE_OLD not in row["caveats"]
    assert any("don't subtract it from this figure" in text for text in row["caveats"])
    assert any("one leaves out the pension" in text for text in row["caveats"])
    assert report.ROWS == before


@pytest.fixture
def person():
    return pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "age": [40, 41, 12],
            "employment_income": [40_000.0, 0.0, 0.0],
            "people_with_pay": [1, 0, 0],
            report.BEFORE: [5_228.0, 0.0, 0.0],
            report.BONUS: [0.0, 0.0, 0.0],
            report.SELF_EMPLOYED: [0.0, 100.0, 50.0],
            report.SELF_EMPLOYMENT: [0.0, 500.0, 250.0],
            report.TAX: [6_819.66, 0.0, 10.0],
            # Contributions fall, tax rises or stays, and nobody gets the credit.
            report.CONTRIBUTION_BEFORE: [0.0, 125.0, 60.0],
            report.COSTS: [0.0, 100.0, 50.0],
            report.TAX_BEFORE: [6_819.66, 0.0, 8.0],
            report.TAX_BEFORE_CREDIT: [6_819.66, 0.0, 10.0],
            report.CREDIT: [0.0, 0.0, 0.0],
            "partner_person_id": pd.array([2, 1, None], "Int64"),
            "legal_marital_status": ["married", "married", "never_married"],
            builder.RECEIPT: False,
            builder.SECONDARY: [True, False, False],
        }
    )


def test_totals_without_a_published_row(person):
    rows = report.work_income_totals(
        person, [2.0, 2.0, 2.0], internal=True, state="off"
    )
    assert list(rows) == ["notice", *report.TOTALS]
    assert rows.pop("notice") == "Internal: not for publication"
    assert all(row["label"] and row["caveats"] for row in rows.values())
    minimum = " ".join(rows["self_employed_contributions"]["caveats"])
    assert report.DONOR in minimum
    assert (
        "For someone under pension age with no pay, the model treats any positive "
        "donor profit as main-activity income." in minimum
    )
    assert "it assigns them at least the main minimum, EUR 3,486.82" in minimum
    assert "a child doesn't owe it" in minimum
    assert " owes " not in minimum
    for name in ("partner_couples", "married_couples", "one_sided_marriages"):
        text = " ".join(rows[name]["caveats"])
        assert "Neither couple count sees legal cohabitation" in text
        assert "not bounds" in text
    totals = {name: row["value"] for name, row in rows.items()}
    assert totals["contributions_before_bonus_over_pay"] == pytest.approx(0.1307)
    assert totals["mean_pay_per_person_with_pay"] == 40_000
    assert totals["self_employed_contributions"] == 300
    assert totals["under_18"][report.SELF_EMPLOYMENT] == 500
    assert totals["partner_couples"] == totals["married_couples"] == 2
    assert totals["one_sided_marriages"] == 0


def test_each_person_carries_their_own_weight(person):
    rows = report.work_income_totals(
        person, [2.0, 2.0, 7.0], internal=True, state="off"
    )
    totals = {name: rows[name]["value"] for name in report.TOTALS}
    assert totals["self_employed_contributions"] == 2 * 100 + 7 * 50
    assert totals["under_18"] == {
        report.SELF_EMPLOYMENT: 7 * 250,
        report.SELF_EMPLOYED: 7 * 50,
        report.TAX: 7 * 10,
    }


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (
            [[1.0], [1.0], [1.0]],
            r"The weights must hold one number .*\(3, 1\), not \(3,\)",
        ),
        ([[1.0, 1.0, 1.0]], r"The weights must hold one number .*\(1, 3\)"),
        ([1.0, 1.0], r"The weights must hold one number .*\(2,\)"),
        (1.0, r"The weights must hold one number .*\(\)"),
        ([1.0, 1.0, np.nan], "The weights holds a value that isn't finite"),
        ([1.0, 1.0, np.inf], "The weights holds a value that isn't finite"),
        ([1.0, 1.0, -1.0], "The weights holds a negative value"),
    ],
)
def test_weights_are_one_finite_number_per_person(person, weights, message):
    with pytest.raises(ValueError, match=message):
        report.work_income_totals(person, weights, internal=True, state="off")


_MULTIPLIED = [
    report.PAY,
    "people_with_pay",
    report.BEFORE,
    report.BONUS,
    report.SELF_EMPLOYED,
    report.SELF_EMPLOYMENT,
    report.TAX,
    report.CONTRIBUTION_BEFORE,
    report.COSTS,
    report.TAX_BEFORE,
    report.TAX_BEFORE_CREDIT,
    report.CREDIT,
]
#: The three tax columns move together, or the report refuses the table.
_TAXES = [report.TAX, report.TAX_BEFORE, report.TAX_BEFORE_CREDIT]


@pytest.mark.parametrize("column", _MULTIPLIED)
def test_each_column_is_one_finite_number_per_person(person, column):
    weights = [2.0, 2.0, 2.0]
    # Two columns of one name come back as a table.
    twice = pd.concat([person, person[[column]]], axis=1)
    with pytest.raises(ValueError, match=rf"{column} must hold .*\(3, 2\)"):
        report.work_income_totals(twice, weights, internal=True, state="off")
    person[column] = person[column].astype(float)
    for value in (np.nan, np.inf):
        broken = person.copy()
        broken.loc[2, column] = value
        with pytest.raises(ValueError, match=f"{column} holds a value that isn't"):
            report.work_income_totals(broken, weights, internal=True, state="off")


@pytest.mark.parametrize("column", _MULTIPLIED)
def test_only_a_loss_and_a_refund_may_be_negative(person, column):
    person[column] = person[column].astype(float)
    person.loc[2, _TAXES if column in _TAXES else column] = -5.0
    if column in (report.SELF_EMPLOYMENT, *_TAXES):
        rows = report.work_income_totals(
            person, [2.0, 2.0, 3.0], internal=True, state="off"
        )
        counted = report.TAX if column in _TAXES else column
        assert rows["under_18"]["value"][counted] == -15
    else:
        with pytest.raises(ValueError, match=f"{column} holds a negative value"):
            report.work_income_totals(
                person, [2.0, 2.0, 3.0], internal=True, state="off"
            )


@pytest.fixture
def corrected():
    """Profits of 45,000 and 23,949.38, and pay of 40,000, all worked by hand."""
    return pd.DataFrame(
        {
            "person_id": [11, 12, 13],
            "age": [40, 40, 40],
            "employment_income": [0.0, 0.0, 40_000.0],
            "people_with_pay": [0, 0, 1],
            report.BEFORE: [0.0, 0.0, 5_228.0],
            report.BONUS: [0.0, 0.0, 0.0],
            report.SELF_EMPLOYMENT: [45_000.0, 23_949.38, 0.0],
            report.CONTRIBUTION_BEFORE: [9_225.00, 4_909.62, 0.0],
            report.SELF_EMPLOYED: [7_655.60, 4_074.38, 0.0],
            report.COSTS: [7_655.60, 4_074.38, 0.0],
            report.TAX_BEFORE: [10_147.08, 2_611.23, 6_819.66],
            report.TAX_BEFORE_CREDIT: [10_902.75, 2_968.72, 6_819.66],
            report.CREDIT: [0.0, 880.0, 0.0],
            report.TAX: [10_902.75, 2_088.72, 6_819.66],
            "partner_person_id": pd.array([None] * 3, "Int64"),
            "legal_marital_status": ["never_married"] * 3,
            builder.RECEIPT: False,
            builder.SECONDARY: [False, False, True],
        }
    )


def test_the_corrections_show_the_old_and_the_new_totals(corrected):
    rows = report.work_income_totals(
        corrected, [2.0, 3.0, 1.0], internal=True, state="off"
    )
    row = rows["self_employment_corrections"]
    value = row["value"]
    assert value["contributions"] == pytest.approx(
        {"before": 33_178.86, "after": 27_534.34, "difference": -5_644.52}, abs=0.001
    )
    assert value["income_tax"] == pytest.approx(
        {
            "before": 34_947.51,
            "after_contributions": 37_531.32,
            "after_credit": 34_891.32,
            "difference": -56.19,
        },
        abs=0.001,
    )
    assert value["credit"] == {"total": 2_640.0, "people": 3.0}
    assert value["just_above_a_threshold"] == {"people": 0, "most_they_could_owe": 0}
    assert value["under_18"] == {"before": 0, "after": 0}
    assert any("no reason to undo the correction" in text for text in row["caveats"])
    # The rows that show one figure say where the old one is.
    tax = report.ROWS["eurostat_d51a_c1_individual_income_tax"]
    for caveats in (rows["self_employed_contributions"]["caveats"], tax["caveats"]):
        assert any("self_employment_corrections" in text for text in caveats)


def test_the_corrections_count_children_and_people_just_above_a_threshold(corrected):
    # 2,000 from a secondary activity: 410 before, nothing now, though the solver
    # found costs. The person is 17.
    corrected.loc[1, "age"] = 17
    corrected.loc[1, builder.SECONDARY] = True
    for name, amount in {
        report.CONTRIBUTION_BEFORE: 410.0,
        report.SELF_EMPLOYED: 0.0,
        report.COSTS: 118.24,
    }.items():
        corrected.loc[1, name] = amount
    rows = report.work_income_totals(
        corrected, [2.0, 3.0, 1.0], internal=True, state="off"
    )
    value = rows["self_employment_corrections"]["value"]
    assert value["just_above_a_threshold"] == {
        "people": 3,
        "most_they_could_owe": 1_230,
    }
    assert value["under_18"] == {"before": 1_230, "after": 0}


def _crowd(table, *counts, weight=2.0, internal=False):
    """The report on a table that repeats each row ``counts`` times."""
    rows = np.repeat(np.arange(len(table)), counts)
    crowd = table.iloc[rows].reset_index(drop=True)
    crowd["person_id"] = np.arange(1, len(crowd) + 1)
    totals = report.work_income_totals(
        crowd, [weight] * len(crowd), internal=internal, state="off"
    )
    return {name: totals[name]["value"] for name in report.TOTALS}


def _just_above(table, row):
    """The person's secondary activity is charged 410 before and nothing now."""
    table.loc[row, [report.CONTRIBUTION_BEFORE, report.SELF_EMPLOYED]] = [410.0, 0.0]
    table.loc[row, report.COSTS] = 118.24
    table.loc[row, builder.SECONDARY] = True


@pytest.mark.parametrize(
    ("people", "withheld"), [(0, False), (1, True), (999, True), (1_000, False)]
)
def test_a_group_of_1_to_999_surveyed_people_is_withheld(corrected, people, withheld):
    assert report.SMALLEST_GROUP == 1_000
    _just_above(corrected, 1)
    corrected.loc[1, "age"] = 17
    # Each weighs 5, so 999 of them stand for 4,995 people.
    totals = _crowd(corrected, 2_000, people, 2_000, weight=5.0)
    value = totals["self_employment_corrections"]

    def shown(figure):
        return "withheld" if withheld else pytest.approx(figure)

    assert value["credit"] == {
        "total": shown(people * 5 * 880),
        "people": shown(people * 5),
    }
    assert value["just_above_a_threshold"] == {
        "people": shown(people * 5),
        "most_they_could_owe": shown(people * 5 * 410),
    }
    # Nobody under 18 is charged now, but they are the same group.
    assert value["under_18"] == {"before": shown(people * 5 * 410), "after": shown(0)}
    assert totals["under_18"] == {
        report.SELF_EMPLOYMENT: shown(people * 5 * 23_949.38),
        report.SELF_EMPLOYED: shown(0),
        report.TAX: shown(people * 5 * 2_088.72),
    }


@pytest.mark.parametrize(("people", "withheld"), [(999, True), (1_000, False)])
def test_every_other_total_counts_its_surveyed_people(corrected, people, withheld):
    corrected[report.BONUS] = [0.0, 0.0, 10.0]
    totals = _crowd(corrected, 2_000, 0, people)
    for name, figure in {
        "work_bonus": 2 * people * 10,
        "mean_pay_per_person_with_pay": 40_000,
        "contributions_before_bonus_over_pay": 0.1307,
    }.items():
        assert totals[name] == ("withheld" if withheld else pytest.approx(figure))
    totals = _crowd(corrected, people, 0, 2_000)
    value = totals["self_employment_corrections"]["contributions"]
    for figure in (totals["self_employed_contributions"], *value.values()):
        assert (figure == "withheld") == withheld


@pytest.mark.parametrize(("people", "withheld"), [(999, True), (1_000, False)])
def test_a_compared_total_is_withheld_with_its_gap(people, withheld):
    made = {
        "name": "eurostat_d51a_c1_individual_income_tax",
        "measure": report.TAX,
        "comparator": 100.0,
        "model": 40.0,
        "difference": -60.0,
        "ratio": 0.4,
    }
    # The other thousand pay no tax, so they aren't behind the figure.
    person = pd.DataFrame({report.TAX: [1.0] * people + [0.0] * 1_000})
    documents = {"comparisons": [made]}, {"comparisons": []}
    (row,) = report.comparison_rows(*documents, person, state="off")
    assert row["published"] == 100
    figures = [row[name] for name in ("modelled", "difference", "ratio")]
    assert figures == (["withheld"] * 3 if withheld else [40, -60, 0.4])
    notice, row = report.comparison_rows(*documents, person, internal=True, state="off")
    assert notice == {"notice": "Internal: not for publication"}
    assert [row[name] for name in ("modelled", "difference", "ratio")] == [40, -60, 0.4]


def _held(block):
    return {name for name, figure in block.items() if figure == "withheld"}


@pytest.mark.parametrize(("people", "withheld"), [(999, True), (1_000, False)])
def test_the_credit_cannot_be_worked_out_from_the_tax(corrected, people, withheld):
    value = _crowd(corrected, 2_000, people, 2_000)["self_employment_corrections"]
    # Tax before the credit less final tax is the credit.
    assert _held(value["income_tax"]) == (
        {"after_contributions"} if withheld else set()
    )
    assert _held(value["credit"]) == ({"total", "people"} if withheld else set())
    assert _held(value["contributions"]) == set()


@pytest.mark.parametrize(("people", "withheld"), [(999, True), (1_000, False)])
@pytest.mark.parametrize("age", [17, 40])
def test_a_small_change_cannot_be_worked_out(corrected, people, withheld, age):
    # 2,000 people pay the minimum before and after. Only the others change.
    corrected["age"] = age
    minimum = [report.CONTRIBUTION_BEFORE, report.SELF_EMPLOYED, report.COSTS]
    corrected.loc[0, minimum] = 3_486.82
    corrected.loc[0, [report.TAX_BEFORE, report.TAX_BEFORE_CREDIT, report.TAX]] = 50.0
    _just_above(corrected, 1)
    corrected.loc[1, [report.CREDIT, report.TAX]] = [0.0, 2_968.72]
    totals = _crowd(corrected, 2_000, people, 2_000)
    value = totals["self_employment_corrections"]
    linked = {"before", "difference"} if withheld else set()
    assert _held(value["just_above_a_threshold"]) == (
        {"people", "most_they_could_owe"} if withheld else set()
    )
    assert _held(value["contributions"]) == linked
    assert _held(value["income_tax"]) == linked
    assert _held(value["under_18"]) == ({"before"} if withheld and age == 17 else set())
    assert totals["self_employed_contributions"] == pytest.approx(2_000 * 2 * 3_486.82)


def test_a_change_of_less_than_a_cent_is_a_change(corrected):
    """One person's EUR 0.008 would stand in the difference, and lead to them."""
    minimum = [report.CONTRIBUTION_BEFORE, report.SELF_EMPLOYED, report.COSTS]
    corrected.loc[[0, 1], minimum] = 3_486.82
    corrected.loc[1, report.CONTRIBUTION_BEFORE] = 3_486.828
    value = _crowd(corrected, 2_000, 1, 2_000)["self_employment_corrections"]
    assert _held(value["contributions"]) == {"before", "difference"}
    value = _crowd(corrected, 2_000, 1_000, 2_000)["self_employment_corrections"]
    assert _held(value["contributions"]) == set()


@pytest.mark.parametrize("flag", [None, "RECEIPT", "SECONDARY"])
def test_only_a_pensioner_or_a_second_activity_may_owe_nothing(corrected, flag):
    corrected.loc[1, report.SELF_EMPLOYED] = 0.0
    if flag:
        corrected.loc[1, getattr(builder, flag)] = True
        _crowd(corrected, 1, 1, 1, internal=True)
        return
    with pytest.raises(ValueError, match="Person 2 is self-employed as a main"):
        _crowd(corrected, 1, 1, 1, internal=True)
    # Also when nobody solved any costs.
    corrected.loc[1, report.COSTS] = 0.0
    with pytest.raises(ValueError, match="Person 2 is self-employed as a main"):
        _crowd(corrected, 1, 1, 1, internal=True)


@pytest.mark.parametrize("flag", ["RECEIPT", "SECONDARY"])
def test_the_report_needs_both_flags(corrected, flag):
    name = getattr(builder, flag)
    corrected[name] = corrected[name].astype("boolean")
    corrected.loc[0, name] = pd.NA
    with pytest.raises(ValueError, match="Somebody has no value"):
        _crowd(corrected, 1, 1, 1, internal=True)
    with pytest.raises(ValueError, match="The person table has no"):
        _crowd(corrected.drop(columns=name), 1, 1, 1, internal=True)


@pytest.mark.parametrize(
    "taxes",
    [
        # Before, before the credit, and final, for 2,000 people and then for 999.
        # The first correction changes the tax of the 999 alone.
        [(50.0, 50.0, -830.0), (50.0, 150.0, 150.0)],
        # Both change the tax of the 2,000, and cancel out. The 999 see a change.
        [(50.0, 930.0, 50.0), (50.0, 150.0, 150.0)],
    ],
)
def test_each_small_tax_change_is_withheld(corrected, taxes):
    columns = [report.TAX_BEFORE, report.TAX_BEFORE_CREDIT, report.TAX]
    for row, (before, middle, after) in enumerate(taxes):
        corrected.loc[row, columns] = [before, middle, after]
        corrected.loc[row, report.CREDIT] = middle - after
    value = _crowd(corrected, 2_000, 999, 2_000)["self_employment_corrections"]
    assert _held(value["income_tax"]) == {"before", "difference"}
    assert _held(value["credit"]) == set()


@pytest.mark.parametrize(
    ("kinds", "withheld"),
    [
        # Couples who are both married, one-sided, and neither. 500 are 1,000 people.
        ((500, 500, 500), set()),
        ((500, 0, 0), set()),
        ((499, 0, 0), {"partner_couples", "married_couples"}),
        # All couples less the one-sided ones would give the married ones.
        ((499, 500, 0), {"partner_couples", "married_couples"}),
        ((500, 499, 0), {"partner_couples", "one_sided_marriages"}),
        # With many unmarried couples it gives neither.
        ((500, 499, 500), {"one_sided_marriages"}),
        # All couples less both kinds would give the unmarried ones.
        ((500, 500, 499), {"partner_couples"}),
    ],
)
def test_couples_count_two_surveyed_people_each(kinds, withheld):
    statuses = [("married", "married"), ("married", None), (None, None)]
    pairs = [pair for pair, n in zip(statuses, kinds, strict=True) for _ in range(n)]
    ids = np.arange(2 * len(pairs))
    person = pd.DataFrame(
        {
            "person_id": ids,
            "partner_person_id": pd.array(ids ^ 1, "Int64"),
            "legal_marital_status": [status for pair in pairs for status in pair],
        }
    )
    weights = np.full(len(ids), 3.0)
    married, one_sided, neither = kinds
    counts = {
        "partner_couples": 3 * (married + one_sided + neither),
        "married_couples": 3 * married,
        "one_sided_marriages": 3 * one_sided,
    }
    assert report.couple_counts(person, weights, internal=True) == counts
    assert report.couple_counts(person, weights) == {
        name: "withheld" if name in withheld else count
        for name, count in counts.items()
    }


def test_the_internal_report_withholds_nothing_and_says_so_first(corrected):
    _just_above(corrected, 1)
    corrected.loc[1, "age"] = 17
    weights = [2.0, 3.0, 1.0]
    assert "withheld" in json.dumps(
        report.work_income_totals(corrected, weights, state="off")
    )
    rows = report.work_income_totals(corrected, weights, internal=True, state="off")
    assert "withheld" not in json.dumps(rows)
    assert next(iter(rows.items())) == ("notice", "Internal: not for publication")
    assert "notice" not in report.work_income_totals(corrected, weights, state="off")
    with pytest.raises(TypeError):
        report.work_income_totals(corrected, weights, True, state="off")


def test_the_report_says_what_happens_just_above_a_threshold():
    assert (
        "Just above the threshold for a secondary activity or a pensioner, no amount "
        "is consistent. The model charges nothing, and this counts those people."
        in report.TOTALS["self_employment_corrections"]["caveats"]
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {report.SELF_EMPLOYED: 4_909.64, report.COSTS: 4_909.64},
            "Person 12 pays more contributions than before the correction",
        ),
        (
            {report.TAX_BEFORE_CREDIT: 2_611.21, report.TAX: 1_731.21},
            "Person 12 pays less tax before the credit than before",
        ),
        ({report.TAX: 2_088.74}, "Person 12 has a final tax that isn't"),
        (
            {report.COSTS: 4_074.40},
            "Person 12 has contributions that differ from the solved costs",
        ),
    ],
    ids=["contributions", "tax", "credit", "costs"],
)
def test_the_corrections_refuse_amounts_that_do_not_fit(corrected, changes, message):
    for name, amount in changes.items():
        corrected.loc[1, name] = amount
    with pytest.raises(ValueError, match=message):
        report.work_income_totals(
            corrected, [2.0, 3.0, 1.0], internal=True, state="off"
        )


def _couple(person, *statuses):
    person["legal_marital_status"] = [*statuses, "never_married"]
    rows = report.work_income_totals(
        person, [2.0, 2.0, 5.0], internal=True, state="off"
    )
    return [
        rows[name]["value"]
        for name in ("partner_couples", "married_couples", "one_sided_marriages")
    ]


@pytest.mark.parametrize(
    ("statuses", "counts"),
    [
        (("married", "married"), [2, 2, 0]),
        (("married", "never_married"), [2, 0, 2]),
        (("never_married", "married"), [2, 0, 2]),
        (("married", None), [2, 0, 2]),
        # Two people who live together, neither of them married.
        (("never_married", "divorced"), [2, 0, 0]),
    ],
)
def test_a_couple_counts_once_and_never_as_half_a_marriage(person, statuses, counts):
    assert _couple(person, *statuses) == counts


def test_the_count_of_couples_follows_the_ids_not_the_rows(person):
    person = person.iloc[[2, 1, 0]].reset_index(drop=True)
    rows = report.work_income_totals(
        person, [5.0, 2.0, 2.0], internal=True, state="off"
    )
    assert rows["married_couples"]["value"] == 2


def test_partners_name_each_other_and_share_a_weight(person):
    with pytest.raises(ValueError, match="have different weights"):
        report.work_income_totals(person, [2.0, 3.0, 2.0], internal=True, state="off")
    for partners in ([2, None, None], [2, 3, 2], [1, None, None], [9, None, None]):
        person["partner_person_id"] = pd.array(partners, "Int64")
        with pytest.raises(ValueError, match="doesn't name them back"):
            report.work_income_totals(
                person, [2.0, 2.0, 2.0], internal=True, state="off"
            )


def test_each_comparator_names_its_accounts_and_its_people():
    def text(name):
        return " ".join(report.ROWS[name]["caveats"])

    tax = text("eurostat_d51a_c1_individual_income_tax")
    assert "general government revenue in the national accounts" in tax
    assert "includes tax on holding gains" in tax
    assert "tax assessed on residents' work income" in tax
    contributions = text("onss_worker_personal_contributions")
    assert "employers declare for the workers it covers" in contributions
    assert "residents who have pay" in contributions
    # As in the packaged binding's notes: a condition on the 108%, and the excluded contribution.
    assert "holiday pay comes through a holiday fund pay on 108%" in contributions
    assert "a line of its own: EUR 1,333.3m in 2025" in contributions
    assert "special social security contribution is in neither figure" in contributions
    assert "we don't expect it" not in contributions
    row = report.ROWS["onss_worker_personal_contributions"]
    assert row["label"] == "worker contributions before the work bonus"
    assert row["published_as"] == "ONSS declared contributions, 2025"
    assert "pinned" not in contributions
    mixed = text("fpb_net_mixed_income")
    assert "From an equal 2024 base" in mixed
    assert "4.98% below the mixed-income-indexed one" in mixed
    assert "short of published growth" not in mixed
    for name in ("fpb_net_mixed_income", "fpb_gross_wages_and_salaries"):
        assert "national accounts" in text(name)
        assert "households and" in text(name)
        assert "non-profit institutions" in text(name)
    pay = text("rsz_pay")
    assert "pinned RSZ figures are a pre-publication version" in pay
    assert "published on 3 December 2026 give the same figures" in pay


@pytest.mark.parametrize("column", ["employment_income", "people_with_pay"])
def test_a_table_without_pay_is_refused(person, column):
    person[column] = 0
    with pytest.raises(ValueError, match="holds no pay"):
        report.work_income_totals(person, [2.0, 2.0, 2.0], internal=True, state="off")


_RUNS = {
    # Run: the documents it changes, and the days behind reference pay.
    "q4_classes": (
        {"precal_references.json", "earnings_bands.json", "transport_graph.json"},
        260 / 224.1,
    ),
    "unknown_low": ({"precal_references.json"}, 260 / 224.1),
    "residents_low": ({"precal_references.json"}, 260 / 224.1),
    "residents_high": ({"precal_references.json"}, 260 / 224.1),
    "tail_150": ({"earnings_bands.json"}, 260 / 224.1),
    "uneven_work_time": (
        {"precal_references.json", "earnings_bands.json", "concept_mapping.json"},
        260 / 256.1,
    ),
    "known_pay_days": (
        {"earnings_bands.json", "concept_mapping.json"},
        260 / 235.7,
    ),
    "reference_pay_251": ({"concept_mapping.json"}, 251 / 224.1),
    "no_pension_receipt": ({"transport_graph.json"}, 260 / 224.1),
    "no_ageing": ({"transport_graph.json"}, 260 / 224.1),
}


@pytest.mark.parametrize("run", _RUNS)
def test_each_run_makes_its_one_change(switch_on, run):
    main = builder.documents()
    changed = builder.run_documents(run)
    differ = {
        name
        for name, document in changed.items()
        if document
        != (main[name] if name in main else builder.read(name.removesuffix(".json")))
    }
    documents, factor = _RUNS[run]
    assert differ == documents
    # be.facts.precal runs before calibration, so only the pay rows may change,
    # and the text and the operations that describe them.
    if "precal_references.json" in changed:
        before, after = (
            {
                **document,
                "target_references": [
                    row
                    for row in document["target_references"]
                    if row["metadata"].get("precal_use") != builder.PAY_USE
                ],
            }
            for document in (
                switch_on["precal_references"],
                changed["precal_references.json"],
            )
        )
        if "precal_references.json" in documents:
            assert after["description"].startswith(f"Sensitivity run {run}. ")
            assert after["description"].endswith(before["description"])
            before["description"] = after["description"]
        if run in _COMBINED:
            assert "linear_combination" in after["allowed_value_operations"]
        if run == "q4_classes":
            labels = before["hierarchy"]["target_labels"]
            pay = "rsz_employed_workers_by_daily_wage_class"
            assert "31 March 2025" in labels[pay]
            labels[pay] = labels[pay].replace("31 March 2025", "31 December 2025")
        assert before == after
    mapping = changed.get("concept_mapping.json", main["concept_mapping.json"])
    assert {
        row["transform"]["factor"]
        for row in mapping["bindings"]
        if row["engine_input"] == builder.REFERENCE_PAY
    } == {factor}
    if "transport_graph.json" in differ:
        before, after = (
            {row["id"]: row for row in document["transport_graph.json"]["nodes"]}
            for document in (main, changed)
        )
        assert list(before) == list(after)
        assert [name for name in before if before[name] != after[name]] == [
            {
                "no_ageing": "be.money.normalize",
                "no_pension_receipt": "be.work.flags",
                "q4_classes": "be.earnings.cents",
            }[run]
        ]


#: Runs whose pay rows weigh their operands.
_COMBINED = {"unknown_low", "uneven_work_time", "residents_low", "residents_high"}


@pytest.mark.parametrize("run", _RUNS)
def test_a_run_declares_the_operations_its_rows_use(switch_on, run):
    documents = builder.run_documents(run)
    references = documents.get("precal_references.json", switch_on["precal_references"])
    used = {
        row.get("value_operation", "identity")
        for row in references["target_references"]
        if row["metadata"].get("precal_use") == builder.PAY_USE
    }
    assert used <= set(references["allowed_value_operations"])
    assert ("linear_combination" in used) == (run in _COMBINED)
    # The packaged list holds what the unemployment step's rows add, and no more.
    assert READ("precal_references")["allowed_value_operations"] == [
        "identity",
        "sum",
        "scaled_by_ratio",
        "linear_combination",
    ]


@pytest.mark.parametrize("run", _RUNS)
def test_a_run_names_its_own_period_and_measurement(switch_on, run):
    documents = builder.run_documents(run)
    quarter = "Q4" if run == "q4_classes" else "Q1"
    bands = documents.get("earnings_bands.json") or builder.read("earnings_bands")
    assert bands["source_period"] == f"2025-{quarter}"
    graph = (
        documents.get("transport_graph.json")
        or builder.documents()["transport_graph.json"]
    )
    (cents,) = (row for row in graph["nodes"] if row["id"] == "be.earnings.cents")
    assert (
        cents["params"]["measurement_id"]
        == f"rsz_daily_wage_class_2025{quarter.lower()}_v1"
    )


@pytest.mark.parametrize("run", _RUNS)
def test_a_run_describes_its_own_reference_pay(switch_on, run):
    """The note gives the days and the factor that the transform uses."""
    main = builder.documents()["concept_mapping.json"]
    mapping = builder.run_documents(run).get("concept_mapping.json", main)
    days, factor = {
        "known_pay_days": (260, 235.7),
        "uneven_work_time": (260, 256.1),
        "reference_pay_251": (251, 224.1),
    }.get(run, (260, 224.1))
    rows = [
        row
        for row in mapping["bindings"]
        if row["engine_input"] == builder.REFERENCE_PAY
    ]
    assert rows
    for row in rows:
        assert row["transform"]["factor"] == days / factor
        assert f"pay x {days} / {factor}. " in row["note"]
        if (days, factor) != (260, 224.1):
            assert f"in the {run} run" in row["note"]
            assert "pay x 260 / 224.1" not in row["note"]


def test_the_no_ageing_run_says_its_money_stays_at_2024_values(switch_on):
    main = builder.documents()["transport_graph.json"]["pending_outputs"]
    run = builder.run_documents("no_ageing")["transport_graph.json"]["pending_outputs"]
    aged = f"are normalized to {builder.policy_year()} euros"
    assert sum(aged in line for line in main) == 1
    assert not any(aged in line for line in run)
    changed = [line for line in run if line not in main]
    assert len(changed) == 1
    assert "are in euros at 2024 values" in changed[0]
    with pytest.raises(ValueError, match="Exactly one pending line must say"):
        builder.unaged_pending(run, builder.policy_year())


def test_a_run_explains_its_own_annual_factor(switch_on):
    main = builder.read("earnings_bands")
    explained = {}
    for run in _RUNS:
        bands = builder.run_documents(run).get("earnings_bands.json", main)
        if bands["annual_factor"] == main["annual_factor"]:
            assert bands["annual_factor_basis"] == main["annual_factor_basis"]
        else:
            explained[run] = bands["annual_factor_basis"]
    assert explained.keys() == builder.RUN_FACTOR_BASIS.keys()
    assert "3,923,849.5 workers with known pay" in explained["known_pay_days"]
    assert "224.1113 / 0.875 = 256.127" in explained["uneven_work_time"]
    for text in explained.values():
        assert "over 4,126,003" not in text
    fte = 611_652_552 + 1_887_231.3e3 / 7.6
    paid = fte * (1 + 12_873_048 / 171_074_878.6)
    assert round(paid / 3_923_849.5, 3) == 235.657
    assert round(paid / 4_126_003 / 0.875, 3) == 256.127


def test_each_run_has_its_text():
    assert report.RUNS.keys() == _RUNS.keys()
    for name, run in report.RUNS.items():
        assert run["change"] and run["caveat"], name
    # The three weak spots that card d4552 names.
    assert {name: run["weak_spot"] for name, run in report.RUNS.items()} == {
        **dict.fromkeys(_RUNS),
        "uneven_work_time": "part-time and part-year work",
        "unknown_low": "the 5.0% of workers with unknown pay",
        "residents_low": "people who work in Belgium and live abroad",
        "residents_high": "people who work in Belgium and live abroad",
    }
    for name in ("residents_low", "residents_high"):
        caveat = report.RUNS[name]["caveat"]
        assert "1% of the 3,926,862 workers with known pay" in caveat
        assert "73,630" in caveat and "1.8% of all 4,133,126 employees" in caveat
        assert "couldn't place another 26,218" in caveat
        assert round(100 * 73_630 / 4_133_126, 1) == 1.8
    uneven = report.RUNS["uneven_work_time"]
    assert "bonus is too high" in uneven["caveat"]
    assert "regroups the half-time workers into whole pay bands" in uneven["change"]
    assert "changes the distribution" in uneven["change"]
    # test_be_pay_map.py computes these figures.
    assert "synthetic example" in uneven["caveat"]
    assert "not a population estimate" in uneven["caveat"]
    assert (
        "equally weighted earners who all start with different pay"
        in (uneven["caveat"])
    )
    for figure in ("43,730.97", "42,847.63", "2.02%", "43,728.53", "0.01%"):
        assert figure in uneven["caveat"]
    assert "not bounds" in report.RUNS_BASIS


def test_a_run_needs_the_switch(monkeypatch, tmp_path):
    turn_pay_off(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="refused while the pay switch is off"):
        builder.run_documents("no_ageing")


def test_an_unknown_run_is_refused(switch_on):
    with pytest.raises(ValueError, match="Unknown pay run 'nope'"):
        builder.run_documents("nope")


RUNS_WITH_ROWS = list(json.loads(builder.PAY_SCENARIOS.read_text())["runs"])


@pytest.mark.parametrize("amounts", [False, True], ids=["who", "amounts and tax"])
def test_every_pay_run_still_builds_with_the_pension_step_on(
    monkeypatch, tmp_path, amounts
):
    """No run changes a pension row, so be.pensions.choose reads the main run's."""
    served = turn_pensions_on(monkeypatch, tmp_path, amounts)
    main = builder.documents()
    nodes = [row["id"] for row in main["transport_graph.json"]["nodes"]]
    rows = {
        row["name"]: row
        for row in served["precal_references"]["target_references"]
        if row["metadata"].get("precal_use")
        in (builder.PENSION_RATE_USE, builder.PENSION_BAND_USE)
    }
    assert len(rows) == (138 + 98 if amounts else 138 + 26)
    runs = [*RUNS_WITH_ROWS, "no_ageing", "no_pension_receipt", "reference_pay_251"]
    for run in runs:
        documents = builder.run_documents(run)
        graph = documents.get("transport_graph.json", main["transport_graph.json"])
        assert [row["id"] for row in graph["nodes"]] == nodes
        if "precal_references.json" in documents:
            made = {
                row["name"]: row
                for row in documents["precal_references.json"]["target_references"]
            }
            assert {name: made[name] for name in rows} == rows
        if "concept_mapping.json" in documents and amounts:
            # Every file that reads reference pay gets the run's own factor.
            factors = [
                row["transform"]["factor"]
                for row in documents["concept_mapping.json"]["bindings"]
                if row["engine_input"] == builder.REFERENCE_PAY
            ]
            assert len(factors) == 3 and len(set(factors)) == 1


# ---------------------------------------------------------------------------
# While the build says who is self-employed, and not what they earn
# ---------------------------------------------------------------------------

#: Amounts of contributions, tax and pay that no other figure here equals.
WHO_BEFORE, WHO_TAX, WHO_BONUS, WHO_PAY = 5_231.0, 6_823.0, 17.0, 40_009.0


@pytest.fixture
def who_table():
    """2,000 couples of an employee and a main worker, with a child each."""
    count = 6_000
    kind = np.arange(count) % 3
    ids = np.arange(1, count + 1)
    paid = kind == 0
    partner = np.select([kind == 0, kind == 1], [ids + 1, ids - 1], 0)
    return pd.DataFrame(
        {
            "person_id": ids,
            "age": np.where(kind == 2, 12, 40),
            "employment_income": np.where(paid, WHO_PAY, 0.0),
            "people_with_pay": paid.astype(int),
            report.BEFORE: np.where(paid, WHO_BEFORE, 0.0),
            report.BONUS: np.where(paid, WHO_BONUS, 0.0),
            report.TAX: np.where(paid, WHO_TAX, 0.0),
            report.TAX_BEFORE: np.where(paid, WHO_TAX, 0.0),
            report.TAX_BEFORE_CREDIT: np.where(paid, WHO_TAX, 0.0),
            **dict.fromkeys(report.SELF_EMPLOYED_AMOUNTS, 0.0),
            builder.MAIN_WORK_FLAG: kind == 1,
            "take_up_seed": ids / (count + 1),
            "source_household_id": ((ids - 1) // 3).astype(str),
            "partner_person_id": pd.array(partner, "Int64"),
            "legal_marital_status": "married",
            builder.RECEIPT: False,
            builder.SECONDARY: True,
        }
    ).assign(
        partner_person_id=lambda table: table["partner_person_id"].mask(
            table["partner_person_id"] == 0
        )
    )


def _who_documents(person):
    """The two comparisons of such a build, with each person's own weight of two."""

    def row(name):
        (found,) = (
            item
            for resource in builder.COMPARISON_NODES
            for item in builder.read(resource)["target_references"]
            if item["name"] == name
        )
        model = 2 * float(person[found["measure"]].sum())
        published = 1_000_003.0
        return {
            "name": name,
            "measure": found["measure"],
            "comparator": published,
            "model": model,
            "difference": model - published,
            "ratio": model / published,
        }

    holdouts = COMPARED["holdout_references"]
    diagnostics = [name for name in report.ROWS if name not in holdouts]
    return tuple(
        {"comparisons": [row(name) for name in names]}
        for names in (holdouts, diagnostics)
    )


def _numbers(value, path=()):
    """Every number of a report, by its place."""
    if isinstance(value, dict | list):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        return {
            key: item
            for name, child in items
            for key, item in _numbers(child, (*path, name)).items()
        }
    return {path: value} if isinstance(value, int | float) else {}


def test_who_only_prints_no_contribution_or_tax(who_table, capsys):
    """Not even in an internal report. Pay, the count with pay and the couples stay."""
    weights = [2.0] * len(who_table)
    totals = report.work_income_totals(who_table, weights, internal=True, state="who")
    assert _numbers(totals) == {
        ("mean_pay_per_person_with_pay", "value"): WHO_PAY,
        ("partner_couples", "value"): 4_000,
        ("married_couples", "value"): 4_000,
        ("one_sided_marriages", "value"): 0,
    }
    for name in (
        "work_bonus",
        "self_employed_contributions",
        "self_employment_corrections",
        "contributions_before_bonus_over_pay",
    ):
        assert totals[name]["value"] == "not shown"
        assert "nobody may quote a total" in totals[name]["caveats"][0]
    assert totals["under_18"]["value"] == {
        report.SELF_EMPLOYMENT: "off, not measured",
        report.SELF_EMPLOYED: "not shown",
        report.TAX: "not shown",
    }
    check = totals["no_self_employment"]
    assert (check["value"], check["kind"]) == ("pass", "check")

    documents = _who_documents(who_table)
    rows = report.comparison_rows(
        *documents, who_table, internal=True, jobs=True, state="who"
    )
    assert rows.pop(0) == {"notice": totals["notice"]}
    by_name = {row["name"]: row for row in rows}
    assert by_name.keys() == report.ROWS.keys()
    for name, word in (
        ("eurostat_d51a_c1_individual_income_tax", "not shown"),
        ("onss_worker_personal_contributions", "not shown"),
        ("fpb_net_mixed_income", "off, not measured"),
    ):
        row = by_name.pop(name)
        assert _numbers(row) == {("published",): 1_000_003.0}
        assert {row[key] for key in ("modelled", "difference", "ratio")} == {word}
        assert row["caveats"] == [report.WHO_REASON]
    # The three rows of pay keep their figures.
    assert by_name["rsz_people_with_pay"]["modelled"] == 4_000
    assert by_name["rsz_pay"]["modelled"] == 4_000 * WHO_PAY
    # No sum, mean or ratio of the amounts is anywhere, in any row.
    held = set(_numbers([totals, rows]).values())
    for amount in (WHO_BEFORE, WHO_TAX, WHO_BONUS):
        banned = (amount, 4_000 * amount, 2_000 * amount, amount / WHO_PAY)
        assert not held.intersection(banned)
    console = capsys.readouterr()
    assert console.out == console.err == ""


def test_a_public_report_of_that_state_holds_no_figure_of_the_model(who_table):
    """Published totals, texts and one verdict. Nothing is withheld: it isn't there."""
    totals = report.work_income_totals(who_table, [2.0] * len(who_table), state="who")
    assert _numbers(totals) == {}
    check = totals.pop("no_self_employment")
    assert (check["value"], check["kind"]) == ("pass", "check")
    assert totals.keys() == report.TOTALS.keys()
    assert {frozenset(row) for row in totals.values()} == {
        frozenset(("label", "caveats"))
    }
    rows = report.comparison_rows(
        *_who_documents(who_table), who_table, jobs=True, state="who"
    )
    assert [row["name"] for row in rows] == [
        *COMPARED["holdout_references"],
        *(name for name in report.ROWS if name not in COMPARED["holdout_references"]),
    ]
    assert _numbers(rows) == {
        (place, "published"): 1_000_003.0 for place in range(len(rows))
    }
    assert not any({"modelled", "difference", "ratio"} & row.keys() for row in rows)


def test_a_public_copy_holds_only_what_is_allowed():
    """A field that is new, or that holds more than it should, never gets out."""
    allowed = {
        "marks": {report.EACH: {"limit": None}, "A": {"verdict": None}},
        "chance": {"verdict": None},
        "lines": {report.EACH: {"name": None}},
    }
    made = {
        "marks": {"A": {"limit": 7, "verdict": "pass"}, "B": {"limit": [1, 2]}},
        "chance": None,
        "lines": [{"name": "x", "model": 5}],
        "cells": [1, 2],
    }
    assert report.public_copy(made, allowed) == {
        "marks": {"A": {"verdict": "pass"}, "B": {"limit": [1, 2]}},
        "chance": None,
        "lines": [{"name": "x"}],
    }
    for hidden in ({"model": 5}, [{"model": 5}], [[5]]):
        with pytest.raises(ValueError, match="fields that nobody allowed"):
            report.public_copy({"chance": {"verdict": hidden}}, allowed)


@pytest.mark.parametrize("limit", [4.5, 34_691.5, 6.257309])
def test_a_miss_is_above_the_limit_by_more_than_rounding(limit):
    """By more than 1e-9 of the limit's own size, whatever the figure's size."""
    assert report.within(limit, limit) and report.within(-limit, limit)
    assert report.within(limit * (1 + 0.9e-9), limit)
    assert not report.within(limit * (1 + 1.1e-9), limit)
    assert report.within(0.9e-12, 0) and not report.within(1.1e-12, 0)
    assert not report.within(float("nan"), limit)


@pytest.mark.parametrize("internal", [True, False])
@pytest.mark.parametrize(
    "column",
    [*report.SELF_EMPLOYED_AMOUNTS, builder.HAS_PROFIT, builder.CREDIT_CONDITIONS],
)
def test_who_only_refuses_nonzero_activity(who_table, column, internal):
    """One cent for one person of 6,000, or one flag."""
    documents, weights = _who_documents(who_table), [2.0] * len(who_table)
    flag = column in (builder.HAS_PROFIT, builder.CREDIT_CONDITIONS)
    amounts = np.zeros(len(who_table), dtype=bool if flag else float)
    who_table[column] = amounts
    report.work_income_totals(who_table, weights, internal=internal, state="who")
    amounts[1] = True if flag else 0.01
    who_table[column] = amounts
    for call in (
        lambda: report.work_income_totals(
            who_table, weights, internal=internal, state="who"
        ),
        lambda: report.comparison_rows(
            *documents, who_table, internal=internal, state="who"
        ),
    ):
        with pytest.raises(ValueError, match=f"{column} isn't zero for everybody"):
            call()


def test_who_only_refuses_what_it_cannot_check(who_table):
    weights = [2.0] * len(who_table)
    for column in report.SELF_EMPLOYED_AMOUNTS:
        with pytest.raises(ValueError, match=f"has no .'{column}'"):
            report.work_income_totals(
                who_table.drop(columns=column), weights, state="who"
            )
    # The corrections may change nobody's tax.
    changed = who_table.copy()
    changed[[report.TAX, report.TAX_BEFORE_CREDIT]] += 1.0
    with pytest.raises(ValueError, match="change somebody's tax"):
        report.work_income_totals(changed, weights, state="who")
    # The comparison has to be of the same build.
    holdouts, diagnostics = _who_documents(who_table)
    (row,) = (
        row
        for row in holdouts["comparisons"]
        if row["measure"] == report.SELF_EMPLOYMENT
    )
    row["model"] = 5.0
    with pytest.raises(ValueError, match="fpb_net_mixed_income holds self-employment"):
        report.comparison_rows(holdouts, diagnostics, who_table, state="who")


def test_the_state_is_told_and_never_guessed(who_table, person):
    """A column that is missing, or one too many, stops both functions."""

    def calls(table, state):
        weights = [2.0] * len(table)
        return (
            lambda: report.work_income_totals(
                table, weights, internal=True, state=state
            ),
            lambda: report.comparison_rows(
                {"comparisons": []}, {"comparisons": []}, table, state=state
            ),
        )

    for call in (*calls(who_table, "who"), *calls(person, "off")):
        call()
    bare = who_table.drop(columns=builder.MAIN_WORK_FLAG)
    for call in calls(bare, "who"):
        with pytest.raises(ValueError, match="has no .'self_employed_main_work'"):
            call()
    for call in calls(person, "who"):
        with pytest.raises(ValueError, match="The state is 'who', but"):
            call()
    # Any column of the step gives it away, not only the flag.
    for name in builder.SELF_READERS:
        for call in calls(person.assign(**{name: 0}), "off"):
            with pytest.raises(ValueError, match=f"state is 'off'.*'{name}'"):
                call()
    for call in calls(who_table, "income"):
        with pytest.raises(ValueError, match="The state is 'income', but"):
            call()
    for state in (None, "Who"):
        for call in calls(person, state):
            with pytest.raises(ValueError, match="The state must be 'off' or 'who'"):
                call()
    with pytest.raises(TypeError):
        report.work_income_totals(person, [2.0] * 3)
    with pytest.raises(TypeError):
        report.comparison_rows({"comparisons": []}, {"comparisons": []}, person)


def test_a_build_without_the_step_may_have_no_self_employment(person):
    """Zero for everybody is a possible answer, and says nothing about the state."""
    # The graph calls nobody without a profit self-employed as a main activity.
    person[builder.SECONDARY] = True
    for name in (
        report.SELF_EMPLOYMENT,
        report.SELF_EMPLOYED,
        report.CONTRIBUTION_BEFORE,
        report.COSTS,
    ):
        person[name] = 0.0
    totals = report.work_income_totals(person, [2.0] * 3, internal=True, state="off")
    assert totals["self_employed_contributions"]["value"] == 0
    assert totals["mean_pay_per_person_with_pay"]["value"] == 40_000
    made = {
        "name": "fpb_net_mixed_income",
        "measure": report.SELF_EMPLOYMENT,
        "comparator": 100.0,
        "model": 0.0,
        "difference": -100.0,
        "ratio": 0.0,
    }
    (row,) = report.comparison_rows(
        {"comparisons": [made]}, {"comparisons": []}, person, state="off"
    )
    assert (row["modelled"], row["ratio"]) == (0, 0)
