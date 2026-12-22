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
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import report_be_work_income as report

FACTS = paths_for("microcosm-build").tests / "fixtures/be_work_income_comparators.jsonl"
#: Rows whose facts are in the fixture. The income tax row can't compile yet.
COMPARED = {
    "holdout_references": [
        "fpb_net_mixed_income",
        "onss_worker_personal_contributions",
    ],
    "diagnostic_references": ["fpb_gross_wages_and_salaries"],
}
PUBLISHED = {
    "fpb_net_mixed_income": 39_834_000_000,
    "onss_worker_personal_contributions": 21_671_032_608.14,
    "fpb_gross_wages_and_salaries": 240_536_000_000,
}


READ = builder.read


def _without(value, names):
    """A copy of an exemption document that drops the named rows."""
    if isinstance(value, dict):
        return {key: _without(item, names) for key, item in value.items()}
    if isinstance(value, list):
        return [
            _without(item, names)
            for item in value
            if not (isinstance(item, dict) and item.get("name") in names)
        ]
    return value


@pytest.fixture
def switch_on(monkeypatch):
    """Activate the five RSZ pay rows in copies; the package doesn't change."""
    references = READ("precal_references")
    names = set()
    for row in references["target_references"]:
        if row["metadata"].get("precal_use") == builder.PAY_USE:
            row["metadata"]["activation_status"] = "active"
            names.add(row["name"])
    changed = {
        "precal_references": references,
        "reference_selection": _without(READ("reference_selection"), names),
    }
    monkeypatch.setattr(
        builder,
        "read",
        lambda name: deepcopy(changed[name]) if name in changed else READ(name),
    )
    return changed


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
    documents = []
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
        document = _compare(row, person)
        assert {item["name"] for item in document["comparisons"]} == set(names)
        documents.append(document)
    rows = report.comparison_rows(*documents)
    # 1,000 x (10,000 - 500) + 2,000 x 20,000.
    model = 49_500_000
    for row in rows:
        published = PUBLISHED[row["name"]]
        assert row["published"] == pytest.approx(published, abs=0.01)
        assert row["modelled"] == pytest.approx(model)
        assert row["difference"] == pytest.approx(model - published)
        assert row["ratio"] == pytest.approx(model / published)
        assert row["label"] and row["overlaps"] and row["caveats"]
    assert [row["role"] for row in rows] == ["holdout"] * 2 + ["dependent diagnostic"]
    assert "reuses our inputs" in rows[-1]["label"]
    with pytest.raises(ValueError, match="has no report entry as a holdout"):
        report.comparison_rows(documents[1], documents[0])


def test_no_active_row_means_no_node(references):
    for document in references.values():
        for row in document["target_references"]:
            row["metadata"]["activation_status"] = "parked"
    assert builder.comparison_nodes(references, NOTHING_EXEMPT) == []


def test_an_active_exempt_row_is_refused(references):
    selection = builder.read("reference_selection")
    changed = deepcopy(references)
    (row,) = (
        row
        for row in changed["holdout_references"]["target_references"]
        if row["name"] == "eurostat_d51a_c1_individual_income_tax"
    )
    row["metadata"]["activation_status"] = "active"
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
def test_no_compared_row_is_active_while_the_switch_is_off(monkeypatch, resource):
    document = READ(resource)
    row = document["target_references"][0]
    row["metadata"]["activation_status"] = "active"
    monkeypatch.setattr(
        builder,
        "read",
        lambda name: deepcopy(document) if name == resource else READ(name),
    )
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
    """The tax row can't compile yet, so this passes a comparison made by hand."""
    made = {
        "name": "eurostat_d51a_c1_individual_income_tax",
        "measure": report.TAX,
        "comparator": 100.0,
        "model": 40.0,
        "difference": -60.0,
        "ratio": 0.4,
    }
    (row,) = report.comparison_rows({"comparisons": [made]}, {"comparisons": []})
    assert row["label"] == "income tax on work income, each person assessed alone"
    assert row["leaves_out"] == [
        "pensions, unemployment, sickness and other replacement income",
        "couples: the marital quotient and transfers between spouses",
        "children, dependants and disability",
        "movable income, savings, and regional reductions and credits",
        "the refundable credits for low self-employment income and for own funds",
        "part-time and part-year work, beyond one average number of paid days",
        "manual workers' 108% base and civil servants' lower rate",
        "the special social security contribution",
        "double holiday pay",
        "self-employed starters, students and helping spouses",
    ]
    assert any("rulespec-be#162" in text for text in row["caveats"])
    texts = json.dumps([report.ROWS, report.TOTALS, report.RUNS])
    assert "belgian income tax" not in texts.lower()


@pytest.fixture
def person():
    return pd.DataFrame(
        {
            "age": [40, 41, 12],
            "employment_income": [40_000.0, 0.0, 0.0],
            "people_with_pay": [1, 0, 0],
            report.BEFORE: [5_228.0, 0.0, 0.0],
            report.BONUS: [0.0, 0.0, 0.0],
            report.SELF_EMPLOYED: [0.0, 100.0, 50.0],
            report.SELF_EMPLOYMENT: [0.0, 500.0, 250.0],
            report.TAX: [6_819.66, 0.0, 10.0],
            "partner_person_id": pd.array([2, 1, None], "Int64"),
            "legal_marital_status": ["married", "married", "never_married"],
        }
    )


def test_totals_without_a_published_row(person):
    rows = report.work_income_totals(person, [2.0, 2.0, 2.0])
    assert rows.keys() == report.TOTALS.keys()
    assert all(row["label"] and row["caveats"] for row in rows.values())
    minimum = " ".join(rows["self_employed_contributions"]["caveats"])
    assert report.DONOR in minimum
    assert "EUR 3,486.82 in 2025, on any positive profit" in minimum
    assert "profit the donor puts on children" in minimum
    for name in ("partner_couples", "married_couples"):
        text = " ".join(rows[name]["caveats"])
        assert "Neither couple count sees legal cohabitation" in text
        assert "not bounds" in text
    totals = {name: row["value"] for name, row in rows.items()}
    assert totals["contributions_before_bonus_over_pay"] == pytest.approx(0.1307)
    assert totals["mean_pay_per_person_with_pay"] == 40_000
    assert totals["self_employed_contributions"] == 300
    assert totals["under_18"][report.SELF_EMPLOYMENT] == 500
    assert totals["partner_couples"] == totals["married_couples"] == 2


@pytest.mark.parametrize("column", ["employment_income", "people_with_pay"])
def test_a_table_without_pay_is_refused(person, column):
    person[column] = 0
    with pytest.raises(ValueError, match="holds no pay"):
        report.work_income_totals(person, [2.0, 2.0, 2.0])


_RUNS = {
    # Run: the documents it changes, and the days behind reference pay.
    "q4_classes": ({"precal_references.json"}, 260 / 224.1),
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
    # be.facts.precal runs before calibration, so only the pay rows may change.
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
        assert before == after
    mapping = changed.get("concept_mapping.json", main["concept_mapping.json"])
    assert {
        row["transform"]["factor"]
        for row in mapping["bindings"]
        if row["engine_input"] == builder.REFERENCE_PAY
    } == {factor}
    if differ == {"transport_graph.json"}:
        before, after = (
            {row["id"]: row for row in document["transport_graph.json"]["nodes"]}
            for document in (main, changed)
        )
        assert list(before) == list(after)
        assert [name for name in before if before[name] != after[name]] == [
            {
                "no_ageing": "be.money.normalize",
                "no_pension_receipt": "be.work.flags",
            }[run]
        ]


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
        assert "per 1% of workers" in report.RUNS[name]["caveat"]
    assert "bonus is too high" in report.RUNS["uneven_work_time"]["caveat"]
    assert "not bounds" in report.RUNS_BASIS


def test_a_run_needs_the_switch():
    with pytest.raises(ValueError, match="refused while the pay switch is off"):
        builder.run_documents("no_ageing")


def test_an_unknown_run_is_refused(switch_on):
    with pytest.raises(ValueError, match="Unknown pay run 'nope'"):
        builder.run_documents("nope")
