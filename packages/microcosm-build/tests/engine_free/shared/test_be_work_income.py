"""Belgium's contribution and income tax nodes, which the pay switch turns on.

The package keeps the switch on. Each test changes copies, never the package.
"""

import json
import tarfile
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport.artifact_types import CALIBRATION_PREPARATION_TYPE
from microcosm.build.transport.column_kernels import CONCEPTS_ENCODE, GROUP_COLUMNS
from microcosm.build.transport.compose import (
    TransportGraphConfig,
    compose_transport_graph,
    load_transport_spec,
)
from microcosm.build.transport.evidence_contract import closure_partition
from microcosm.build.transport.target_kernels import CALIBRATION_PREPARE
from microcosm.frame.adapters.axiom_input_surface import load_axiom_input_surface
from microcosm.frame.concept_mapping import ConceptMapping
from microcosm.frame.input_closure import InputClosure
from microcosm.graph import (
    ArtifactOutput,
    Graph,
    KernelContext,
    Node,
    Owned,
    Slice,
    SourceRef,
    StructuralDelta,
    compile_graph,
)
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.be_pay_off import serve, turn_pay_off
from test_support.microcosm_build.be_pensions_on import turn_pensions_on
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder

SURFACE = load_axiom_input_surface(
    paths_for("microcosm-frame").tests / "fixtures/axiom_input_surfaces/be.json"
)
MODULES = (
    paths_for("microcosm-build").tests / "fixtures/be_rulespec_bound_modules.tar.gz"
)
DECISIONS = (
    paths_for("microcosm-build").tests / "fixtures/be_work_income_decisions.json"
)
TAX = "be/statutes/income_tax/individual/self_employed_oracle_pipeline.yaml"
WORK_NODES = [
    "be.work.flags",
    "be.work.rate_bands",
    "be.work.rates",
    "be.encode.work",
    "be.rules.worker_contributions",
    "be.rules.self_employed_contributions",
    "be.rules.individual_income_tax",
]
READ = builder.read
#: The packaged files that hold the income rules beside the family-benefit ones.
RULES_FILES = ("axiom_rules_bindings", "axiom_input_closure", "checks")


@pytest.fixture
def merged():
    """The packaged rules files, and what the builder makes from the package."""
    return {f"{name}.json": READ(name) for name in RULES_FILES} | builder.documents()


def _nodes(documents):
    return {row["id"]: row for row in documents["transport_graph.json"]["nodes"]}


def _income_parts(bindings, closure, mapping):
    """The income rules in three documents. The rows are the documents' own."""
    return {
        "periods": bindings["periods"],
        "bindings": builder.other_bindings(bindings),
        "entries": [row for row in closure["entries"] if row["entity"] != "Child"],
        "mapping_bindings": [
            row
            for row in mapping["bindings"]
            if row["engine_input"] == builder.REFERENCE_PAY
        ],
    }


def _income_file():
    return _income_parts(
        READ("axiom_rules_bindings"),
        READ("axiom_input_closure"),
        json.loads(builder.MAPPING.read_text()),
    )


def test_switch_off_leaves_the_income_rules_out(monkeypatch, tmp_path):
    names = {name for row in _income_file()["bindings"] for name in row["variables"]}
    assert len(names) == 8
    off = turn_pay_off(monkeypatch, tmp_path)
    documents = builder.documents()
    assert set(documents) == {"transport_graph.json", "concept_mapping.json"}
    assert _nodes(documents).keys().isdisjoint(WORK_NODES)
    counts = [
        len(off["axiom_rules_bindings"]["bindings"]),
        len(off["axiom_input_closure"]["entries"]),
        len(documents["concept_mapping.json"]["bindings"]),
    ]
    assert counts == [11, 170, 109]
    (check,) = (
        row for row in off["checks"]["checks"] if row["id"] == "formula_owned_export"
    )
    assert len(check["parameters"]["formula_owned_columns"]) == 15
    for resource in RULES_FILES:
        assert not any(name in json.dumps(off[resource]) for name in names)


def test_switch_on_runs_every_income_node(merged):
    nodes = _nodes(merged)
    ids = list(nodes)
    start = ids.index("be.work.flags")
    assert ids[start - 1] == "be.earnings.cents"
    assert ids[start : start + 7] == WORK_NODES
    assert {nodes[name]["population"] for name in WORK_NODES} == {"be.family_benefits"}
    assert len(merged["axiom_rules_bindings.json"]["bindings"]) == 14
    assert len(merged["axiom_input_closure.json"]["entries"]) == 170 + 83
    (check,) = (
        row
        for row in merged["checks.json"]["checks"]
        if row["id"] == "formula_owned_export"
    )
    assert len(check["parameters"]["formula_owned_columns"]) == 15 + 8
    assert [len(item["columns"]) for item in nodes["be.encode.work"]["inputs"]] == [
        6,
        1,
    ]
    assert len(nodes["be.encode.work"]["outputs"]) == 46 + 11


@pytest.mark.parametrize("amounts", [False, True], ids=["who", "amounts and tax"])
def test_the_pension_step_adds_its_own_binding_only_with_tax(
    monkeypatch, tmp_path, merged, amounts
):
    """The three income bindings, their roots and their nodes stay as they are."""
    turn_pensions_on(monkeypatch, tmp_path, amounts)
    made = {**merged, **builder.documents()}
    before = {row["id"]: row for row in merged["axiom_rules_bindings.json"]["bindings"]}
    after = {row["id"]: row for row in made["axiom_rules_bindings.json"]["bindings"]}
    added = ["pensioner_tax"] if amounts else []
    assert list(after) == [*before, *added]
    assert {name: after[name] for name in before} == before
    others = builder.other_bindings(made["axiom_rules_bindings.json"])
    assert [row["root_input_count"] for row in others] == [4, 20, 59] + [99] * amounts
    entries = made["axiom_input_closure.json"]["entries"]
    assert len(entries) == 170 + 83 + 86 * amounts
    nodes, old = _nodes(made), _nodes(merged)
    for name in WORK_NODES[4:]:
        assert nodes[name] == old[name]
    new = nodes["be.encode.work"]
    assert new["params"]["rulespec_paths"] == [row["rulespec_path"] for row in others]
    # The tax adds 12 defaults of its own and 41 for rules that nobody runs. The rest
    # of what its file reads is encoded already, or comes from another node.
    names = {item["column"] for item in new["outputs"]}
    assert len(names - {i["column"] for i in old["be.encode.work"]["outputs"]}) == (
        53 if amounts else 0
    )


def test_switch_on_says_who_set_the_income_defaults(merged):
    """The packaged texts credit Max's ruling and count one group of modules."""
    closure = merged["axiom_input_closure.json"]
    defaults = [row for row in closure["entries"] if row["class"] == "defaulted"]
    family = sum(row["entity"] == "Child" for row in defaults)
    assert (len(defaults), family) == (212, 145)
    assert closure["status"].startswith(
        "This closure holds 212 defaults from two sources. The Belgium session set "
        "the 67 defaults of the three income modules: BE-MC13 doesn't cover them, "
        "and Max hasn't ruled on them. The rest of this text covers only the eleven "
        "family-benefit modules and their 145 defaults: "
    )
    # test_be_axiom_input_closure holds packaged defaults to these lengths.
    assert all(len(row["reason"]) > 40 for row in defaults)
    assert all(len(row["citation"]) > 20 for row in defaults)
    # Each text was written for the family-benefit modules alone. So each opens by
    # counting the income modules, then says that the rest leaves them out. The
    # family-benefit text still follows to its own last words.
    bindings = merged["axiom_rules_bindings.json"]
    for text, opening, ending in (
        (
            closure["status"],
            "This closure holds 212 defaults from two sources.",
            "2025 graph binds that module. The family-benefit graph stages all 145 declared defaults.",
        ),
        (
            closure["description"],
            "This closure covers fourteen modules.",
            "the document Max rules on; it is kept with the port's notes, outside this repository.",
        ),
        (
            bindings["description"],
            "This file binds fourteen modules.",
            "in September 2025. axiom_input_closure.json closes every Child root of these modules.",
        ),
        (
            bindings["period_note"],
            "There are two period labels.",
            "supplement and the Flemish participation supplement) or any birth or adoption premium.",
        ),
        (
            bindings["rulespec"]["verification"],
            "This check covers fourteen modules.",
            "the pin, and each of the eleven bound modules' SHA-256 at the pin equals the surface's.",
        ),
        (
            bindings["input_surface"]["notes"],
            "The root_input_count of the three income modules counts",
            "is the size of each module's canonical input surface, all of it on Child.",
        ),
    ):
        assert text.startswith(opening) and text.endswith(ending)
        first, found, _ = text.partition("he rest of this text")
        assert "three income" in first and found, opening


def test_the_graph_says_pay_is_off_only_while_it_is(monkeypatch, tmp_path):
    pending = READ("transport_graph")["pending_outputs"]
    assert not any("d4552" in line or "raw US dollars" in line for line in pending)
    assert any("Pay is mapped to RSZ's 2025 pay classes" in line for line in pending)
    turn_pay_off(monkeypatch, tmp_path)
    off = builder.documents()["transport_graph.json"]["pending_outputs"]
    assert any(line.startswith("Pay is off: its rows are parked.") for line in off)
    assert not any("Pay is mapped" in line for line in off)


def test_income_file_closes_every_root_of_its_modules(merged):
    income = _income_file()
    assert [row["root_input_count"] for row in income["bindings"]] == [4, 20, 59]
    rows = merged["axiom_rules_bindings.json"]["bindings"]
    modules = {row["id"]: SURFACE.modules[row["rulespec_path"]] for row in rows}
    assert {row["id"]: row["sha256"] for row in rows} == {
        name: module.sha256 for name, module in modules.items()
    }
    nodes = _nodes(merged)
    result = closure_partition(
        InputClosure.from_dict(merged["axiom_input_closure.json"]),
        ConceptMapping.from_dict(merged["concept_mapping.json"]),
        rows,
        {name: dict(module.inputs) for name, module in modules.items()},
        module_sha256={name: module.sha256 for name, module in modules.items()},
        module_imports={row["id"]: row["imports_declared"] for row in rows},
        mapped_entities=merged["axiom_rules_bindings.json"]["entity_names"].values(),
        frame_columns={
            item["entity"]: frozenset(item["columns"])
            for item in nodes["be.evidence.input_closure"]["inputs"]
        },
        entity_names=merged["axiom_rules_bindings.json"]["entity_names"],
    )
    assert result["check"] == []
    for row in result["modules"]:
        for name in ("gap", "unexpected", "unmapped_entity", "frame_missing"):
            assert row[name] == [], (row["binding"], name)


@pytest.mark.parametrize(
    "name",
    [
        "belgium_pit_article_23_worker_remuneration",
        "belgium_pit_article_132_child_count",
        "belgium_pit_taxpayer_disability_count",
        "belgium_employee_social_security_contribution_base",
    ],
)
def test_closure_refuses_a_default_for_a_mapped_input(merged, name):
    closure = merged["axiom_input_closure.json"]
    (entry,) = (row for row in closure["entries"] if row["input"] == name)
    del entry["encoded_by"]
    entry.update({"class": "defaulted", "value": 0, "reason": "r", "citation": "c"})
    entry["new_default"] = True
    problems = InputClosure.from_dict(closure).check(
        ConceptMapping.from_dict(merged["concept_mapping.json"]), SURFACE
    )
    assert any(
        name in problem and "bound by the mapping but closed as defaulted" in problem
        for problem in problems
    )


def _refuse_documents(monkeypatch, tmp_path, mutate, message):
    """Change the income rules in copies of the packaged files, then build."""
    documents = {
        "axiom_rules_bindings": READ("axiom_rules_bindings"),
        "axiom_input_closure": READ("axiom_input_closure"),
        "mapping": json.loads(builder.MAPPING.read_text()),
    }
    mutate(_income_parts(*documents.values()))
    serve(monkeypatch, tmp_path, documents)
    with pytest.raises(ValueError, match=message):
        builder.documents()


def _entry(income, name, path=TAX):
    return next(
        row
        for row in income["entries"]
        if row["input"] == name and row["rulespec_path"] == path
    )


def _set_year(income):
    for row in income["bindings"]:
        row["period"] = "2026"
    income["periods"]["2026"] = {
        "kind": "calendar_year",
        "start": "2026-01-01",
        "end": "2026-12-31",
    }


def _check_suppliers(documents):
    builder.validate_other_bindings(
        documents["transport_graph.json"],
        documents["axiom_rules_bindings.json"],
        documents["axiom_input_closure.json"],
    )


def test_only_the_encoder_may_supply_a_household_default(merged):
    """No bound output reads these, so only this check would see a wrong value."""
    _check_suppliers(merged)
    names = [
        row["input"]
        for row in _income_file()["entries"]
        if row["entity"] == "Household"
    ]
    assert len(names) == 11 and "belgium_pit_spouse_a_taxable_income" in names
    for name in names:
        made = deepcopy(merged)
        nodes = _nodes(made)
        outputs, flags = nodes["be.encode.work"]["outputs"], nodes["be.work.flags"]
        (moved,) = (item for item in outputs if item["column"] == name)
        assert moved["entity"] == "household"
        outputs.remove(moved)
        with pytest.raises(ValueError, match=f"{name} needs exactly one supplier"):
            _check_suppliers(made)
        # EUR 42 from another node, where the closure declares a default of zero.
        declaration = json.loads(flags["params"]["declaration"])
        declaration["columns"].append(
            {"entity": "household", "column": name, "expression": 42.0}
        )
        flags["params"]["declaration"] = canonical_json(declaration).decode()
        flags["outputs"].append(moved)
        with pytest.raises(ValueError, match=f"{name} comes from be.work.flags"):
            _check_suppliers(made)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_set_year, "Income bindings must run for 2025"),
        (
            lambda income: income["mapping_bindings"][0]["transform"].update(
                factor=1.0
            ),
            "Reference pay must be pay x 260 / 224.1",
        ),
        (
            lambda income: _entry(
                income, "belgium_self_employed_article_14_index_factor"
            ).update(value=4.7),
            "Conflicting Belgian closure entries for "
            "belgium_self_employed_article_14_index_factor",
        ),
        (
            lambda income: _entry(income, builder.SECONDARY).update(
                node="be.work.rates"
            ),
            f"Conflicting Belgian closure entries for {builder.SECONDARY}",
        ),
        (
            lambda income: _entry(income, "belgium_pit_spouse_a_taxable_income").update(
                {"class": "encoded", "encoded_by": "graph_node"}
            ),
            "Unsupported Belgian closure entry",
        ),
        (
            lambda income: income["bindings"][0]["rule_dates"].update(
                last_day="2025-06-30"
            ),
            "worker_contributions runs 2025-01-01 to 2025-12-31",
        ),
        # Merging the income file used to refuse these two. The packaged checks do now.
        (
            lambda income: income["bindings"][0].update(
                id="brussels_family_benefits_basic_amounts"
            ),
            "The graph must run all eleven family-benefit bindings once",
        ),
        (
            lambda income: income["periods"].update(
                {"2025-09": income["periods"]["2025"]}
            ),
            "Family benefits must use the September 2025 calendar month",
        ),
    ],
    ids=[
        "year",
        "factor",
        "shared-value",
        "shared-node",
        "household",
        "rule-dates",
        "repeat",
        "period",
    ],
)
def test_income_rules_refusals(monkeypatch, tmp_path, mutate, message):
    _refuse_documents(monkeypatch, tmp_path, mutate, message)


def test_switch_on_needs_the_income_rules(monkeypatch, tmp_path):
    bindings = READ("axiom_rules_bindings")
    bindings["bindings"] = builder.family_benefit_bindings(bindings)
    serve(monkeypatch, tmp_path, {"axiom_rules_bindings": bindings})
    with pytest.raises(ValueError, match="no income binding is declared"):
        builder.documents()


@pytest.mark.parametrize(
    ("year", "age"), [(2025, 65), (2026, 66), (2030, 66), (2031, 67), (2040, 67)]
)
def test_pension_age_follows_the_birth_cohort(year, age):
    assert builder.pension_age_threshold(year) == age


def _people(rows):
    """rows: age, pay, nonfarm profit, farm profit, commune, region."""
    count = len(rows)
    age, pay, nonfarm, farm, commune, region = map(list, zip(*rows, strict=True))
    ids = np.arange(1, count + 1)
    return {
        "person": pd.DataFrame(
            {
                "person_id": ids,
                "person_household_id": ids,
                "age": np.array(age, "int64"),
                "employment_income": np.array(pay, float),
                "nonfarm_self_employment_income": np.array(nonfarm, float),
                "farm_self_employment_income": np.array(farm, float),
                "commune_nis": pd.array(commune, "string"),
                "region_nuts1": pd.array(region, "string"),
                "has_disability": np.zeros(count, bool),
                "parent_1_person_id": pd.array([None] * count, "Int64"),
                "parent_2_person_id": pd.array([None] * count, "Int64"),
            }
        ),
        "household": pd.DataFrame(
            {
                "household_id": ids,
                "source_household_id": pd.array(ids.astype(str), "string"),
            }
        ),
    }


_KERNELS = {
    "transport.group_columns@1": GROUP_COLUMNS,
    "calibration.prepare@1": CALIBRATION_PREPARE,
    "concepts.encode@1": CONCEPTS_ENCODE,
}
_IDS = {"person": ["person_id", "person_household_id"], "household": ["household_id"]}


def _run(row, tables, documents):
    """Run one declared node on in-memory tables and add its columns to them."""
    params = {}
    for name, value in row["params"].items():
        if isinstance(value, dict):
            raw = canonical_json(documents[f"{value['resource']}.json"])
            value = (
                raw.decode() if value["encoding"] == "json" else sha256(raw).hexdigest()
            )
        params[name] = tuple(value) if isinstance(value, list) else value
    prepares = row["kernel"] == "calibration.prepare@1"
    node = Node(
        row["id"],
        row["kernel"],
        population=row["population"],
        params=params,
        inputs=tuple(Slice(i["entity"], tuple(i["columns"])) for i in row["inputs"]),
        outputs=tuple(
            Owned(o["entity"], o["column"], o["dtype"]) for o in row["outputs"]
        ),
        artifact_outputs=(ArtifactOutput("preparation", CALIBRATION_PREPARATION_TYPE),)
        if prepares
        else (),
    )
    result = _KERNELS[row["kernel"]].run(
        KernelContext(
            node=node,
            tables={
                item["entity"]: tables[item["entity"]][
                    [*_IDS[item["entity"]], *item["columns"]]
                ].copy()
                for item in row["inputs"]
            },
            weights={},
            strata=pd.Series([], dtype=object),
            params=node.params,
            rng=np.random.default_rng(0),
            sources={},
            artifacts={},
        )
    )
    declared = {(o["entity"], o["column"]): o["dtype"] for o in row["outputs"]}
    assert set(result.columns) == set(declared)
    for (entity, name), values in result.columns.items():
        assert str(values.dtype) == declared[entity, name], name
        tables[entity][name] = np.asarray(values)


def _supply(rows, documents, receipt="all_past_pension_age"):
    """Nodes 4 to 7 on in-memory people."""
    tables = _people(rows)
    nodes = _nodes(documents)
    for row in (
        builder.work_flags_node(2025, receipt),
        *(nodes[name] for name in WORK_NODES[1:4]),
    ):
        _run(row, tables, documents)
    return tables


A = ("11001", "BE2")  # Aartselaar


def test_flags(merged):
    rows = [
        (64, 0, 0, 0, *A),
        (65, 0, 0, 0, *A),
        (66, 10_000, 5_000, 0, *A),
        (40, 40_000, 20_000, 0, *A),
        (40, 0, 0, 25_000, *A),
        (40, 0, 3_000, -3_000, *A),
        (40, 0, 3_000, -4_000, *A),
        (40, 0, 0, 0, *A),
    ]
    person = _supply(rows, merged)["person"]
    assert list(person[builder.PENSION_AGE]) == [False, True, True] + [False] * 5
    assert list(person[builder.RECEIPT]) == [False, True, True] + [False] * 5
    assert list(person[builder.SECONDARY]) == [
        True,
        False,
        False,
        True,
        False,
        True,
        True,
        True,
    ]
    assert list(person["people_with_pay"]) == [0, 0, 1, 1, 0, 0, 0, 0]
    person = _supply(rows, merged, "none")["person"]
    assert not person[builder.RECEIPT].any()
    assert list(person[builder.SECONDARY])[:3] == [True, True, True]


def test_rates_reach_every_commune_and_region(merged):
    rates = builder.read(builder.RATES)
    (schedule,) = (r for r in rates["communal"] if r["income_year"] == 2025)
    published = {row["commune_nis"]: row["rate"] for row in schedule["rows"]}
    assert len(published) == 565 and published["31043"] == "0"
    rows = [(40, 0, 0, 0, code, "BE2") for code in published]
    rows += [(40, 0, 0, 0, "11001", region) for region in builder.REGIONS]
    person = _supply(rows, merged)["person"]
    assert person[builder.COMMUNAL_RATE].tolist()[:565] == [
        pytest.approx(float(rate) / 100) for rate in published.values()
    ]
    assert person[builder.REGIONAL_RATE].tolist()[565:] == [0.32591, 0.33257, 0.33257]


@pytest.mark.parametrize("place", [("99999", "BE2"), ("11001", "BE4")])
def test_an_unknown_commune_or_region_is_refused(merged, place):
    with pytest.raises(ValueError, match="outside its declared domain"):
        _supply([(40, 0, 0, 0, *place)], merged)


def test_encoded_inputs(merged):
    person = _supply([(40, 40_000, 3_000, -5_000, *A)], merged)["person"].iloc[0]
    assert person[builder.REFERENCE_PAY] == pytest.approx(46_407.8536, abs=1e-4)
    assert person["belgium_employee_social_security_contribution_base"] == 40_000
    assert person["belgium_pit_article_23_worker_remuneration"] == 40_000
    assert person["belgium_self_employed_gross_professional_income"] == -2_000
    assert person["belgium_self_employed_article_14_index_factor"] == 4.639439281617473
    assert person[
        "belgium_pit_self_employment_actual_professional_expenses_are_justified"
    ]


def test_reference_pay_follows_the_run(merged):
    mapping = merged["concept_mapping.json"]
    changed = builder.reference_pay_mapping(mapping, "256.1")
    factors = {
        row["transform"]["factor"]
        for row in changed["bindings"]
        if row["engine_input"] == builder.REFERENCE_PAY
    }
    assert factors == {260 / 256.1}
    assert builder.reference_pay_mapping(changed, "224.1") == mapping


#: 2025 law, communal 7.17%, regional 33.257% unless the region is BE1, and
#: reference pay = pay x 260 / 224.1. Rows: the person; contribution before the
#: bonus, bonus, contribution after; self-employed contribution; state,
#: regional, local and final tax. Every figure is the pinned engine's.
#: The final tax of every row with a bonus carries the credit errors in
#: rulespec-be#162, so it will move when that module is fixed.
_CASES = {
    "pay 40,000": (
        (40, 40_000, 0, 0, *A),
        (5_228.00, 0, 5_228.00, 0, 4_775.29, 1_588.12, 456.26, 6_819.66),
    ),
    "pay 40,000 in Brussels": (
        (40, 40_000, 0, 0, "21001", "BE1"),
        (5_228.00, 0, 5_228.00, 0, 4_775.29, 1_556.31, 453.98, 6_785.58),
    ),
    "pay 24,000": (
        (40, 24_000, 0, 0, *A),
        (3_136.80, 2_911.40, 225.40, 0, 1_472.60, 489.74, 140.70, 845.15),
    ),
    "pay 30,000 and profit 20,000": (
        (40, 30_000, 20_000, 0, *A),
        (3_921, 1_071.78, 2_849.22, 4_100, 7_570.98, 2_517.88, 723.37, 10_451.85),
    ),
    "pay 30,000 and a loss of 5,000": (
        (40, 30_000, -5_000, 0, *A),
        (3_921, 1_071.78, 2_849.22, 0, 996.34, 331.35, 95.20, 1_062.51),
    ),
    "farm profit 25,000": (
        (40, 0, 0, 25_000, *A),
        (0, 0, 0, 5_125, 2_082.07, 692.43, 198.93, 2_973.43),
    ),
    "aged 66, profit 5,000": (
        (66, 0, 5_000, 0, *A),
        (0, 0, 0, 735, 0, 0, 0, 0),
    ),
    # 1,025.00 if the secondary flag ignored the pension.
    "aged 66, pay 10,000, profit 5,000": (
        (66, 10_000, 5_000, 0, *A),
        (1_307, 1_307, 0, 735, 66.60, 22.15, 6.36, -591.58),
    ),
    "no income": ((40, 0, 0, 0, *A), (0,) * 8),
}


def _engine_rules(tables, documents, rulespec):
    dense = pytest.importorskip("axiom_rules_engine.dense")
    results = {}
    for row in _income_file()["bindings"]:
        program = dense.CompiledDenseProgram.from_file(
            rulespec / row["rulespec_path"], rulespec_roots=[rulespec], entity="Person"
        )
        short = {
            name: name.split("#")[-1].removeprefix("input.")
            for name in (*program.root_inputs, *program.output_names)
        }
        (inputs,) = _nodes(documents)[f"be.rules.{row['id']}"]["inputs"]
        assert {short[name] for name in program.root_inputs} == set(inputs["columns"])
        ran = program.execute_f64(
            period_kind="calendar_year",
            start="2025-01-01",
            end="2025-12-31",
            inputs={
                name: tables["person"][short[name]].to_numpy()
                for name in program.root_inputs
            },
            outputs=[n for n in program.output_names if short[n] in row["variables"]],
        )
        results |= {short[n]: np.asarray(v, float) for n, v in ran["outputs"].items()}
    order = [name for row in _income_file()["bindings"] for name in row["variables"]]
    return np.column_stack([results[name] for name in order])


@pytest.fixture
def rulespec(tmp_path):
    pytest.importorskip("axiom_rules_engine")
    with tarfile.open(MODULES) as archive:
        archive.extractall(tmp_path / "rulespec-be", filter="data")
    return tmp_path / "rulespec-be"


def test_real_engine_rule_table(merged, rulespec):
    """Local only: CI installs no engine, so it skips this."""
    tables = _supply([person for person, _ in _CASES.values()], merged)
    tables["person"][builder.COMMUNAL_RATE] = 0.0717
    actual = _engine_rules(tables, merged, rulespec)
    expected = np.array([amounts for _, amounts in _CASES.values()], float)
    assert actual == pytest.approx(expected, abs=0.005)


def test_real_engine_without_a_pension(merged, rulespec):
    """Local only. The other pension case, for the two people it changes.

    The second final tax also carries rulespec-be#162.
    """
    people = [(66, 0, 5_000, 0, *A), (66, 10_000, 5_000, 0, *A)]
    tables = _supply(people, merged, "none")
    tables["person"][builder.COMMUNAL_RATE] = 0.0717
    actual = _engine_rules(tables, merged, rulespec)
    assert actual[:, 3] == pytest.approx([3_486.82, 1_025.00], abs=0.005)
    assert actual[:, -1] == pytest.approx([0, -669.28], abs=0.005)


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
    }
    bindings = spec["resources"]["axiom_rules_bindings"]["bindings"]
    graph = compose_transport_graph(
        spec,
        TransportGraphConfig(
            engine_refs={row["id"]: f"test:{row['id']}" for row in bindings},
            create_outputs=tuple(
                Owned(entity, column, dtypes.get(column, "float64"))
                for entity, column in sorted(read - made)
            ),
        ),
    )
    return compile_graph(graph)


def _calibration_ancestors(compiled, calibration="be.calibrate"):
    ancestors, waiting = set(), [calibration]
    while waiting:
        new = set(compiled.predecessors[waiting.pop()]) - ancestors
        ancestors |= new
        waiting += new
    return ancestors


def test_income_rules_compose_and_never_reach_the_weights(merged):
    """The shared activation check accepts the graph with the switch on."""
    compiled = _compose({}, merged)
    assert _calibration_ancestors(compiled).isdisjoint(WORK_NODES)


@pytest.mark.parametrize("onss", [False, True], ids=["packaged", "onss_too"])
def test_income_comparisons_compose_after_calibration(monkeypatch, tmp_path, onss):
    """Uses the shared kernel list as it is, so it fails without compose.py's line.

    ONSS worker contributions are parked until their 2025 figure is pinned. The
    second case shows that the graph takes them as it takes the others.
    """
    parked = "onss_worker_personal_contributions"
    compared = {
        "holdout_references": {
            "eurostat_d51a_c1_individual_income_tax",
            "fpb_net_mixed_income",
            *([parked] if onss else []),
        },
        "diagnostic_references": {
            "fpb_gross_wages_and_salaries",
            "rsz_pay",
            "rsz_people_with_pay",
        },
    }
    changed = {name: READ(name) for name in (*compared, "reference_selection")}
    if onss:
        (row,) = (
            row
            for row in changed["holdout_references"]["target_references"]
            if row["name"] == parked
        )
        row["metadata"]["activation_status"] = "active"
        held = changed["reference_selection"]["resources"]["holdout_references"]
        held["exempt"] = [row for row in held["exempt"] if row["name"] != parked]
    serve(monkeypatch, tmp_path, changed)
    made = builder.documents()
    nodes = _nodes(made)
    assert len(nodes) == 56
    comparisons = {f"be.{name}" for name in builder.COMPARISON_NODES.values()}
    assert comparisons <= nodes.keys()
    for resource, name in builder.COMPARISON_NODES.items():
        references = json.loads(nodes[f"be.{name}"]["params"]["references"])
        assert {row["name"] for row in references["target_references"]} == (
            compared[resource]
        )
    ancestors = _calibration_ancestors(_compose(changed, made))
    assert ancestors.isdisjoint({*WORK_NODES, *comparisons})
    # The builder's own guard sees the ancestors that the compiler does.
    graph = made["transport_graph.json"]
    assert builder.calibration_ancestors(graph) == ancestors | {"be.calibrate"}
    documents = {name: changed[name] for name in builder.COMPARISON_NODES}
    builder.check_comparison_ancestry(graph, documents)
    for resource, name in builder.COMPARISON_NODES.items():
        moved = deepcopy(graph)
        (row,) = (row for row in moved["nodes"] if row["id"] == f"be.{name}")
        row["population"] = "be.central"
        # First, so the refusal names it before the nodes that it reads.
        moved["nodes"].remove(row)
        moved["nodes"].insert(0, row)
        with pytest.raises(ValueError, match=f"selects or embeds {resource}"):
            builder.check_comparison_ancestry(moved, documents)


#: What be.encode.work writes from pay or profit.
PAY_AND_PROFIT_INPUTS = [
    "belgium_employee_social_security_contribution_base",
    "belgium_pit_article_23_worker_remuneration",
    "belgium_self_employed_gross_professional_income",
    builder.REFERENCE_PAY,
]


def _check_money_inputs(documents):
    builder.check_money_inputs(
        *(
            documents[f"{name}.json"]
            for name in (
                "transport_graph",
                "axiom_rules_bindings",
                "axiom_input_closure",
                "concept_mapping",
            )
        ),
        READ("money_normalization"),
    )


@pytest.mark.parametrize("name", PAY_AND_PROFIT_INPUTS)
@pytest.mark.parametrize(
    "node_id", ["be.work.flags", "be.gates.terminal", "be.export.prepare"]
)
def test_other_nodes_never_read_the_rules_pay_or_profit(merged, node_id, name):
    # As JSON, so the battery and the export stop sharing one list of columns.
    made = json.loads(json.dumps(merged))
    _check_money_inputs(made)
    columns = next(
        item["columns"]
        for item in _nodes(made)[node_id]["inputs"]
        if item["entity"] == "person"
    )
    columns.append("belgium_pit_article_132_child_count")
    _check_money_inputs(made)
    columns.append(name)
    with pytest.raises(ValueError) as error:
        _check_money_inputs(made)
    assert str(error.value) == (
        f"{node_id} must not read ['{name}']: these rules inputs hold pay or profit."
    )


def test_a_node_that_rewrites_a_rules_input_reads_it(merged):
    output = builder.owned("person", builder.REFERENCE_PAY, "float64")
    merged["transport_graph.json"]["nodes"].append(
        builder.node(
            "toy.rewriter",
            "transport.group_columns@1",
            population=builder.FAMILY_BENEFITS,
            outputs=[{**output, "rewrite": True}],
        )
    )
    with pytest.raises(ValueError, match="be.toy.rewriter must not read"):
        _check_money_inputs(merged)


def test_a_rewrite_waits_for_the_column_it_rewrites():
    """The builder's ancestors are the shared compiler's, on a graph it accepts."""

    def step(name, version, reads=(), writes=(), rewrites=()):
        return {
            "id": name,
            "kernel": "toy@1",
            "population": version,
            "inputs": [{"entity": "person", "columns": list(reads)}] if reads else [],
            "outputs": [
                *({"entity": "person", "column": name} for name in writes),
                *(
                    {"entity": "person", "column": name, "rewrite": True}
                    for name in rewrites
                ),
            ],
        }

    rows = [
        {
            "id": "made",
            "kernel": "toy@1",
            "sources": ["toy"],
            "outputs": [{"entity": "person", "column": "age"}],
        },
        step("first", "made", writes=["pay", "rent"]),
        {"id": "people", "kernel": "toy@1", "base": "made"},
        step("second", "people", rewrites=["pay"]),
        step("unrelated", "people", rewrites=["rent"]),
        step("fit", "people", reads=["pay"]),
    ]
    graph = {"endpoints": {"calibration": "fit"}, "nodes": rows}
    found = builder.calibration_ancestors(graph)
    assert found == {"made", "first", "people", "second", "fit"}
    structural = {"made": StructuralDelta.CREATE, "people": StructuralDelta.FILTER}
    compiled = compile_graph(
        Graph(
            "be",
            (SourceRef("toy", "toy"),),
            tuple(
                Node(
                    row["id"],
                    row["kernel"],
                    base=row.get("base"),
                    sources=tuple(row.get("sources", ())),
                    population=row.get("population"),
                    structural=structural.get(row["id"], StructuralDelta.NONE),
                    inputs=tuple(
                        Slice(item["entity"], tuple(item["columns"]))
                        for item in row.get("inputs", ())
                    ),
                    outputs=tuple(
                        Owned(
                            item["entity"],
                            item["column"],
                            "float64",
                            rewrite=item.get("rewrite", False),
                        )
                        for item in row.get("outputs", ())
                    ),
                )
                for row in rows
            ),
        )
    )
    assert _calibration_ancestors(compiled, "fit") | {"fit"} == found


def test_a_comparison_may_read_them_and_nothing_may_borrow_its_name(merged):
    reader = builder.node(
        builder.COMPARISON_NODES["holdout_references"],
        "takeup.compare@1",
        inputs=[builder.slice_("person", PAY_AND_PROFIT_INPUTS)],
    )
    merged["transport_graph.json"]["nodes"].append(reader)
    _check_money_inputs(merged)
    reader["kernel"] = "transport.group_columns@1"
    with pytest.raises(ValueError, match="work_income_holdouts must not read"):
        _check_money_inputs(merged)


def test_the_builder_refuses_a_new_reader_of_the_rules_pay(monkeypatch):
    made = builder.terminal_nodes
    reader = builder.node(
        "toy.reader",
        "transport.group_columns@1",
        population=builder.TERMINAL,
        inputs=[builder.slice_("person", [builder.REFERENCE_PAY])],
    )
    monkeypatch.setattr(builder, "terminal_nodes", lambda *a: [*made(*a), reader])
    with pytest.raises(ValueError, match="be.toy.reader must not read"):
        builder.documents()


def test_each_income_assumption_has_its_decision_record(merged):
    """Kept by hand, so a change to either assumption fails here first."""
    records = json.loads(DECISIONS.read_text())
    # The session decided the 260 days and the pension scenario. Max decided the pay
    # map, and so its 224.1.
    assert (records["decided_by"], records["policy_year"]) == ("Belgium session", 2025)
    reference, receipt = records["entries"]
    assert reference["decision"] == {
        "card": "d4552",
        "decided_by": "Max",
        "decided_on": "2026-12-23",
        "covers": "annual_factor",
    }
    assert "decision" not in receipt
    assert not any("open_with" in row for row in records["entries"])
    assert (reference["choice"], receipt["choice"]) == ("D1", "D2")
    assert all(row["scope"] and row["gap"] for row in (reference, receipt))
    value = reference["value"]
    assert reference["input"] == builder.REFERENCE_PAY
    assert merged["concept_mapping.json"] == builder.reference_pay_mapping(
        merged["concept_mapping.json"], value["annual_factor"], value["days"]
    )
    value = receipt["value"]
    assert receipt["input"] == builder.RECEIPT
    assert _nodes(merged)["be.work.flags"] == builder.work_flags_node(
        2025, value["receipt"]
    )
    assert builder.pension_age_threshold(2025) == value["pension_age_on_1_january"]
