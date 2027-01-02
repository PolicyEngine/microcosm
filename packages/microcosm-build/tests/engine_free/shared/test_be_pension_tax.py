"""The income tax on Belgium's stand-in state pensions, which the package keeps off.

These tests switch it on in memory, as ``test_be_pensions`` does. The table of euro
amounts runs on the real rules engine. GitHub's checks have no engine and skip it, so
run it by hand: a skipped test is not a pass.
"""

from __future__ import annotations

import json
import re
import shutil
import tarfile
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from microcosm.build.transport.evidence_contract import closure_partition
from microcosm.frame.adapters.axiom_input_surface import load_axiom_input_surface
from microcosm.frame.concept_mapping import ConceptMapping
from microcosm.frame.input_closure import InputClosure
from test_support.microcosm_build import be_pensions_on as on
from test_support.microcosm_build import be_self_employment_on as self_on
from test_support.microcosm_build.be_income_engines import real_engines, run_node
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

READ = builder.read
SURFACE = load_axiom_input_surface(
    paths_for("microcosm-frame").tests / "fixtures/axiom_input_surfaces/be.json"
)
MODULES = (
    paths_for("microcosm-build").tests / "fixtures/be_rulespec_bound_modules.tar.gz"
)
P = "be/statutes/income_tax/individual/pensioner_pit_oracle_pipeline.yaml"
S = "be/statutes/income_tax/individual/self_employed_oracle_pipeline.yaml"
RUN_1 = "be.rules.pensioner_tax_before_reductions"
RUN_2 = "be.rules.pensioner_tax"
SHARE = "belgium_pit_pensioner_article_153_tax_share_attributable_to_pension_income"
TAX_BEFORE = "belgium_pit_pensioner_tax_after_tax_free_amount"
NET_PENSION = "belgium_pit_pensioner_net_pension"
TAXABLE = "belgium_pit_pensioner_taxable_income"
WITHHELD = "belgium_pit_pensioner_annual_social_withholding"
CREDITS = "belgium_pit_pensioner_replacement_reduction_after_limits"
STATE_TAX = "belgium_pit_pensioner_reduced_state_tax_after_autonomy_factor"
LOCAL_TAX = "belgium_pit_pensioner_local_additional_tax"
TAX_P = "belgium_pit_pensioner_federal_and_local_tax_before_withholding"
TAX_S = "belgium_pit_self_employment_federal_regional_and_local_tax_before_withholding"
RATE = "belgium_pit_pensioner_communal_additional_tax_rate"
RUN_1_VARIABLES = [TAX_BEFORE, NET_PENSION, TAXABLE, WITHHELD]
RUN_2_VARIABLES = [CREDITS, STATE_TAX, LOCAL_TAX, TAX_P]
#: The inputs that no closure entry may hold: Belgium's graph has no Family entity.
FAMILY = [
    "belgium_complementary_pension_capital_paid_after_1996",
    "belgium_pension_solidarity_article_68_index_factor",
    "belgium_pension_solidarity_beneficiary_has_family_charge",
    "belgium_pension_solidarity_capital_pensions_fictive_monthly_rent",
    "belgium_pension_solidarity_monthly_gross_complementary_pensions",
    "belgium_pension_solidarity_monthly_gross_legal_pensions",
    "belgium_pension_solidarity_nonmonthly_periodic_pensions_monthly_equivalent",
    "belgium_rd33_beneficiary_has_family_charge",
    "belgium_rd33_floor_revaluation_factor",
    "belgium_rd33_invalidity_paid_days",
    "belgium_rd33_monthly_invalidity_indemnities",
    "belgium_rd33_monthly_prepension_and_complementary_indemnity",
    "belgium_rd33_prepension_floor_fraction",
]
OWN_DEFAULTS = {
    "belgium_pit_pensioner_beneficiary_has_family_charge": False,
    "belgium_pit_pensioner_receives_survivor_pension_or_transition_allowance": False,
    "belgium_pit_pensioner_agglomeration_additional_tax_rate": 0.0,
    "belgium_pit_replacement_article_151_older_unemployed_with_seniority_supplement": False,
    "belgium_pit_replacement_annual_gross_unemployment_benefit": 0.0,
    "belgium_pit_replacement_annual_gross_sickness_benefit": 0.0,
    "belgium_pit_replacement_annual_gross_invalidity_benefit": 0.0,
    "belgium_pit_replacement_annual_invalidity_social_withholding": 0.0,
    "belgium_pit_replacement_article_153_tax_share_attributable_to_unemployment_benefits": 0.0,
    "belgium_pit_replacement_article_153_tax_share_attributable_to_sickness_invalidity_indemnities": 0.0,
    "belgium_pit_replacement_article_154_first_twelve_month_maximum_unemployment_benefit": 0.0,
    "belgium_pit_replacement_article_154_mixed_replacement_excess_rate": 0.90,
}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The documents read with both switches on, and those that the builder makes."""
    with pytest.MonkeyPatch.context() as patch:
        changed = on.turn_pensions_on(patch, tmp_path_factory.mktemp("on"), True)
        return deepcopy(changed), builder.documents()


@pytest.fixture(scope="module")
def composed(made):
    return on.compose(*made)


def _nodes(graph):
    return {row["id"]: row for row in graph["nodes"]}


def _parked():
    return json.loads((builder.ROOT / "tools/be_legal_pensions.json").read_text())


# ---------------------------------------------------------------------------
# The parked declarations
# ---------------------------------------------------------------------------


def test_the_file_binds_one_module_for_two_runs():
    parked = _parked()
    (binding,) = parked["bindings"]
    assert (binding["id"], binding["rulespec_path"]) == ("pensioner_tax", P)
    assert binding["sha256"] == parked["rulespec_paths"][P] == SURFACE.modules[P].sha256
    assert binding["variables"] == [*RUN_1_VARIABLES, *RUN_2_VARIABLES]
    assert (
        binding["root_input_count"]
        == 99
        == sum(len(names) for names in SURFACE.modules[P].inputs.values())
    )
    assert parked["runs"] == {
        "pensioner_tax": [
            {"node": RUN_1, "variables": RUN_1_VARIABLES, "left_out_inputs": [SHARE]},
            {"node": RUN_2, "variables": RUN_2_VARIABLES, "left_out_inputs": []},
        ]
    }
    # Everything else is today's income tax binding.
    (today,) = (
        row
        for row in READ("axiom_rules_bindings")["bindings"]
        if row["id"] == "individual_income_tax"
    )
    changed = {key for key in {*today, *binding} if today.get(key) != binding.get(key)}
    assert changed == {
        "id",
        "rulespec_path",
        "sha256",
        "variables",
        "root_input_count",
        "notes",
    }
    assert "WORKAROUND" in binding["notes"]


def test_the_86_entries_follow_their_rules():
    """The counts and values come from the brief, and the rest from today's tax file."""
    entries = _parked()["entries"]
    assert len(entries) == 86
    assert {row["rulespec_path"] for row in entries} == {P}
    theirs = {
        (row["entity"], row["input"]): row
        for row in READ("axiom_input_closure")["entries"]
        if row["rulespec_path"] == S
    }
    people = {row["input"]: row for row in entries if row["entity"] == "Person"}
    homes = {row["input"]: row for row in entries if row["entity"] == "Household"}
    assert set(people) == set(SURFACE.modules[P].inputs["Person"])
    assert set(homes) == set(SURFACE.modules[P].inputs["Household"])
    assert (len(people), len(homes)) == (75, 11)
    for name, row in homes.items():
        assert row == {**theirs["Household", name], "rulespec_path": P}

    nodes = {
        name: row["node"]
        for name, row in people.items()
        if row.get("encoded_by") == "graph_node"
    }
    assert nodes == {
        "belgium_pit_pensioner_annual_gross_pension": "be.pension_tax.gross",
        "belgium_pit_pensioner_annual_legal_pension": "be.pension_tax.legal",
        "belgium_pit_pensioner_has_reached_legal_retirement_age": "be.work.flags",
        RATE: "be.work.rates",
        SHARE: "be.pension_tax.share",
        # The low-income credit reads these four. One column feeds both files.
        "belgium_pit_article_289ter_activity_income": "be.work.credit_income",
        "belgium_pit_article_289ter_net_professional_income": "be.work.credit_income",
        "belgium_pit_article_289ter_total_net_income": "be.work.credit_income",
        "belgium_pit_article_289ter_low_activity_credit_conditions_met": (
            "be.work.flags"
        ),
    }
    assert {
        name
        for name, row in people.items()
        if row.get("encoded_by") == "concept_binding"
    } == {
        "belgium_pit_article_132_child_count",
        "belgium_pit_article_23_worker_remuneration",
        "belgium_pit_taxpayer_disability_count",
        builder.REFERENCE_PAY,
    }

    defaults = {n: row for n, row in people.items() if row["class"] == "defaulted"}
    shared = {name for name in defaults if ("Person", name) in theirs}
    assert len(shared) == 13
    for name in shared:
        old, new = theirs["Person", name], defaults[name]
        assert new["reason"] == "None of the pensioner file's bound outputs reads it."
        assert {**new, "reason": 0} == {**old, "reason": 0, "rulespec_path": P}
    assert {name: defaults[name]["value"] for name in OWN_DEFAULTS} == OWN_DEFAULTS

    rest = defaults.keys() - shared - OWN_DEFAULTS.keys()
    assert len(rest) == 37
    assert all(name.startswith("belgium_pit_article_") for name in rest)
    kinds = Counter()
    for name in rest:
        value = defaults[name]["value"]
        if re.search(
            "_(conditions_met|eligibility_met|claimed|ceded_before_60_months)$"
            "|_(uses_higher|is|older_unemployed)_",
            name,
        ):
            expected = False
        elif re.search("_(days|full_months)$", name):
            expected = 0
        else:
            expected = 0.0
        assert (type(value), value) == (type(expected), expected), name
        kinds[type(value).__name__] += 1
        # The article is in the input's name, without its slash.
        article = name.split("_")[3]
        cited = defaults[name]["citation"].split("article ")[1].replace("/", "")
        assert cited == article, name
    assert kinds == {"bool": 14, "int": 2, "float": 21}
    for row in defaults.values():
        assert row["new_default"] is True
        assert len(row["reason"]) > 40 and len(row["citation"]) > 20


def test_the_closure_leaves_exactly_the_family_inputs_open(made):
    documents = made[1]
    bindings = documents["axiom_rules_bindings.json"]
    rows = bindings["bindings"]
    assert len(rows) == 16
    modules = {row["id"]: SURFACE.modules[row["rulespec_path"]] for row in rows}
    nodes = _nodes(documents["transport_graph.json"])
    result = closure_partition(
        InputClosure.from_dict(documents["axiom_input_closure.json"]),
        ConceptMapping.from_dict(documents["concept_mapping.json"]),
        rows,
        {name: dict(module.inputs) for name, module in modules.items()},
        module_sha256={name: module.sha256 for name, module in modules.items()},
        module_imports={row["id"]: row["imports_declared"] for row in rows},
        mapped_entities=bindings["entity_names"].values(),
        frame_columns={
            item["entity"]: frozenset(item["columns"])
            for item in nodes["be.evidence.input_closure"]["inputs"]
        },
        entity_names=bindings["entity_names"],
    )
    assert result["check"] == []
    for row in result["modules"]:
        for name in ("gap", "unexpected", "frame_missing"):
            assert row[name] == [], (row["binding"], name)
        family = {str(item).split(".")[-1] for item in row["unmapped_entity"]}
        assert family == (set(FAMILY) if row["binding"] == "pensioner_tax" else set())


def test_the_mapping_changes_only_with_the_tax(made):
    before = json.loads(builder.MAPPING.read_text())["bindings"]
    after = made[1]["concept_mapping.json"]["bindings"]
    removed = [row for row in before if row not in after]
    assert {
        (row["module"], row["engine_entity"], row["engine_input"]) for row in removed
    } == {
        (P, "Family", f"belgium_pension_solidarity_monthly_gross_{kind}_pensions")
        for kind in ("complementary", "legal")
    }
    (added,) = (row for row in after if row not in before)
    (theirs,) = (
        row
        for row in before
        if row["module"] == S and row["engine_input"] == builder.REFERENCE_PAY
    )
    assert added == {**theirs, "module": P}
    assert added["transform"] == {"kind": "scale", "factor": 1.1601963409192324}


def packaged_columns():
    """The rules' columns that today's checks keep out of the export."""
    (check,) = (
        row for row in READ("checks")["checks"] if row["id"] == "formula_owned_export"
    )
    return check["parameters"]["formula_owned_columns"]


def test_the_checks_and_the_held_out_row_follow(made):
    documents = made[1]
    (check,) = (
        row
        for row in documents["checks.json"]["checks"]
        if row["id"] == "formula_owned_export"
    )
    owned = check["parameters"]["formula_owned_columns"]
    assert set(owned) >= {*RUN_1_VARIABLES, *RUN_2_VARIABLES}
    assert len(owned) == len(packaged_columns()) + 8
    name = "eurostat_d51a_c1_individual_income_tax"
    assert "holdout_references.json" not in documents
    rows = made[0]["holdout_references"]["target_references"]
    packaged = READ("holdout_references")["target_references"]
    changed = [
        (old, new) for old, new in zip(packaged, rows, strict=True) if old != new
    ]
    ((old, new),) = changed
    assert (old["name"], old["measure"]) == (name, TAX_S)
    assert new["measure"] == "individual_income_tax_total"
    assert {**new, "measure": 0, "notes": 0} == {**old, "measure": 0, "notes": 0}
    assert "never fitted" in new["notes"] and "be.income_tax.total" in new["notes"]
    assert "covers work income only" not in new["notes"]
    node = _nodes(documents["transport_graph.json"])["be.evidence.work_income_holdouts"]
    (read, _) = node["inputs"]
    assert "individual_income_tax_total" in read["columns"]
    assert TAX_S not in read["columns"]


@pytest.mark.parametrize("state", ["off", "who", "income"])
def test_both_checks_accept_the_same_files_twice(monkeypatch, tmp_path, state):
    if state == "off":
        served = on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    elif state == "who":
        served = self_on.turn_self_employment_on(
            monkeypatch, tmp_path, pensions=True, amounts=True
        )
    else:
        served = self_on.turn_income_on(
            monkeypatch, tmp_path, pensions=True, amounts=True
        )

    # The switches supply generated rows in place of the Chronicle feed.
    holdouts = READ("holdout_references")
    off = generator.mixed_income_compared()
    if state != "off":
        monkeypatch.setattr(generator, "SELF_STATUS", "active")
    if state == "income":
        monkeypatch.setattr(generator, "SELF_INCOME_STATUS", "active")
        # The bands say in their text whether the step is on.
        served[builder.SELF_BANDS_NAME] = generator.self_employment_bands_document()

    def references(artifact, **kwargs):
        precal = served["precal_references"]
        held = deepcopy(holdouts)
        rows = held["target_references"]
        generator.compare_pension_tax(precal["target_references"], rows)
        (mixed,) = (row for row in rows if row["name"] == "fpb_net_mixed_income")
        mixed["notes"] = mixed["notes"].replace(off, generator.mixed_income_compared())
        return {
            "holdout_references.json": held,
            "precal_references.json": precal,
            "reference_inventory.json": served["reference_inventory"],
        }

    monkeypatch.setattr(
        generator,
        "load_ledger_consumer_artifact",
        lambda *args, **kwargs: SimpleNamespace(facts=()),
    )
    monkeypatch.setattr(generator, "build_reference_documents", references)
    monkeypatch.setattr(generator, "pay_scenarios_document", lambda inventory: {})

    # Read back the files main wrote, including the merged closure and checks.
    package = tmp_path / "be"
    (package / "spec").mkdir(parents=True)
    shutil.copy(builder.BE / "spec/bundle.yaml", package / "spec")
    for path in builder.BE.glob("*.json"):
        shutil.copy(path, package)
    for name, value in served.items():
        (package / f"{name}.json").write_text(generator._encode(value))
    monkeypatch.setattr(builder, "BE", package)
    monkeypatch.setattr(builder, "read", READ)

    def generate(*args):
        monkeypatch.setattr(
            "sys.argv",
            ["generate", "--artifact", "unused", "--out", str(package), *args],
        )
        generator.main()

    def contents():
        return {path.name: path.read_bytes() for path in package.glob("*.json")}

    generate()
    builder.main([])
    generate("--check")
    builder.main(["--check"])
    first = contents()
    generate()
    builder.main([])
    assert contents() == first


@pytest.mark.parametrize(
    "resource", ["axiom_rules_bindings", "axiom_input_closure", "checks"]
)
def test_switching_off_refuses_each_merged_file(monkeypatch, tmp_path, made, resource):
    on.serve(monkeypatch, tmp_path, {resource: made[1][f"{resource}.json"]})
    with pytest.raises(ValueError, match="pension.*off"):
        builder.documents()


def test_switching_off_refuses_receipt_reasons_alone(monkeypatch, tmp_path):
    closure = builder.merge_pension_receipt(_parked(), READ("axiom_input_closure"))
    on.serve(monkeypatch, tmp_path, {"axiom_input_closure": closure})
    with pytest.raises(ValueError, match="pension.*off"):
        builder.documents()


def _merge(parked, **changed):
    documents = {
        "bindings": READ("axiom_rules_bindings"),
        "closure": READ("axiom_input_closure"),
        "mapping": json.loads(builder.MAPPING.read_text()),
        "checks": READ("checks"),
    } | changed
    before = deepcopy(documents)
    result = builder.merge_legal_pensions(parked, **documents)
    assert documents == before
    return result


@pytest.mark.parametrize("part", ["binding", "entry", "path", "mapping"])
def test_the_merge_refuses_a_changed_packaged_entry(part):
    parked = on.made_up_declarations()
    merged = _merge(parked)
    assert builder.merge_legal_pensions(parked, *merged) == merged
    bindings, closure, mapping, _ = merged
    if part == "binding":
        bindings["bindings"][-1]["notes"] = "another note"
    elif part == "entry":
        closure["entries"][-1]["reason"] = "another reason"
    elif part == "path":
        closure["rulespec_paths"][P] = "0" * 64
    else:
        mapping["bindings"][-1]["note"] = "another note"
    with pytest.raises(ValueError, match="differs"):
        builder.merge_legal_pensions(parked, *merged)


def _another_file(parked):
    parked["bindings"][0]["sha256"] = "0" * 64


def _another_file_in_the_closure(parked):
    parked["rulespec_paths"][P] = "0" * 64


def _another_path(parked):
    parked["rulespec_paths"]["be/another.yaml"] = parked["rulespec_paths"].pop(P)


def _a_packaged_id(parked):
    parked["bindings"][0]["id"] = "individual_income_tax"


def _a_mapping_that_is_there(parked):
    parked["mapping_bindings"][0]["module"] = S


def _a_removal_that_is_not(parked):
    parked["mapping_removals"][0]["engine_input"] = "nothing"


MERGE_FAULTS = {
    "another file": (_another_file, "This is a workaround: the file adds no regional"),
    "another file in the closure": (_another_file_in_the_closure, "a workaround"),
    "another path": (_another_path, "a workaround"),
    "a packaged id": (_a_packaged_id, "repeats packaged entries"),
    "a mapping twice": (_a_mapping_that_is_there, "repeats packaged entries"),
    "a removal of nothing": (_a_removal_that_is_not, "that aren't there"),
}


@pytest.mark.parametrize("fault", list(MERGE_FAULTS))
def test_the_merge_refuses_another_file(monkeypatch, tmp_path, fault):
    change, message = MERGE_FAULTS[fault]
    parked = on.made_up_declarations()
    _merge(parked)
    change(parked)
    with pytest.raises(ValueError, match=message):
        _merge(parked)
    on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    builder.LEGAL_PENSIONS.write_text(json.dumps(parked))
    with pytest.raises(ValueError, match=message):
        builder.documents()


# ---------------------------------------------------------------------------
# Two runs of one binding, and who reads what they write
# ---------------------------------------------------------------------------


def _validate(documents, runs):
    builder.validate_other_bindings(
        documents["transport_graph.json"],
        documents["axiom_rules_bindings.json"],
        documents["axiom_input_closure.json"],
        runs,
    )


def _third_run(graph, runs):
    row = deepcopy(_nodes(graph)[RUN_2])
    row["id"] = "be.rules.pensioner_tax_again"
    row["outputs"] = []
    graph["nodes"].append(row)


def _a_variable_in_both(graph, runs):
    runs["pensioner_tax"][1]["variables"].append(NET_PENSION)


def _a_variable_in_neither(graph, runs):
    runs["pensioner_tax"][0]["variables"].remove(WITHHELD)


def _run_2_leaves_the_share_out(graph, runs):
    runs["pensioner_tax"][1]["left_out_inputs"] = [SHARE]


def _run_1_leaves_a_second_input_out(graph, runs):
    """The node still reads it, and the declaration says that it doesn't."""
    runs["pensioner_tax"][0]["left_out_inputs"].append(RATE)


def _run_1_reads_less(graph, runs):
    _nodes(graph)[RUN_1]["inputs"][0]["columns"].remove(RATE)


def _run_2_reads_less(graph, runs):
    _nodes(graph)[RUN_2]["inputs"][0]["columns"].remove(SHARE)


def _an_open_input_left_out(graph, runs):
    runs["pensioner_tax"][0]["left_out_inputs"].append(FAMILY[0])


def _a_single_binding_twice(graph, runs):
    row = deepcopy(_nodes(graph)["be.rules.individual_income_tax"])
    row["id"] = "be.rules.individual_income_tax_again"
    graph["nodes"].append(row)


def _runs_of_nothing(graph, runs):
    runs["another_tax"] = runs["pensioner_tax"]


RUN_FAULTS = {
    "a third node": (_third_run, "pensioner_tax must run exactly once as"),
    "a variable in both": (_a_variable_in_both, "each in exactly one run"),
    "a variable in neither": (_a_variable_in_neither, "each in exactly one run"),
    "run 2 leaves the share out": (
        _run_2_leaves_the_share_out,
        "no later run reads it",
    ),
    "run 1 leaves a second input out": (
        _run_1_leaves_a_second_input_out,
        f"{RUN_1} must read its sorted person closure inputs",
    ),
    "run 1 reads less": (_run_1_reads_less, f"{RUN_1} must read its sorted"),
    "run 2 reads less": (_run_2_reads_less, f"{RUN_2} must read its sorted"),
    "an input that isn't closed": (_an_open_input_left_out, "closure doesn't hold"),
    "a binding without runs, twice": (
        _a_single_binding_twice,
        "individual_income_tax must run exactly once as",
    ),
    "runs of no binding": (_runs_of_nothing, "bindings that aren't there"),
}


@pytest.mark.parametrize("fault", list(RUN_FAULTS))
def test_the_runs_split_one_binding(monkeypatch, tmp_path, made, fault):
    change, message = RUN_FAULTS[fault]
    documents, runs = deepcopy(made[1]), _parked()["runs"]
    _validate(documents, runs)
    change(documents["transport_graph.json"], runs)
    with pytest.raises(ValueError, match=message):
        _validate(documents, runs)

    on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    genuine = builder.validate_other_bindings

    def faulty(graph, bindings, closure, runs):
        change(graph, runs)
        return genuine(graph, bindings, closure, runs)

    monkeypatch.setattr(builder, "validate_other_bindings", faulty)
    with pytest.raises(ValueError, match=message):
        builder.documents()


def test_a_run_leaves_out_only_what_a_later_run_reads(made):
    """Both the file and the graph leave the rate out of run 1, and run 2 reads it.

    The check can't tell that this is wrong, because run 2 does read it. The packaged
    declarations hold run 1 to the share alone, and the first test here holds those.
    """
    documents, runs = deepcopy(made[1]), _parked()["runs"]
    _run_1_reads_less(documents["transport_graph.json"], runs)
    _run_1_leaves_a_second_input_out(documents["transport_graph.json"], runs)
    _validate(documents, runs)
    assert _parked()["runs"]["pensioner_tax"][0]["left_out_inputs"] == [SHARE]


def _reads(graph, name, *columns):
    nodes = _nodes(graph)
    if name in nodes:
        row = nodes[name]
        row["inputs"] = deepcopy(row["inputs"])
        row["inputs"][0]["columns"].extend(columns)
        return
    graph["nodes"].append(
        builder.node(
            name.removeprefix("be."),
            "transport.group_columns@1",
            population="be.family_benefits",
            inputs=[builder.slice_("person", columns)],
            outputs=[],
        )
    )


READER_FAULTS = {
    "a third reader of run 1": ("be.toy.reader", [TAX_BEFORE]),
    "the share reads run 2": ("be.pension_tax.share", [CREDITS]),
    "the total reads State tax": ("be.income_tax.total", [STATE_TAX]),
    "the export reads the total": (
        "be.export.prepare",
        ["individual_income_tax_total"],
    ),
    "a reader of the file's name": ("be.toy.reader", ["income_tax_file"]),
    "the flags read a total": ("be.work.flags", [TAX_P]),
}


@pytest.mark.parametrize("fault", list(READER_FAULTS))
def test_only_two_nodes_read_a_rules_output(monkeypatch, tmp_path, made, fault):
    name, columns = READER_FAULTS[fault]
    documents, runs = deepcopy(made[1]), _parked()["runs"]
    _reads(documents["transport_graph.json"], name, *columns)
    message = f"{name} must not read .*{columns[0]}"
    with pytest.raises(ValueError, match=message):
        _validate(documents, runs)

    on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    evidence = builder.evidence_nodes

    def faulty(graph, *args):
        made = evidence(graph, *args)
        _reads(graph, name, *columns)
        return made

    monkeypatch.setattr(builder, "evidence_nodes", faulty)
    # The step's own nodes are held to their exact shape first.
    own = name in ("be.pension_tax.share", "be.income_tax.total")
    battery = name == "be.export.prepare"
    if own:
        message = "must be exactly the step's own"
    elif battery:
        message = "must not read .*individual_income_tax_total"
    with pytest.raises(ValueError, match=message):
        builder.documents()


def test_a_named_reader_may_not_take_less(made):
    documents, runs = deepcopy(made[1]), _parked()["runs"]
    row = _nodes(documents["transport_graph.json"])["be.pension_tax.share"]
    row["inputs"][0]["columns"].remove(TAXABLE)
    with pytest.raises(ValueError, match="be.pension_tax.share must not read"):
        _validate(documents, runs)


# ---------------------------------------------------------------------------
# Rates, the split and the total
# ---------------------------------------------------------------------------

TEXT = pd.StringDtype("python")


def _people(cases):
    """One person for each case, alone, with nothing but what the case says."""
    count = len(cases)
    ids = np.arange(1, count + 1, dtype="int64")
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_family_benefit_unit_id": ids,
            "age": [case.get("age", 70) for case in cases],
            "commune_nis": [case.get("commune", "11002") for case in cases],
            "region_nuts1": [case.get("region", "BE2") for case in cases],
            "receives_legal_pension": [case.get("pension", 0) > 0 for case in cases],
            "legal_pension_gross_annual_cents": [
                100 * case.get("pension", 0) for case in cases
            ],
            "employment_income": [float(case.get("pay", 0)) for case in cases],
            "nonfarm_self_employment_income": [
                float(case.get("profit", 0)) for case in cases
            ],
            "farm_self_employment_income": 0.0,
            "has_disability": False,
            "parent_1_person_id": pd.array([None] * count, "Int64"),
            "parent_2_person_id": pd.array([None] * count, "Int64"),
        }
    )
    return person.astype(
        {
            "age": "int64",
            "commune_nis": TEXT,
            "region_nuts1": TEXT,
            "legal_pension_gross_annual_cents": "int64",
        }
    )


def _node_run(composed, name, person):
    return on.run_node(composed.node(name), person, np.ones(len(person)))[0]


def test_the_combined_rate_is_a_product_everywhere(composed):
    """Regional tax first, then communal tax on both. Never the sum of the rates."""
    rates = READ("additional_tax_rates")
    communal = builder.communal_rates(rates, 2025)
    assert len(communal) == 565
    regions = {"BE1": 0.32591, "BE2": 0.33257, "BE3": 0.33257}
    cases = [
        {"commune": nis, "region": region} for nis in communal for region in regions
    ]
    person = _people(cases)
    for name in ("be.work.rate_bands", "be.work.rates"):
        person = _node_run(composed, name, person)
    expected = [
        (1 + regions[case["region"]]) * (1 + float(communal[case["commune"]])) - 1
        for case in cases
    ]
    assert len(expected) == 1_695
    assert person[RATE].to_numpy() == pytest.approx(np.array(expected), abs=1e-12)
    seven = person[person["commune_nis"].isin(["11002", "21001"])]
    seven = seven.set_index(["commune_nis", "region_nuts1"])[RATE]
    assert seven["11002", "BE2"] == pytest.approx(0.4258499, abs=1e-12)
    assert seven["21001", "BE1"] == pytest.approx(0.4187237, abs=1e-12)
    # The two rates that today's tax file reads are what they were.
    assert person[builder.COMMUNAL_RATE].tolist() == [
        float(communal[case["commune"]]) for case in cases
    ]


def test_the_share_is_the_pensions_part_of_the_tax(composed):
    person = _people([{}, {}, {}]).assign(
        **{
            TAX_BEFORE: [2_824.50, 1_000.0, 0.0],
            NET_PENSION: [1_000.0, 25_000.0, 0.0],
            TAXABLE: [20_000.0, 25_000.0, 0.0],
        }
    )
    person = _node_run(composed, "be.pension_tax.share", person)
    assert person[SHARE].tolist() == pytest.approx([141.225, 1_000.0, 0.0])


def test_the_total_never_adds_the_two_files(composed):
    # A pension, a profit, the pensioner file's tax and the other file's.
    cases = [
        (False, False, 0.0, 500.0, 500.0, "S"),
        (False, True, 0.0, 700.0, 700.0, "S"),
        (True, False, 900.0, 0.0, 900.0, "P"),
        (True, False, 900.0, 1_200.0, 900.0, "P"),
        (True, True, 900.0, 1.0, 900.0, "P"),
        (True, True, 900.0, 1_200.0, 1_200.0, "S"),
        (True, True, 900.0, 900.0, 900.0, "P"),
        (True, True, -20.0, -30.0, -20.0, "P"),
    ]
    pension, profit, ours, theirs, total, file = map(list, zip(*cases, strict=True))
    person = _people([{}] * len(cases)).assign(
        receives_legal_pension=pension,
        has_self_employment_income=profit,
        **{TAX_P: ours, TAX_S: theirs},
    )
    person = _node_run(composed, "be.income_tax.total", person)
    assert person["individual_income_tax_total"].tolist() == total
    assert person["income_tax_file"].tolist() == file


def test_a_run_takes_the_reductions_of_pensions_away(monkeypatch, tmp_path, made):
    changed = on.turn_pensions_on(monkeypatch, tmp_path, amounts=True)
    documents = builder.run_documents("pension_credits_off")
    assert list(documents) == ["transport_graph.json"]
    main = _nodes(made[1]["transport_graph.json"])
    nodes = _nodes(documents["transport_graph.json"])
    assert list(nodes) == list(main)
    assert [name for name in main if main[name] != nodes[name]] == [
        "be.pension_tax.share"
    ]
    graph = on.compose(changed, {**made[1], **documents})
    person = _people([{}, {}]).assign(
        **{TAX_BEFORE: [900.0, 0.0], NET_PENSION: [5.0, 0.0], TAXABLE: [9.0, 0.0]}
    )
    person = _node_run(graph, "be.pension_tax.share", person)
    assert person[SHARE].tolist() == [0.0, 0.0]


# ---------------------------------------------------------------------------
# What the rules can reach, without the engine
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def modules():
    """The rules of the pensioner file and of every file that it imports, by name."""
    rules, waiting, seen = {}, [P], set()
    with tarfile.open(MODULES) as archive:
        while waiting:
            path = waiting.pop()
            if path in seen:
                continue
            seen.add(path)
            document = yaml.safe_load(archive.extractfile(path).read())
            for rule in document["rules"]:
                assert rules.setdefault(rule["name"], rule) is rule, rule["name"]
            for line in document.get("imports") or ():
                module, _, _ = line.partition("#")
                waiting.append(module.replace(":", "/") + ".yaml")
    assert len(seen) == 14
    return rules


def _names_read(rules, outputs):
    """Every name in the text of each rule that the outputs reach, on any branch."""

    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, item in value.items():
                if key not in ("metadata", "source", "name"):
                    yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)

    seen, names, waiting = set(), set(), list(outputs)
    while waiting:
        name = waiting.pop()
        if name in seen:
            continue
        seen.add(name)
        for text in strings(rules[name]):
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
                names.add(token)
                if token in rules:
                    waiting.append(token)
    return names


def test_only_the_second_run_reaches_the_share(modules):
    """So the first run needs no share, and there is no loop between the two."""
    first = _names_read(modules, RUN_1_VARIABLES)
    assert SHARE not in first and builder.PENSIONER_GROSS in first
    second = _names_read(modules, RUN_2_VARIABLES)
    assert SHARE in second


def test_each_reason_for_a_default_is_true(modules):
    reads = _names_read(modules, [*RUN_1_VARIABLES, *RUN_2_VARIABLES])
    entries = {row["input"]: row for row in _parked()["entries"]}
    reached = {
        name for name, row in entries.items() if row["class"] == "defaulted"
    } & reads
    # The other 61 are read by no output that is bound, as their reasons say. Nor are
    # the credit's four inputs, which hold real values.
    assert reached == set(OWN_DEFAULTS)
    credit = {
        name for name in entries if name.startswith("belgium_pit_article_289ter_")
    }
    assert len(credit) == 6 and not reads & credit
    assert not reads.intersection(SURFACE.modules[P].inputs["Family"])
    assert not reads.intersection(SURFACE.modules[P].inputs["Household"])


# ---------------------------------------------------------------------------
# The real engine
# ---------------------------------------------------------------------------


#: The contributions and the tax on work, with their two corrections, in this order.
WORK_RULES = [
    "be.work.contribution_costs",
    "be.rules.self_employed_contributions",
    "be.work.credit_income",
    "be.rules.low_income_credit",
    "be.work.credit_input",
    "be.rules.individual_income_tax",
]


@pytest.fixture(scope="module")
def rulespec(tmp_path_factory):
    """The fixture's copy of the pinned rules."""
    root = tmp_path_factory.mktemp("rules") / "rulespec-be"
    with tarfile.open(MODULES) as archive:
        archive.extractall(root, filter="data")
    return root


@pytest.fixture(scope="module")
def engine(rulespec):
    """Compile a module once. The rules on work run through their own kernels."""
    dense = pytest.importorskip("axiom_rules_engine.dense")
    root, programs = rulespec, {}

    def program(path):
        if path not in programs:
            programs[path] = dense.CompiledDenseProgram.from_file(
                root / path, rulespec_roots=[root], entity="Person"
            )
        return programs[path]

    program.work = real_engines(root)
    return program


def _rules(engine, row, path, person, left_out=()):
    """Run one rules node on the engine, with exactly the columns that it reads."""
    program = engine(path)
    short = {
        name: name.split("#")[-1].removeprefix("input.")
        for name in (*program.root_inputs, *program.output_names)
    }
    (item,) = row["inputs"]
    roots = {short[name] for name in program.root_inputs}
    assert roots - set(item["columns"]) == set(left_out)
    assert set(item["columns"]) <= roots
    ran = program.execute_f64(
        period_kind="calendar_year",
        start="2025-01-01",
        end="2025-12-31",
        inputs={
            name: person[short[name]].to_numpy()
            for name in program.root_inputs
            if short[name] not in left_out
        },
        outputs=[
            name
            for name in program.output_names
            if short[name] in row["params"]["variables"]
        ],
    )
    values = {short[name]: np.asarray(v, float) for name, v in ran["outputs"].items()}
    assert set(values) == set(row["params"]["variables"])
    return person.assign(**values)


def _tax(engine, made, composed, cases):
    """Every node from the year's cents to the total, for people each alone."""
    nodes = _nodes(made[1]["transport_graph.json"])
    person = _people(cases)
    for name in (
        "be.pension_tax.gross",
        "be.pension_tax.legal",
        "be.work.flags",
        "be.work.rate_bands",
        "be.work.rates",
        "be.encode.work",
    ):
        person = _node_run(composed, name, person)
    # A case may state its own reference pay. Without one it keeps the mapping's.
    stated = [case.get("reference") for case in cases]
    person[builder.REFERENCE_PAY] = [
        old if new is None else float(new)
        for old, new in zip(person[builder.REFERENCE_PAY], stated, strict=True)
    ]
    ids = person["person_id"].to_numpy()
    homes = pd.DataFrame(
        {"household_id": ids, "source_household_id": pd.array(ids.astype(str), TEXT)}
    )
    tables = {"person": person, "household": homes}
    for name in WORK_RULES:
        run_node(nodes[name], tables, made[1], engine.work)
    person = tables["person"]
    person = _rules(engine, nodes[RUN_1], P, person, left_out=[SHARE])
    person = _node_run(composed, "be.pension_tax.share", person)
    person = _rules(engine, nodes[RUN_2], P, person)
    return _node_run(composed, "be.income_tax.total", person)


#: Worked out by hand from the rule files at 632e1da1: the case, the tax due, then
#: contributions, taxable income and credits where the brief gives them. Reference pay
#: above EUR 39,257.76 a year gives no work bonus.
CASES = {
    "A": ({"pension": 18_000}, 0, None, None, None),
    "B": ({"pension": 26_000}, 2_622.56, 923.00, 25_077.00, 2_404.31),
    "B, Anderlecht": (
        {"pension": 26_000, "commune": "21001", "region": "BE1"},
        2_609.45,
        923.00,
        25_077.00,
        2_404.31,
    ),
    "C": ({"pension": 42_000}, 10_359.05, 2_121.00, 39_879.00, 1_648.70),
    "H": (
        {"pension": 26_000, "pay": 12_000, "reference": 60_000},
        6_702.19,
        923.00,
        32_379.12,
        1_691.38,
    ),
    # This one carries the credit fault of rulespec-be#162.
    "H2": ({"pension": 26_000, "pay": 12_000}, 6_500.48, 923.00, 33_477.00, 1_603.81),
    "I": (
        {"pension": 1_000, "pay": 28_678.25, "reference": 60_000},
        2_871.11,
        None,
        20_000.00,
        141.23,
    ),
    "J": (
        {"age": 63, "pension": 15_000, "pay": 28_000, "reference": 60_000},
        8_056.76,
        None,
        None,
        None,
    ),
}


def test_real_engine_tax_table(engine, made, composed):
    person = _tax(engine, made, composed, [case for case, *_ in CASES.values()])
    for column, place in (
        ("individual_income_tax_total", 1),
        (WITHHELD, 2),
        (TAXABLE, 3),
        (CREDITS, 4),
    ):
        for row, (name, case) in enumerate(CASES.items()):
            if case[place] is not None:
                got = person[column][row]
                assert got == pytest.approx(case[place], abs=0.05), (name, column)
    assert person["income_tax_file"].tolist() == ["P"] * len(CASES)
    names = list(CASES)
    assert person[TAX_BEFORE][names.index("I")] == pytest.approx(2_824.50, abs=0.05)
    assert person[builder.REFERENCE_PAY][names.index("H2")] == pytest.approx(
        13_922.36, abs=0.005
    )


def test_real_engine_needs_the_split(engine, made, composed):
    """With all of the tax as the pension's share, a small pension wipes out the tax."""
    nodes = _nodes(made[1]["transport_graph.json"])
    case = CASES["I"][0]
    person = _tax(engine, made, composed, [case])
    due = person[TAX_P][0]
    person = person.drop(columns=RUN_2_VARIABLES)
    person[SHARE] = person[TAX_BEFORE]
    person = _rules(engine, nodes[RUN_2], P, person)
    assert person[TAX_P][0] == pytest.approx(178.14, abs=0.05)
    assert abs(person[TAX_P][0] - due) > 2_000


def test_real_engine_on_the_age_flag(engine, made, composed):
    """J's flag is off at 63. With it on, the tax would be the lower amount."""
    nodes = _nodes(made[1]["transport_graph.json"])
    person = _tax(engine, made, composed, [CASES["J"][0]])
    assert not person[builder.PENSIONER_AGE][0]
    person = person.drop(columns=RUN_2_VARIABLES)
    person[builder.PENSIONER_AGE] = True
    person = _rules(engine, nodes[RUN_2], P, person)
    assert person[TAX_P][0] == pytest.approx(6_888.61, abs=0.05)


def test_real_engine_taxes_no_pension_up_to_the_limit(engine, made, composed):
    person = _tax(engine, made, composed, [{"pension": 19_630}, {"pension": 21_500}])
    assert person[TAXABLE][0] == pytest.approx(19_630, abs=0.05)
    assert person["individual_income_tax_total"][0] == pytest.approx(0, abs=0.05)
    assert person["individual_income_tax_total"][1] > 100


def test_real_engine_total_with_a_profit(engine, made, composed):
    """One euro of profit doesn't take the tax on a pension away."""
    cases = [
        {"pension": 26_000},
        {"pension": 26_000, "profit": 1},
        {"pension": 26_000, "profit": -3_000},
        {"pension": 12_000, "profit": 60_000},
        {"pay": 40_000},
        {"profit": 40_000},
    ]
    person = _tax(engine, made, composed, cases)
    total = person["individual_income_tax_total"]
    assert total[:3].tolist() == pytest.approx([2_622.56] * 3, abs=0.05)
    assert person["income_tax_file"].tolist() == ["P", "P", "P", "S", "S", "S"]
    assert total[3] == person[TAX_S][3] > person[TAX_P][3]
    assert (total[4:] == person[TAX_S][4:]).all() and (total[4:] > 1_000).all()
    both = person[TAX_P] + person[TAX_S]
    assert (total[4:] < both[4:]).any()
    assert ((total == person[TAX_P]) | (total == person[TAX_S])).all()


def test_real_engine_runs_1_without_the_share_and_not_run_2(engine, made, composed):
    """The engine stops on a missing input only when an output reaches it."""
    nodes = _nodes(made[1]["transport_graph.json"])
    person = _tax(engine, made, composed, [CASES["B"][0]])
    row = deepcopy(nodes[RUN_2])
    row["inputs"][0]["columns"].remove(SHARE)
    with pytest.raises(Exception, match=f"missing input .{SHARE}"):
        _rules(engine, row, P, person, left_out=[SHARE])


def test_real_engine_without_the_pensions_reductions(engine, made, composed):
    """What the run pension_credits_off computes: about 2,404 more State tax for B."""
    nodes = _nodes(made[1]["transport_graph.json"])
    person = _tax(engine, made, composed, [CASES["B"][0]])
    person = person.drop(columns=RUN_2_VARIABLES)
    person[SHARE] = 0.0
    person = _rules(engine, nodes[RUN_2], P, person)
    assert person[CREDITS][0] == 0
    withheld = (person[TAX_P][0] + person[WITHHELD][0]) / 26_000
    assert withheld > 0.20
