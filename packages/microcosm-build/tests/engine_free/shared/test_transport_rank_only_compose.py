"""Composition lets no rank-only column reach a rule, a target or a gate.

The two US pension concepts are in the donor, and they only choose and order
people. Composition collects every mention of either, in the spec's resources and
in the composed nodes, and refuses each one outside a few named places. These
tests compose the toy graph, whose donor and rules are made up, with both columns
in CREATE's inventory. One test takes each known way to a rule, a target or a
gate, beside the same way on age. Others show what stays allowed, among it
Belgium's pension step.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace

import pytest

from microcosm.build.transport import compose
from microcosm.build.transport.evidence_contract import EvidenceDocument
from microcosm.build.transport.gate_bindings import _support
from microcosm.graph import (
    Graph,
    Node,
    Owned,
    Slice,
    SourceRef,
    StructuralDelta,
    compile_graph,
)
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build import be_pensions_on as on
from test_support.microcosm_build.transport_composed import (
    PERIOD,
    _node,
    _owned,
    _slice,
    make_composed_fixture,
    toy_extension,
)
from tools import build_be_transport_graph as builder

RECORD, RANK = "us_pension_record", "us_pension_rank"
RANK_ONLY = (RECORD, RANK)
FLAG = "toy_has_us_record"
REFUSAL = "kept only to choose and order people. These places may not name either: "


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The composed toy graph, whose CREATE also gives the two rank-only columns."""
    fixture = make_composed_fixture(tmp_path_factory.mktemp("rank_only") / "toy")
    created = (
        *fixture.config.create_outputs,
        Owned("person", RECORD, "string"),
        Owned("person", RANK, "float64"),
    )
    return replace(fixture, config=replace(fixture.config, create_outputs=created))


def _text(document):
    return canonical_json(document).decode("utf-8")


def _columns_text(name, expression):
    """A ``transport.group_columns@1`` declaration of one person column."""
    row = {"entity": "person", "column": name, "expression": expression}
    return _text({"columns": [row]})


def _is_retired(column):
    return ["eq", ["column", column], "retirement"]


def _rows(spec):
    return spec["resources"]["transport_graph"]["nodes"]


def _row(spec, name):
    (row,) = (row for row in _rows(spec) if row["id"] == name)
    return row


def _also_reads(row, column):
    """One more person column for a row.

    The toy blueprint gives three nodes one and the same list of inputs, and a
    deep copy keeps that, so the row gets a list of its own.
    """
    row["inputs"] = [
        {**item, "columns": [*item["columns"], column]}
        if item["entity"] == "person"
        else item
        for item in row["inputs"]
    ]
    return row


# --- Every known way to a rule, a target or a gate -----------------------------
#
# Each function changes a toy spec so that ``column`` goes one way, and returns
# the path that the refusal must give.


def _counterfactual(spec, *, override=None, component=None, term=None):
    """A counterfactual on ``nz.as``, in the skeleton."""

    def request(binding, variable, overrides):
        return {
            "engine_ref": {"binding": binding, "field": "engine_ref"},
            "period": PERIOD,
            "variables": [variable],
            "input_overrides": overrides,
        }

    amount = {
        "variable": "toy_pension_payment",
        "coefficient": 1,
        "entity": "person",
        "column": "toy_amount",
    }
    _rows(spec).append(
        _node(
            "nz.test.what_if",
            "simulate.counterfactual@1",
            population="nz.as",
            sources=["rulespec_nz"],
            inputs=[_slice("person", ["input_pension_age"])],
            outputs=[_owned("person", "toy_amount", "float64")],
            params={
                **request("pension", "toy_pension_payment", override or []),
                "components": [
                    request("main_benefit", "toy_main_payment", component or [])
                ],
                "output_coefficients": [amount, *(term or [])],
            },
        )
    )


def _source(column):
    target = {"entity": "person", "column": "input_pension_age"}
    return {**target, "source_entity": "person", "source_column": column}


def _mask(column):
    mask = {"entity": "person", "column": column, "equals": "retirement"}
    target = {"entity": "person", "column": "input_pension_age"}
    return {**target, "value": 70, "mask": mask}


def _way_override(spec, column):
    _counterfactual(spec, override=[_source(column)])
    return "node 'nz.test.what_if' params.input_overrides[0].source_column"


def _way_mask(spec, column):
    _counterfactual(spec, override=[_mask(column)])
    return "node 'nz.test.what_if' params.input_overrides[0].mask.column"


def _way_component_override(spec, column):
    _counterfactual(spec, component=[_source(column)])
    return (
        "node 'nz.test.what_if' params.components[0].input_overrides[0].source_column"
    )


def _way_output_coefficient(spec, column):
    term = {
        "source_entity": "person",
        "source_column": column,
        "coefficient": -1,
        "entity": "person",
        "column": "toy_amount",
    }
    _counterfactual(spec, term=[term])
    return "node 'nz.test.what_if' params.output_coefficients[1].source_column"


def _way_rules_slice(spec, column):
    _also_reads(_row(spec, "nz.rules.pension"), column)
    return "node 'nz.rules.pension' inputs[0].columns[1]"


def _relation(spec, **change):
    """A relation on the family rules, which no node of the skeleton runs."""
    rows = spec["resources"]["axiom_rules_bindings"]["bindings"]
    (place,) = (i for i, row in enumerate(rows) if row["id"] == "family_housing")
    rows[place]["relations"] = [
        {
            "predicate": "toy_members",
            "key": "toy_members:0:1",
            "current_slot": 0,
            "related_slot": 1,
            "arguments": ["Family", "Person"],
            "root_entity": "family",
            "related_entity": "person",
            "membership_column": "person_family_id",
            "related_inputs": {"toy_age": "age"},
            "cardinality": "many",
            "period": PERIOD,
            **change,
        }
    ]
    return f"axiom_rules_bindings.json bindings[{place}].relations[0]"


def _way_relation_inputs(spec, column):
    path = _relation(spec, related_inputs={"toy_age": column})
    return f"{path}.related_inputs.toy_age"


def _way_relation_role(spec, column):
    path = _relation(spec, role_column=column, roles=["retirement"])
    return f"{path}.role_column"


def _way_state_binding(spec, column):
    entries = spec["resources"]["axiom_input_closure"]["entries"]
    binding = {"columns": [f"person.{column}"], "test": "equals", "value": 1}
    entries.append(
        {
            "rulespec_path": "toy/family.yaml",
            "entity": "Family",
            "input": "toy_state",
            "class": "encoded",
            "encoded_by": "state_binding",
            "state_binding": binding,
        }
    )
    place = len(entries) - 1
    return f"axiom_input_closure.json entries[{place}].state_binding.columns[0]"


def _way_closure_value(spec, column):
    spec["resources"]["axiom_input_closure"]["knobs"].append(
        {
            "name": "toy_column",
            "kind": "state_column",
            "targets": ["person.toy_state"],
            "central": "toy_state",
            "values": ["toy_state", column],
        }
    )
    return "axiom_input_closure.json knobs[0].values[1]"


def _way_target(spec, column):
    rows = spec["resources"]["target_references"]["target_references"]
    rows[0]["measure"] = column
    return "target_references.json target_references[0].measure"


def _way_gate(spec, column):
    battery = _row(spec, "nz.gates.terminal")
    before = [item["entity"] for item in battery["inputs"]].index("person")
    place = len(battery["inputs"][before]["columns"])
    _also_reads(battery, column)
    return f"node 'nz.gates.terminal' inputs[{before}].columns[{place}]"


def _way_excused_gate(spec, column):
    """A row that would excuse the column from the support gate."""
    row = {"entity": "person", "column": column, "reason": "Made up."}
    checks = spec["resources"]["checks"]["checks"]
    checks.append({"check": "support", "parameters": {"structural_columns": [row]}})
    return "checks.json checks[1].parameters.structural_columns[0].column"


def _way_export(spec, column):
    _also_reads(_row(spec, "nz.export.prepare"), column)
    return "node 'nz.export.prepare' inputs[0].columns["


def _way_unknown_parameter(spec, column):
    params = {"later_field": _text({"rows": [{"ranked_by": column}]})}
    _row(spec, "nz.calibration.diagnostics")["params"].update(params)
    return "node 'nz.calibration.diagnostics' params.later_field.rows[0].ranked_by"


def _way_unknown_resource(spec, column):
    spec["resources"]["later_resource"] = {"weights": {f"person.{column}": 2}}
    return f"later_resource.json weights.person.{column}"


WAYS = [
    _way_override,
    _way_mask,
    _way_component_override,
    _way_output_coefficient,
    _way_rules_slice,
    _way_relation_inputs,
    _way_relation_role,
    _way_state_binding,
    _way_closure_value,
    _way_target,
    _way_gate,
    _way_excused_gate,
    _way_export,
    _way_unknown_parameter,
    _way_unknown_resource,
]


def _composition_error(toy, spec):
    try:
        compose.compose_transport_graph(spec, toy.config)
    except ValueError as error:
        return str(error)
    return ""


@pytest.mark.parametrize("way", WAYS, ids=lambda way: way.__name__[5:])
def test_no_known_way_leads_to_a_rule_a_target_or_a_gate(toy, way):
    for column in RANK_ONLY:
        spec = copy.deepcopy(toy.spec)
        path = way(spec, column)
        message = _composition_error(toy, spec)
        assert REFUSAL in message
        assert path in message
    # The same way on an ordinary column isn't this check's business.
    spec = copy.deepcopy(toy.spec)
    way(spec, "age")
    assert REFUSAL not in _composition_error(toy, spec)


# --- A rank under another name -------------------------------------------------


@pytest.fixture
def receipt_only(monkeypatch, tmp_path):
    """Edit the local graph after the Belgian builder has checked its readers."""
    changed = on.turn_pensions_on(monkeypatch, tmp_path)
    made = builder.documents()
    nodes = {row["id"]: row for row in made["transport_graph.json"]["nodes"]}
    return changed, made, nodes


def test_a_tax_rate_cannot_copy_the_rank(receipt_only):
    changed, made, nodes = receipt_only
    rates = _also_reads(nodes["be.work.rates"], RANK)
    declaration = json.loads(rates["params"]["declaration"])
    name = builder.COMMUNAL_RATE
    (rate,) = (row for row in declaration["columns"] if row["column"] == name)
    rate["expression"] = ["column", RANK]
    rates["params"]["declaration"] = _text(declaration)
    with pytest.raises(ValueError) as error:
        on.compose(changed, made)
    message = str(error.value)
    assert name in message and rates["id"] in message
    assert "be.rules.individual_income_tax" in message


def test_export_cannot_read_the_order_before_the_map(receipt_only):
    changed, made, nodes = receipt_only
    _also_reads(nodes["be.export.prepare"], builder.PENSION_ORDER)
    with pytest.raises(ValueError) as error:
        on.compose(changed, made)
    message = str(error.value)
    assert "be.export.prepare" in message and "be.pensions.order" in message
    assert builder.PENSION_ORDER in message


def _copy(name, population, source, column):
    return _node(
        name,
        "transport.group_columns@1",
        population=population,
        inputs=[_slice("person", [source]), _slice("household", ["rent"])],
        outputs=[_owned("person", column, "float64")],
        params={
            "group": "household",
            "declaration": _columns_text(column, ["column", source]),
        },
    )


def _order(toy):
    spec = copy.deepcopy(toy.spec)
    _rows(spec).append(_copy("nz.test.order", "nz.open", RANK, "toy_order"))
    return spec


def test_a_copy_of_a_copy_cannot_supply_a_mask(toy):
    spec = _order(toy)
    _rows(spec).append(_copy("nz.test.copy", "nz.as", "toy_order", "toy_copy"))
    # No slice names the copy. Only the resolved counterfactual parameter does.
    _way_mask(spec, "toy_copy")
    message = _composition_error(toy, spec)
    assert "nz.test.what_if" in message and "nz.test.copy" in message
    assert "toy_copy" in message


def test_a_target_cannot_name_a_rank_in_its_references(toy):
    spec = _order(toy)
    _way_target(spec, "toy_order")
    message = _composition_error(toy, spec)
    assert "nz.targets.compile" in message and "nz.test.order" in message
    assert "toy_order" in message


def test_an_extension_cannot_copy_the_order(toy):
    def extension(spec, config, skeleton):
        return (
            Node(
                "nz.test.copy",
                "transport.group_columns@1",
                population="nz.as",
                inputs=(Slice("person", ("toy_order",)),),
                outputs=(Owned("person", "toy_copy", "float64"),),
                params={
                    "group": "household",
                    "declaration": _columns_text("toy_copy", ["column", "toy_order"]),
                },
            ),
        )

    config = replace(toy.config, extensions=(extension,))
    with pytest.raises(ValueError, match="nz.test.copy.*toy_order.*nz.test.order"):
        compose.compose_transport_graph(_order(toy), config)


def test_an_ordered_choice_can_use_the_order_and_pass_on_its_flag(toy):
    spec = _order(toy)
    assignment = {
        "eligible": [{"column": "toy_order", "operator": "gt", "value": 0}],
        "outputs": {"flag": FLAG},
    }
    _rows(spec).append(
        _node(
            "nz.test.choose",
            "takeup.assign_ordered@1",
            population="nz.open",
            inputs=[_slice("person", ["toy_order"])],
            outputs=[_owned("person", FLAG, "bool")],
            params={"assignment": _text(assignment)},
        )
    )
    _way_rules_slice(spec, FLAG)
    compose.compose_transport_graph(spec, toy.config)


def _choice(class_column):
    """A choice that writes a class. The kernel hands on the class it reads."""
    assignment = {
        "class_column": class_column,
        "outputs": {"flag": FLAG, "class": "toy_class_used"},
    }
    return _node(
        "nz.test.choose",
        "takeup.assign_ordered@1",
        population="nz.open",
        inputs=[_slice("person", [class_column])],
        outputs=[
            _owned("person", FLAG, "bool"),
            _owned("person", "toy_class_used", "int64"),
        ],
        params={"assignment": _text(assignment)},
    )


def test_a_choice_hands_on_a_rank_as_its_class(toy):
    spec = _order(toy)
    _rows(spec).append(_choice("toy_order"))
    _way_rules_slice(spec, "toy_class_used")
    message = _composition_error(toy, spec)
    assert "nz.rules.pension" in message and "nz.test.choose" in message
    assert "toy_class_used" in message


def test_a_class_made_without_the_rank_may_go_on(toy):
    spec = _order(toy)
    _rows(spec).append(_copy("nz.test.class", "nz.open", "age", "toy_class"))
    _rows(spec).append(_choice("toy_class"))
    _way_rules_slice(spec, "toy_class_used")
    compose.compose_transport_graph(spec, toy.config)


@pytest.mark.parametrize(
    "declared",
    [
        {"columns": [{"entity": "person", "column": "k"}]},
        {"columns": [{"column": "k", "expression": ["column", RANK]}]},
        {"columns": None},
        {"columns": ["k", 1]},
        [],
        "no json",
    ],
)
def test_a_malformed_declaration_is_left_to_its_kernel(declared):
    ranks = {("person", RANK)}
    for kernel, name in (
        ("transport.group_columns@1", "declaration"),
        ("takeup.assign_ordered@1", "assignment"),
    ):
        node = Node(
            "nz.toy", kernel, population="nz.open", params={name: json.dumps(declared)}
        )
        assert list(compose._rank_copies(node, ranks)) == []


def test_a_second_rules_file_cannot_read_a_copy(toy):
    """A counterfactual names more rules files under ``components``."""
    spec = _order(toy)
    rows = spec["resources"]["axiom_rules_bindings"]["bindings"]
    (row,) = (item for item in rows if item["id"] == "family_housing")
    row["related_inputs"] = {"toy_input": "toy_order"}
    compiled = compile_graph(
        Graph(
            "nz",
            (SourceRef("toy", "toy@1"),),
            (
                Node(
                    "nz.open",
                    "toy.create@1",
                    sources=("toy",),
                    structural=StructuralDelta.CREATE,
                    outputs=(Owned("person", RANK, "float64"),),
                ),
                Node(
                    "nz.test.order",
                    "transport.group_columns@1",
                    population="nz.open",
                    outputs=(Owned("person", "toy_order", "float64"),),
                    params={
                        "group": "household",
                        "declaration": _columns_text("toy_order", ["column", RANK]),
                    },
                ),
                Node(
                    "nz.test.what_if",
                    "simulate.counterfactual@1",
                    population="nz.open",
                    params={
                        "components": _text(
                            [{"engine_ref": toy.config.engine_refs["family_housing"]}]
                        )
                    },
                ),
            ),
        )
    )
    with pytest.raises(ValueError, match="nz.test.what_if.*toy_order.*nz.test.order"):
        compose._check_rank_copies(
            spec, toy.config, compiled, frozenset({"nz.test.order"})
        )


def _mapped_order(toy, version=1):
    spec = _order(toy)
    mapping = copy.deepcopy(_row(spec, "nz.transport.qmap.employment_income"))
    mapping.update(
        id="nz.test.map",
        kernel=f"transport.quantile_map@{version}",
        population="nz.as",
        inputs=[_slice("person", ["toy_order"])],
        outputs=[_owned("person", "toy_order", "float64", rewrite=True)],
    )
    mapping["params"]["column"] = "toy_order"
    _rows(spec).append(mapping)
    return spec


@pytest.mark.parametrize("version", [1, 2, 3])
def test_a_quantile_map_can_rewrite_the_order(toy, version):
    compose.compose_transport_graph(_mapped_order(toy, version), toy.config)


def test_a_rule_can_read_the_euros_after_the_map(toy):
    spec = _mapped_order(toy)
    _way_override(spec, "toy_order")
    _also_reads(_row(spec, "nz.test.what_if"), "toy_order")
    compose.compose_transport_graph(spec, toy.config)


def test_a_gate_on_another_branch_still_reads_the_rank(toy):
    spec = _mapped_order(toy)
    _way_gate(spec, "toy_order")
    message = _composition_error(toy, spec)
    assert "nz.gates.terminal" in message and "nz.test.order" in message
    assert "toy_order" in message


# --- What is searched ----------------------------------------------------------


def _check_graph(graph, own=()):
    compose._check_rank_only_mentions(compose._rank_only_nodes(graph, frozenset(own)))


def _check(*nodes, own=()):
    _check_graph(Graph("nz", (), nodes), own)


def _params_node(**params):
    return Node("nz.test.node", "simulate.solve_zero@1", params=params)


@pytest.mark.parametrize("before", ["", " ", "\n\t"])
def test_no_spelling_of_the_json_text_hides_a_column(before):
    """The kernels read any JSON text, so the check does too."""
    plain = json.dumps([_source(RANK)])
    # JSON may write the first letter as an escape.
    escaped = plain.replace(RANK, f"{chr(92)}u0075{RANK[1:]}")
    assert RANK not in escaped and json.loads(escaped) == json.loads(plain)
    for text in (plain, escaped, json.dumps({"later": escaped})):
        with pytest.raises(ValueError, match="source_column"):
            _check(_params_node(input_overrides=before + text))
    other = json.dumps([_source("us_pension_rank_2")])
    _check(_params_node(input_overrides=before + other))


def test_a_new_field_of_a_node_or_a_graph_is_searched():
    @dataclass(frozen=True)
    class LaterNode(Node):
        ranked_by: str = ""

    @dataclass(frozen=True)
    class LaterGraph(Graph):
        ranked_by: str = ""

    # Not even on a kernel that may read them.
    node = LaterNode("nz.test.node", "transport.group_columns@1", ranked_by=RANK)
    with pytest.raises(ValueError, match="node 'nz.test.node' ranked_by"):
        _check(node, own=[node.id])
    with pytest.raises(ValueError, match="the graph's ranked_by"):
        _check_graph(LaterGraph("nz", (), (), ranked_by=RANK))
    with pytest.raises(ValueError, match=r"the graph's mass_partition\[1\]"):
        _check_graph(Graph("nz", (), (), mass_partition=("person", RECORD)))


# --- What stays allowed --------------------------------------------------------


def _belgian_nodes():
    """The nodes of Belgium's pension step that name either column.

    ``tools/build_be_transport_graph.py`` builds them on the pension branch, in
    ``pension_receipt_nodes``. The expressions are shorter here. The other
    nodes of the step read the class, the flag and the order that these make.
    """

    def person(*columns):
        return (Slice("person", columns), Slice("household", ("source_household_id",)))

    pool = _columns_text("pension_standin_class", ["where", _is_retired(RECORD), 1, 99])
    order = _columns_text(
        "pension_standin_order",
        ["where", ["gt", ["column", RANK], 0], ["column", RANK], 0.0],
    )
    receipt = {
        "stage": "receipt",
        "flag": "pension_standin",
        "record": RECORD,
        "record_values": ["retirement", "survivor", "no_reason"],
        "age": "age",
        "minimum_age": 60,
        "groups": [],
        "outputs": ["receives_legal_pension"],
    }
    return (
        Node(
            "be.pensions.pool",
            "transport.group_columns@1",
            population="be.central",
            inputs=person("age", RECORD),
            outputs=(Owned("person", "pension_standin_class", "int64"),),
            params={"group": "household", "declaration": pool},
        ),
        Node(
            "be.pensions.order",
            "transport.group_columns@1",
            population="be.central",
            inputs=person("pension_standin", RANK, RECORD),
            outputs=(Owned("person", "pension_standin_order", "float64"),),
            params={"group": "household", "declaration": order},
        ),
        Node(
            "be.pensions.receipt",
            "pensions.boundary@1",
            population="be.central",
            inputs=(Slice("person", ("age", "pension_standin", RECORD)),),
            outputs=(Owned("person", "receives_legal_pension", "bool"),),
            params={"declaration": _text(receipt)},
        ),
    )


def test_belgiums_pension_step_may_read_both():
    nodes = _belgian_nodes()
    _check(*nodes, own=[node.id for node in nodes])


def test_an_ordered_choice_may_read_both_in_its_predicates():
    predicate = {"column": RECORD, "operator": "eq", "value": "retirement"}
    assignment = {
        "class_column": "toy_class",
        "input_domains": {RECORD: {"values": ["none", "retirement"]}},
        "eligible": [predicate],
        "cells": [{"name": "toy", "predicates": [predicate]}],
    }
    node = Node(
        "nz.test.choose",
        "takeup.assign_ordered@1",
        inputs=(Slice("person", (RECORD,)),),
        params={"assignment": _text(assignment)},
    )
    _check(node, own=[node.id])
    numerator = {**assignment, "cells": [{"name": "toy", "numerator": [RECORD]}]}
    with pytest.raises(ValueError, match=r"cells\[0\].numerator\[0\]"):
        _check(replace(node, params={"assignment": _text(numerator)}), own=[node.id])


def test_a_reader_may_name_them_nowhere_else():
    pool = _belgian_nodes()[0]
    renamed = replace(pool, outputs=(Owned("person", RANK, "float64"),))
    masked = replace(pool, inputs=(Slice("person", (RECORD,), rows=RECORD),))
    named = {**pool.params, "group": RECORD}
    for node, path in (
        (renamed, r"outputs\[0\].column"),
        (masked, r"inputs\[0\].rows"),
        (replace(pool, params=named), "params.group"),
        (replace(pool, kernel="measure.combine@1"), r"inputs\[0\].columns\[1\]"),
    ):
        with pytest.raises(ValueError, match=f"'be.pensions.pool' {path}"):
            _check(node, own=[pool.id])


def test_an_extension_may_read_neither(toy):
    """A country's builder checks its own graph's readers, and no extension's."""

    def extension(spec, config, skeleton):
        branch = Node(
            "nz.test.branch",
            "transport.boundary@1",
            structural=StructuralDelta.FILTER,
            base="nz.as",
            inputs=(Slice("person", ("age",)),),
        )
        node = Node(
            "nz.test.flag",
            "transport.group_columns@1",
            population=branch.id,
            inputs=(Slice("person", (RECORD,)),),
            outputs=(Owned("person", FLAG, "bool"),),
            params={
                "group": "household",
                "declaration": _columns_text(FLAG, _is_retired(RECORD)),
            },
        )
        return branch, node

    config = replace(toy.config, extensions=(toy_extension, extension))
    with pytest.raises(ValueError, match="only a node of the country's own graph"):
        compose.compose_transport_graph(toy.spec, config)


@pytest.mark.parametrize("country", ["nz", "be"])
def test_only_the_concept_mapping_of_a_country_names_them_today(country):
    """Every resource is searched, also those that a parameter points to."""
    spec = compose.load_transport_spec(country)
    named = {
        name
        for name, document in spec["resources"].items()
        if any(column in json.dumps(document) for column in RANK_ONLY)
    }
    assert named == {"concept_mapping"}
    compose._check_rank_only_mentions(compose._rank_only_resources(spec))


# --- The support roster --------------------------------------------------------


def _with_flag(toy, *reads):
    """The toy spec with a flag derived from ``reads``, which the battery reads.

    The package node carries the roster as composition prepares it.
    """
    spec = copy.deepcopy(toy.spec)
    nodes = _rows(spec)
    battery = _also_reads(_row(spec, "nz.gates.terminal"), FLAG)
    package = _row(spec, "nz.package")
    package["params"]["support_roster"] = {"prepared": "support_roster"}
    nodes.insert(
        nodes.index(battery),
        _node(
            "nz.test.flag",
            "transport.group_columns@1",
            population=battery["population"],
            inputs=[_slice("person", reads)],
            outputs=[_owned("person", FLAG, "bool")],
            params={
                "group": "household",
                "declaration": _columns_text(FLAG, _is_retired(reads[-1])),
            },
        ),
    )
    return spec


def _flag_row(toy, *reads):
    spec = _with_flag(toy, *reads)
    if RANK in reads:
        # The rank-derived flag is refused before the gate can run. Check the
        # roster itself still marks that source as uncovered.
        message = _composition_error(toy, spec)
        assert "nz.gates.terminal" in message and "nz.test.flag" in message
        roster = compose._support_roster(spec)
    else:
        graph = compose.compose_transport_graph(spec, toy.config)
        roster = json.loads(graph.node("nz.package").params["support_roster"])
    (row,) = (row for row in roster["columns"] if row["column"] == FLAG)
    return row


def _gate_failures(row):
    """What the support gate says of one roster row."""
    empty = dict.fromkeys(
        (
            "realized_min",
            "realized_max",
            "expected_min",
            "expected_max",
            "expected_categories",
            "records_outside",
            "weighted_outside",
        )
    )
    sources = [
        {key: source[key] for key in ("entity", "column", "class")}
        for source in row.get("sources", ())
    ]
    document = {
        "columns": [
            {**empty, **row, "sources": sources, "reason": row.get("reason")},
        ],
        "structural_columns": [],
    }
    result = _support(
        donor_support_bounds=EvidenceDocument(
            kind="transport_donor_support_bounds", sha256="0" * 64, document=document
        ),
        graph_evidence={},
        frame=None,
        structural_columns=[],
    )
    label = f"person.{row['column']} ("
    return [line for line in result.failures if line.startswith(label)]


@pytest.mark.parametrize("column", RANK_ONLY)
def test_a_flag_derived_from_a_rank_only_column_fails_the_support_gate(toy, column):
    row = _flag_row(toy, "age", column)
    assert row["class"] == "derived"
    classes = {source["column"]: source["class"] for source in row["sources"]}
    assert classes == {"age": "copied", column: "uncovered"}
    (line,) = _gate_failures(row)
    assert line.startswith(
        f"person.{FLAG} (derived): sources without coverage: "
        f"person.{column} (uncovered). "
    )


def test_the_same_flag_from_age_alone_passes(toy):
    row = _flag_row(toy, "age")
    assert [source["class"] for source in row["sources"]] == ["copied"]
    assert _gate_failures(row) == []
