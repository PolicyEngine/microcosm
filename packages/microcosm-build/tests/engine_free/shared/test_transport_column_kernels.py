"""Column wrappers on synthetic donor graphs and generated concept tables.

Hypothesis properties hold ids, row order, G4 differential equality, stable
take-up draws, eligibility implication, exclusivity and household rent mass.
The graph fixture uses production transport CREATE with a tiny synthetic H5;
every receipt, rule, rate and target here is a toy modelling choice.
"""

from __future__ import annotations

import json
from dataclasses import replace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.build.transport import column_kernels
from microcosm.build.transport.artifact_types import TARGET_SURFACE_TYPE
from microcosm.build.transport.column_kernels import (
    CONCEPTS_ENCODE,
    CONCEPTS_ENCODE_GROUPS,
    GROUP_COLUMNS,
    TAKEUP_ASSIGN,
    TRANSPORT_SCENARIO_OVERRIDE,
    TRANSPORT_UNIT_ATTRIBUTES,
    assign_receipts,
    register_column_kernels,
    validate_receipt_contract,
)
from microcosm.build.transport.target_kernels import compile_target_surface
from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame import concept_mapping as mapping_module
from microcosm.frame.adapters.axiom import NZ_SCHEMA
from microcosm.frame.concept_mapping import (
    ConceptMapping,
    GroupRule,
    Identity,
    InputBinding,
    InputDeclaration,
    StateBinding,
    TakeUpThreshold,
)
from microcosm.frame.concepts import (
    CONCEPTS,
    ContentBasis,
    derive_take_up_draws,
    split_for_transport,
)
from microcosm.frame.input_closure import (
    ClosureEntry,
    InputClosure,
    Knob,
    UndeterminedPolicy,
    apply_defaults,
    resolve_judgments,
)
from microcosm.frame.unit_construction import (
    MultiUnitRule,
    TaxUnitRule,
    UnitDeclaration,
    benefit_unit_attributes,
    benefit_unit_membership,
    build_benefit_units,
    units_per_household,
)
from microcosm.graph import (
    ArtifactValue,
    KernelContext,
    Node,
    NumericScope,
    Owned,
    SeedSource,
    Slice,
    StructuralDelta,
)
from microcosm.graph.population import dtype_for_token
from test_support.microcosm_build.first_party_imports import assert_an_edit_rekeys
from test_support.microcosm_build.transport_graph import (
    canonical_text,
    reference_document,
    reference_row,
    toy_fact,
    write_facts,
)
from test_support.microcosm_build.transport_population import (
    UNIT_RULE as DONOR_UNIT_RULE,
)
from test_support.microcosm_build.transport_population import (
    digest,
    direct_population,
    population_graph,
    population_registry,
    run_population,
    write_population_sources,
)
from test_support.microcosm_frame.concept_frames import concept_frames
from test_support.paths import paths_for

PROPERTY = settings(max_examples=35, deadline=None, database=None)
GRAPH_PROPERTY = settings(
    max_examples=6,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
PERSON_PATH = "xx/person.yaml"
GROUP_PATH = "xx/group.yaml"
OTHER_PATH = "xx/other.yaml"
RESOURCE_SHA = "b" * 64
# Generated frames include unrelated co-resident parents. The toy rule makes
# their child's placement explicit instead of refusing those valid frames.
UNIT_RULE = replace(DONOR_UNIT_RULE, split_parents="first_parent_unit")


def _binding(name, entity, concept, *, group_rule=None, module=None, transform=None):
    return InputBinding(
        engine_input=name,
        engine_entity=entity,
        concepts=(concept,),
        transform=Identity() if transform is None else transform,
        relation="exact",
        note="Synthetic exact input, not a statutory definition.",
        group_rule=group_rule,
        module=(PERSON_PATH if entity == "Person" else GROUP_PATH)
        if module is None
        else module,
        canonical_input=f"xx:{entity}#input.{name}",
    )


def _mapping_with(bindings, correspondence=None):
    return ConceptMapping(
        engine="axiom:xx",
        engine_version="synthetic",
        entity_correspondence=correspondence
        or {"person": "Person", "household": "Household"},
        input_declaration=InputDeclaration.USAGE_INFERRED,
        bindings=tuple(bindings),
        unmapped={
            item.id: "Outside this synthetic mapping."
            for item in CONCEPTS
            if item.id
            not in {concept for binding in bindings for concept in binding.reads}
        },
    )


BINDINGS = (
    _binding("input_age", "Person", "fact:person.age"),
    _binding("input_income", "Person", "fact:person.employment_income"),
    _binding(
        "input_assets",
        "Family",
        "fact:person.liquid_financial_assets",
        group_rule="sum_over_members",
    ),
    _binding(
        "input_rent",
        "Family",
        "fact:household.rent",
        group_rule="allocate_to_reference_unit",
    ),
)
MAPPING = _mapping_with(BINDINGS)
STATES = (
    StateBinding(
        engine_input="input_non_beneficiary",
        engine_entity="Family",
        columns=(
            "person.receives_alpha",
            "person.receives_beta",
            "person.receives_super",
        ),
        test="any_true",
        group_rule=GroupRule.ANY_MEMBER,
        negate=True,
        note="Synthetic receipt state.",
        module=GROUP_PATH,
        canonical_input="xx:Family#input.input_non_beneficiary",
    ),
    StateBinding(
        engine_input="input_support_channel",
        engine_entity="Family",
        columns=("household.donor_support_stratum",),
        test="equals",
        value="us:asec",
        group_rule=GroupRule.HOUSEHOLD_VALUE,
        note="Synthetic donor-channel indicator.",
        module=GROUP_PATH,
        canonical_input="xx:Family#input.input_support_channel",
    ),
)
CLOSURE = InputClosure(
    country="xx",
    content_basis=ContentBasis.TRANSPORT,
    mapping_engine=MAPPING.engine,
    mapping_engine_version=MAPPING.engine_version,
    surface_rulespec_commit="synthetic",
    surface_engine_repository="toy/engine",
    surface_engine_commit="synthetic",
    modules={PERSON_PATH: RESOURCE_SHA, GROUP_PATH: RESOURCE_SHA},
    engine_optional_evidence="Synthetic engine declares no optional inputs.",
    undetermined=UndeterminedPolicy(
        action="refuse",
        reason="Toy refusal.",
        alternatives=("not_eligible", "eligible"),
        new_default=False,
    ),
    knobs=(
        Knob(
            name="asset_test",
            kind="switch_zeroes",
            targets=("input_assets",),
            central=True,
            values=(),
            method_card_row="toy",
            note="Toy zero-assets alternative.",
        ),
        Knob(
            name="rent_allocation",
            kind="allocation",
            targets=("input_rent",),
            central="reference_unit",
            values=("reference_unit", "per_adult_share"),
            method_card_row="toy",
            note="Toy rent allocation.",
        ),
        Knob(
            name="rent_factor",
            kind="factor",
            targets=("input_rent",),
            central=1.0,
            values=(),
            method_card_row="toy",
            note="Toy scaling.",
        ),
        Knob(
            name="channel_column",
            kind="state_column",
            targets=("household.donor_support_stratum",),
            central="donor_support_stratum",
            values=("donor_support_stratum", "tenure"),
            method_card_row="toy",
            note="Toy state replacement.",
        ),
    ),
    entries=tuple(
        ClosureEntry(
            module=binding.module,
            entity=binding.engine_entity,
            input=binding.engine_input,
            closure_class="encoded",
            encoded_by="concept_binding",
        )
        for binding in BINDINGS
    )
    + tuple(
        ClosureEntry(
            module=GROUP_PATH,
            entity="Family",
            input=state.engine_input,
            closure_class="encoded",
            encoded_by="state_binding",
            state_binding=state,
            reason="Toy state.",
        )
        for state in STATES
    )
    + (
        ClosureEntry(
            module=PERSON_PATH,
            entity="Person",
            input="eligibility_code",
            closure_class="defaulted",
            value=1,
            reason="Synthetic determined eligibility.",
            citation="Toy fixture.",
        ),
        ClosureEntry(
            module=GROUP_PATH,
            entity="Family",
            input="input_default",
            closure_class="defaulted",
            value=False,
            reason="Synthetic default.",
            citation="Toy fixture.",
        ),
    ),
)
CHILD_PATH = "xx/child.yaml"
CHILD_DEFAULTS_PATH = "xx/child_defaults.yaml"
DEPENDANT_PATH = "xx/dependant.yaml"


def _default(module, entity, name, value):
    return ClosureEntry(
        module=module,
        entity=entity,
        input=name,
        closure_class="defaulted",
        value=value,
        reason="Synthetic default.",
        citation="Toy fixture.",
    )


# Two person_role entities: Child has a module that binds an input and
# defaults another, and a second module that only defaults.
ROLE_MAPPING = _mapping_with(
    (
        *BINDINGS,
        _binding(
            "child_age",
            "Child",
            "fact:person.age",
            group_rule="person_role",
            module=CHILD_PATH,
        ),
        _binding(
            "dependant_age",
            "Dependant",
            "fact:person.age",
            group_rule="person_role",
            module=DEPENDANT_PATH,
        ),
    )
)
CHILD_ENCODED = ClosureEntry(
    module=CHILD_PATH,
    entity="Child",
    input="child_age",
    closure_class="encoded",
    encoded_by="concept_binding",
)
DEPENDANT_ENCODED = ClosureEntry(
    module=DEPENDANT_PATH,
    entity="Dependant",
    input="dependant_age",
    closure_class="encoded",
    encoded_by="concept_binding",
)
ROLE_CLOSURE = replace(
    CLOSURE,
    modules={
        **CLOSURE.modules,
        CHILD_PATH: RESOURCE_SHA,
        CHILD_DEFAULTS_PATH: RESOURCE_SHA,
        DEPENDANT_PATH: RESOURCE_SHA,
    },
    entries=(
        *CLOSURE.entries,
        CHILD_ENCODED,
        DEPENDANT_ENCODED,
        _default(CHILD_PATH, "Child", "child_in_care", False),
        _default(CHILD_DEFAULTS_PATH, "Child", "child_rate", 0.5),
        _default(DEPENDANT_PATH, "Dependant", "dependant_in_care", False),
    ),
)


def _rule_params(rule=UNIT_RULE):
    return {
        "unit_rule": canonical_text(rule.to_dict()),
        "unit_rule_sha256": digest(rule.to_dict()),
    }


def _encode_params(
    *, groups=False, knobs=None, mapping=MAPPING, closure=CLOSURE, paths=None
):
    params = {
        "mapping": canonical_text(mapping.to_dict()),
        "mapping_sha256": digest(mapping.to_dict()),
        "closure": canonical_text(closure.to_dict()),
        "closure_sha256": digest(closure.to_dict()),
        "rulespec_paths": paths or (GROUP_PATH if groups else PERSON_PATH,),
    }
    if groups:
        params.update(_rule_params())
        params["engine_entity"] = "Family"
    if knobs is not None:
        params.update(knobs=canonical_text(knobs), scenario_sha256=digest(knobs))
    return params


def _contract(rate=0.6):
    return {
        "seed_column": "take_up_seed",
        "programs": [
            {
                "program": "xx.alpha",
                "output": "receives_alpha",
                "judgment_column": "eligibility_code",
                "payment_column": "input_income",
                "rate": rate,
            },
            {
                "program": "xx.beta",
                "output": "receives_beta",
                "judgment_column": "eligibility_code",
                "payment_column": "input_income",
                "rate": rate,
            },
            {
                "program": "xx.super",
                "output": "receives_super",
                "judgment_column": "eligibility_code",
                "rate": rate,
            },
        ],
        "exclusion_groups": [["receives_alpha", "receives_beta", "receives_super"]],
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("rate", None, "rate must be a number"),
        ("rate", True, "rate must be a number"),
        ("rate", -1, "rate must be finite and non-negative"),
        ("rate", float("nan"), "rate must be finite and non-negative"),
        ("rate", 2, "rate must lie on"),
        ("payment_column", "", "payment_column must be non-empty text"),
        ("exclude_columns", None, "exclude_columns must be distinct columns"),
        ("exclude_columns", ["same", "same"], "exclude_columns must be distinct"),
        ("exclude_columns", [None], "exclude column must be non-empty text"),
        ("target", None, "target must be non-empty text"),
        ("target_measure", None, "target_measure must be non-empty text"),
    ],
)
def test_receipt_contract_refuses_invalid_program_fields_without_person_data(
    field, value, message
):
    contract = _contract(1)
    program = contract["programs"][0]
    if field in {"target", "target_measure"}:
        del program["rate"]
        program["target"] = "toy_target"
    program[field] = value
    with pytest.raises(ValueError, match=message):
        validate_receipt_contract(contract)
    with pytest.raises(ValueError, match=message):
        assign_receipts(pd.DataFrame(), contract)


def test_receipt_contract_allows_optional_null_payment_without_person_data():
    contract = _contract(1)
    program = contract["programs"][0]
    program["payment_column"] = None
    del program["rate"]
    program["target"] = "toy_target"
    seed_column, programs, groups = validate_receipt_contract(contract)
    assert seed_column == contract["seed_column"]
    assert programs[0]["payment_column"] is None
    assert programs[0]["target"] == "toy_target"
    assert groups == contract["exclusion_groups"]


def _context(kernel, frame, params, outputs, *, artifacts=None):
    node = Node("toy", kernel.ref, population="open", params=params, outputs=outputs)
    return KernelContext(
        node=node,
        tables={
            entity: frame.table(entity).copy(deep=True)
            for entity in frame.schema.entities
        },
        weights={
            entity: frame.resolve_weights(entity) for entity in frame.schema.entities
        },
        strata=frame.strata.copy(deep=True),
        params=node.params,
        rng=np.random.default_rng(1),
        artifacts={} if artifacts is None else artifacts,
    )


@PROPERTY
@given(tables=concept_frames(max_households=2, max_members=3))
def test_group_encoding_requires_one_selected_declared_unit(tables):
    frame = _generated_frame(tables)
    params = {**_encode_params(groups=True), "unit_entity": "tax_unit"}
    with pytest.raises(ValueError, match="exactly one declared unit"):
        CONCEPTS_ENCODE_GROUPS.run(
            _context(
                CONCEPTS_ENCODE_GROUPS,
                frame,
                params,
                (Owned("family", "input_assets", "float64"),),
            )
        )
    declaration = MultiUnitRule(
        units=(
            UnitDeclaration(kind="benefit_unit", rule=UNIT_RULE),
            UnitDeclaration(
                kind="tax_unit",
                rule=TaxUnitRule(
                    entity="tax_unit",
                    pairing_eligibility_column="explicit_eligibility",
                    provenance={"eligibility": "Synthetic unused declaration."},
                ),
            ),
        )
    )
    document = declaration.to_dict()
    base_params = _encode_params(
        groups=True,
        knobs={
            "rent_allocation": "reference_unit",
            "asset_test": True,
            "rent_factor": 1.0,
        },
    )
    versioned = {
        **base_params,
        "unit_rule": canonical_text(document),
        "unit_rule_sha256": digest(document),
    }
    outputs = (Owned("family", "input_assets", "float64"),)
    with pytest.raises(ValueError, match="requires unit_entity"):
        CONCEPTS_ENCODE_GROUPS.run(
            _context(CONCEPTS_ENCODE_GROUPS, frame, versioned, outputs)
        )
    expected = CONCEPTS_ENCODE_GROUPS.run(
        _context(CONCEPTS_ENCODE_GROUPS, frame, base_params, outputs)
    )
    actual = CONCEPTS_ENCODE_GROUPS.run(
        _context(
            CONCEPTS_ENCODE_GROUPS,
            frame,
            {**versioned, "unit_entity": "family"},
            outputs,
        )
    )
    pd.testing.assert_series_equal(
        actual.columns["family", "input_assets"],
        expected.columns["family", "input_assets"],
    )


def _generated_frame(tables):
    tables, _ = split_for_transport(tables)
    person = tables["person"].copy()
    household = tables["household"].sort_values("household_id").reset_index(drop=True)
    units, members = build_benefit_units(person, household, UNIT_RULE)
    person[UNIT_RULE.membership_column] = members
    person["receives_alpha"] = False
    person["receives_beta"] = False
    person["receives_super"] = False
    household["donor_support_stratum"] = pd.array(
        ["us:asec"] * len(household), dtype="string"
    )
    return Frame(
        {"person": person, "household": household, "family": units},
        NZ_SCHEMA,
        {"household": Weights(np.ones(len(household)), WeightKind.DESIGN)},
        pd.Series(["toy"] * len(person), name="stratum"),
    )


def _assert_column(result, frame, entity, column, expected):
    actual = result.columns[entity, column]
    assert actual.index.tolist() == frame.table(entity)[f"{entity}_id"].tolist()
    assert actual.tolist() == expected.tolist()


def _groups_context(frame, declarations):
    outputs = tuple(
        Owned(entity, name, dtype) for entity, name, dtype, _ in declarations
    )
    params = {
        "group": "family",
        "declaration": canonical_text(
            {
                "columns": [
                    {"entity": entity, "column": name, "expression": expression}
                    for entity, name, _, expression in declarations
                ]
            }
        ),
    }
    return _context(GROUP_COLUMNS, frame, params, outputs)


@PROPERTY
@given(tables=concept_frames(max_households=3, max_members=4))
def test_group_columns_reduce_then_broadcast_by_membership(tables):
    frame = _generated_frame(tables)
    person, family = frame.person, frame.table("family")
    context = _groups_context(
        frame,
        [
            ("person", "child", "bool", ["le", ["column", "age"], 17]),
            ("family", "count", "int64", ["sum", "child"]),
            ("family", "any_child", "bool", ["max", "child"]),
            ("person", "in_family_with_child", "bool", ["broadcast", "any_child"]),
        ],
    )
    result = GROUP_COLUMNS.run(context)
    child = person.age <= 17
    counts = child.groupby(person.person_family_id).sum()
    _assert_column(result, frame, "family", "count", family.family_id.map(counts))
    _assert_column(
        result, frame, "family", "any_child", family.family_id.map(counts) > 0
    )
    _assert_column(
        result,
        frame,
        "person",
        "in_family_with_child",
        person.person_family_id.map(counts) > 0,
    )
    assert "child" not in context.tables["person"]


@pytest.mark.parametrize(
    "expression, error",
    [
        (["column", "absent"], "cannot read"),
        (["broadcast", "age"], "invalid family operation"),
        (["min", "age"], "invalid family operation"),
        (["and", True, 1], "requires booleans"),
        (["where", 1, True, False], "invalid family operation"),
    ],
)
def test_group_columns_reject_invalid_inputs(tmp_path, expression, error):
    frame = _donor_frame(write_population_sources(tmp_path))
    context = _groups_context(frame, [("family", "output", "bool", expression)])
    with pytest.raises(ValueError, match=error):
        GROUP_COLUMNS.run(context)


@PROPERTY
@pytest.mark.parametrize("cited_spec", [False, True])
@given(tables=concept_frames(max_households=3, max_members=4))
def test_unit_attributes_equal_g4_and_keep_ids_and_order(tables, cited_spec):
    frame = _generated_frame(tables)
    family = frame.table("family")
    person = frame.person
    expected = benefit_unit_attributes(
        person, family, person[UNIT_RULE.membership_column], UNIT_RULE
    )
    # The input-bridge aliases share the wrapped function's adult composition.
    expected["is_partnered"] = expected["is_couple"]
    expected["is_single"] = ~expected["is_couple"]
    outputs = tuple(
        Owned(
            "family",
            column,
            "string" if column == "family_type" else str(expected[column].dtype),
        )
        for column in expected
        if column != "family_id"
    ) + (Owned("household", "n_family_units", "int64"),)
    params = _rule_params()
    if cited_spec:
        path = (
            paths_for("microcosm-build").package
            / "src/microcosm/build/nz/benefit_unit_rule.json"
        )
        document = json.loads(path.read_text(encoding="utf-8"))
        params = {
            **params,
            "unit_rule": canonical_text(document),
            "unit_rule_sha256": digest(document),
        }
    result = TRANSPORT_UNIT_ATTRIBUTES.run(
        _context(TRANSPORT_UNIT_ATTRIBUTES, frame, params, outputs)
    )
    for output in outputs[:-1]:
        _assert_column(result, frame, "family", output.column, expected[output.column])
    # Text takes the graph's pinned Python string storage, not pyarrow's.
    assert result.columns["family", "family_type"].dtype == dtype_for_token("string")
    _assert_column(
        result,
        frame,
        "household",
        "n_family_units",
        units_per_household(frame.table("household"), family, UNIT_RULE),
    )
    assert np.array_equal(frame.person["person_id"], tables["person"]["person_id"])


@PROPERTY
@given(tables=concept_frames(max_households=3, max_members=4))
def test_person_encoding_equals_direct_mapping_and_defaults(tables):
    frame = _generated_frame(tables)
    outputs = (
        Owned("person", "input_age", "int64"),
        Owned("person", "input_income", "float64"),
        Owned("person", "eligibility_code", "int64"),
    )
    expected = apply_defaults(
        MAPPING.encode(
            {entity: frame.table(entity) for entity in ("person", "household")}
        ).tables["person"],
        CLOSURE.defaults(PERSON_PATH, "Person"),
    )
    result = CONCEPTS_ENCODE.run(
        _context(CONCEPTS_ENCODE, frame, _encode_params(), outputs)
    )
    for output in outputs:
        _assert_column(result, frame, "person", output.column, expected[output.column])


@PROPERTY
@given(tables=concept_frames(max_households=3, max_members=4))
def test_person_role_bindings_and_defaults_go_on_the_person_table(tables):
    frame = _generated_frame(tables)
    outputs = (
        Owned("person", "input_age", "int64"),
        Owned("person", "eligibility_code", "int64"),
        Owned("person", "child_age", "int64"),
        Owned("person", "child_in_care", "bool"),
        Owned("person", "child_rate", "float64"),
        Owned("person", "dependant_age", "int64"),
        Owned("person", "dependant_in_care", "bool"),
    )
    params = _encode_params(
        mapping=ROLE_MAPPING,
        closure=ROLE_CLOSURE,
        paths=(PERSON_PATH, CHILD_PATH, CHILD_DEFAULTS_PATH, DEPENDANT_PATH),
    )
    result = CONCEPTS_ENCODE.run(_context(CONCEPTS_ENCODE, frame, params, outputs))
    rows = len(frame.person)
    expected = {
        "input_age": frame.person["age"],
        "eligibility_code": pd.Series([1] * rows),
        "child_age": frame.person["age"],
        "child_in_care": pd.Series([False] * rows),
        "child_rate": pd.Series([0.5] * rows),
        "dependant_age": frame.person["age"],
        "dependant_in_care": pd.Series([False] * rows),
    }
    for output in outputs:
        _assert_column(result, frame, "person", output.column, expected[output.column])


@PROPERTY
@given(
    tables=concept_frames(max_households=3, max_members=4),
    role=st.booleans(),
    data=st.data(),
)
def test_without_person_role_defaults_encoding_matches_the_old_gather(
    tables, role, data
):
    # Before person_role entities joined the person table's entities, the
    # kernel gathered defaults for the correspondence's entities only. With
    # no closure root on a person_role entity, it writes the same bytes. This
    # checks the correspondence defaults; the test above and the merge
    # property below check the person_role defaults.
    frame = _generated_frame(tables)
    mapping = ROLE_MAPPING if role else MAPPING
    closure = replace(
        ROLE_CLOSURE,
        entries=(
            *CLOSURE.entries,
            *((CHILD_ENCODED, DEPENDANT_ENCODED) if role else ()),
        ),
    )
    others = sorted({binding.module for binding in mapping.bindings} - {PERSON_PATH})
    chosen = data.draw(st.lists(st.sampled_from(others), unique=True))
    paths = tuple(data.draw(st.permutations([PERSON_PATH, *chosen])))
    outputs = (
        Owned("person", "input_age", "int64"),
        Owned("person", "input_income", "float64"),
        Owned("person", "eligibility_code", "int64"),
        *((Owned("person", "child_age", "int64"),) if CHILD_PATH in paths else ()),
        *(
            (Owned("person", "dependant_age", "int64"),)
            if DEPENDANT_PATH in paths
            else ()
        ),
    )
    params = _encode_params(mapping=mapping, closure=closure, paths=paths)
    result = CONCEPTS_ENCODE.run(_context(CONCEPTS_ENCODE, frame, params, outputs))
    with mock.patch.object(ConceptMapping, "person_role_entities", return_value=()):
        old = CONCEPTS_ENCODE.run(_context(CONCEPTS_ENCODE, frame, params, outputs))
    expected_columns = {(output.entity, output.column) for output in outputs}
    assert result.columns.keys() == old.columns.keys() == expected_columns
    for key, values in result.columns.items():
        pd.testing.assert_series_equal(values, old.columns[key], check_exact=True)


# Names apart from every encoded input and fixture default, and values whose
# types differ where they compare equal (False == 0 == 0.0).
MERGE_NAMES = ("role_flag", "role_count", "role_share")
MERGE_VALUES = st.sampled_from([False, True, 0, 1, 0.0, 0.5])
DTYPE_TOKENS = {bool: "bool", int: "int64", float: "float64"}


@pytest.mark.parametrize(
    ("person_value", "child_value"),
    [(0, False), (0, 0.0), (False, 0.0), (1, True)],
    ids=["int-bool-zero", "int-float-zero", "bool-float-zero", "int-bool-one"],
)
@pytest.mark.parametrize(
    "child_first", [False, True], ids=["person-first", "child-first"]
)
def test_person_and_child_type_only_defaults_conflict(
    tmp_path, person_value, child_value, child_first
):
    # Pin the merge property's type-only refusal on every run, including
    # bool's subclass relationship with int in both gather orders.
    sources = write_population_sources(tmp_path / "sources")
    frame = _donor_frame(sources)
    closure = replace(
        ROLE_CLOSURE,
        entries=(
            *ROLE_CLOSURE.entries,
            _default(PERSON_PATH, "Person", "role_flag", person_value),
            _default(CHILD_DEFAULTS_PATH, "Child", "role_flag", child_value),
        ),
    )
    paths = (PERSON_PATH, CHILD_DEFAULTS_PATH)[:: -1 if child_first else 1]
    params = _encode_params(mapping=ROLE_MAPPING, closure=closure, paths=paths)
    outputs = (Owned("person", "role_flag", DTYPE_TOKENS[type(person_value)]),)
    with pytest.raises(ValueError, match="conflicting defaults"):
        CONCEPTS_ENCODE.run(_context(CONCEPTS_ENCODE, frame, params, outputs))


@PROPERTY
@given(
    tables=concept_frames(max_households=2, max_members=3),
    person=st.dictionaries(st.sampled_from(MERGE_NAMES), MERGE_VALUES, max_size=3),
    child=st.dictionaries(
        st.sampled_from(MERGE_NAMES), MERGE_VALUES, min_size=1, max_size=3
    ),
    child_first=st.booleans(),
)
def test_person_and_child_defaults_merge_on_the_person_table_or_refuse(
    tables, person, child, child_first
):
    # The person table's defaults merge into one set, in either gather
    # order: a name that Person and Child both default must agree in type
    # and value, or the kernel refuses. Otherwise each name gets one person
    # column holding its default.
    frame = _generated_frame(tables)
    closure = replace(
        ROLE_CLOSURE,
        entries=(
            *ROLE_CLOSURE.entries,
            *(_default(PERSON_PATH, "Person", k, v) for k, v in person.items()),
            *(_default(CHILD_DEFAULTS_PATH, "Child", k, v) for k, v in child.items()),
        ),
    )
    # The selected paths' order sets the gather order.
    paths = (PERSON_PATH, CHILD_DEFAULTS_PATH)[:: -1 if child_first else 1]
    merged = {**child, **person}
    outputs = tuple(
        Owned("person", name, DTYPE_TOKENS[type(value)])
        for name, value in sorted(merged.items())
    )
    params = _encode_params(mapping=ROLE_MAPPING, closure=closure, paths=paths)
    context = _context(CONCEPTS_ENCODE, frame, params, outputs)
    clash = any(
        name in person
        and (type(person[name]) is not type(value) or person[name] != value)
        for name, value in child.items()
    )
    if clash:
        with pytest.raises(ValueError, match="conflicting defaults"):
            CONCEPTS_ENCODE.run(context)
        return
    result = CONCEPTS_ENCODE.run(context)
    for name, value in merged.items():
        expected = pd.Series([value] * len(frame.person))
        _assert_column(result, frame, "person", name, expected)


@PROPERTY
@given(tables=concept_frames(max_households=2, max_members=3))
def test_group_kernels_refuse_a_person_role_entity(tables):
    # concepts.encode@1 writes a person_role entity's bindings and defaults
    # on the person table, so a group kernel refuses one as its engine
    # entity instead of writing its defaults on a unit table as well.
    frame = _generated_frame(tables)
    knobs = {
        "rent_allocation": "reference_unit",
        "asset_test": True,
        "rent_factor": 1.0,
    }
    params = _encode_params(
        groups=True,
        knobs=knobs,
        mapping=ROLE_MAPPING,
        closure=ROLE_CLOSURE,
        paths=(GROUP_PATH, CHILD_PATH),
    )
    family = (Owned("family", "input_assets", "float64", rewrite=True),)
    for kernel in (CONCEPTS_ENCODE_GROUPS, TRANSPORT_SCENARIO_OVERRIDE):
        # The same mapping still encodes its built units.
        result = kernel.run(_context(kernel, frame, params, family))
        assert list(result.columns) == [("family", "input_assets")]
        for entity, path, column, dtype in (
            ("Child", CHILD_PATH, "child_in_care", "bool"),
            ("Child", CHILD_DEFAULTS_PATH, "child_rate", "float64"),
            ("Dependant", DEPENDANT_PATH, "dependant_in_care", "bool"),
        ):
            role = {**params, "engine_entity": entity, "rulespec_paths": (path,)}
            output = (Owned("family", column, dtype, rewrite=True),)
            with pytest.raises(ValueError, match=f"'{entity}' holds persons in a role"):
                kernel.run(_context(kernel, frame, role, output))


@pytest.mark.parametrize(
    "kernel",
    [CONCEPTS_ENCODE_GROUPS, TRANSPORT_SCENARIO_OVERRIDE],
    ids=["encode-groups", "scenario-override"],
)
@pytest.mark.parametrize(
    ("frame_entity", "column", "dtype"),
    [
        ("person", "eligibility_code", "int64"),
        ("household", "household_flag", "bool"),
    ],
    ids=["person", "household"],
)
# The refusal follows the names the mapping declares, whatever they are.
@pytest.mark.parametrize(
    ("person", "household"),
    [("Person", "Household"), ("Individual", "Residence")],
    ids=["usual-names", "other-names"],
)
def test_group_kernels_refuse_a_correspondence_entity(
    tmp_path, kernel, frame_entity, column, dtype, person, household
):
    sources = write_population_sources(tmp_path / "sources")
    frame = _donor_frame(sources)

    def named(entity):
        return {"Person": person, "Household": household}.get(entity, entity)

    mapping = _mapping_with(
        tuple(
            replace(
                item,
                engine_entity=named(item.engine_entity),
                canonical_input=f"xx:{named(item.engine_entity)}"
                f"#input.{item.engine_input}",
            )
            for item in BINDINGS
        ),
        {"person": person, "household": household},
    )
    # Both entities have a default the unguarded kernel could write on
    # family rows, even though concepts.encode@1 owns their input tables.
    closure = replace(
        CLOSURE,
        entries=(
            *(replace(item, entity=named(item.entity)) for item in CLOSURE.entries),
            _default(PERSON_PATH, household, "household_flag", True),
        ),
    )
    engine_entity = mapping.entity_correspondence[frame_entity]
    params = {
        **_encode_params(
            groups=True,
            knobs={},
            mapping=mapping,
            closure=closure,
            paths=(PERSON_PATH,),
        ),
        "engine_entity": engine_entity,
    }
    outputs = (Owned("family", column, dtype, rewrite=True),)
    with pytest.raises(
        ValueError,
        match=f"'{engine_entity}' belongs on the {frame_entity} table, not built units",
    ):
        kernel.run(_context(kernel, frame, params, outputs))


def test_person_role_defaults_share_the_person_table_with_person_inputs(tmp_path):
    sources = write_population_sources(tmp_path / "sources")
    frame = _donor_frame(sources)
    rows = len(frame.person)
    other = _mapping_with(
        (
            *ROLE_MAPPING.bindings,
            _binding("input_other", "Person", "fact:person.age", module=OTHER_PATH),
        )
    )

    def run(entries=(), paths=(PERSON_PATH, CHILD_PATH), output=None, mapping=None):
        closure = replace(ROLE_CLOSURE, entries=(*ROLE_CLOSURE.entries, *entries))
        params = _encode_params(
            mapping=mapping or ROLE_MAPPING, closure=closure, paths=paths
        )
        owned = output or Owned("person", "child_in_care", "bool")
        return CONCEPTS_ENCODE.run(_context(CONCEPTS_ENCODE, frame, params, (owned,)))

    # The selected paths' order sets the gather order. In either order, a
    # Person default and a Child default that agree make one column, and
    # ones that disagree refuse.
    for paths in ((PERSON_PATH, CHILD_PATH), (CHILD_PATH, PERSON_PATH)):
        agreed = run(
            (_default(PERSON_PATH, "Person", "child_in_care", False),), paths=paths
        )
        _assert_column(
            agreed, frame, "person", "child_in_care", pd.Series([False] * rows)
        )
        with pytest.raises(ValueError, match="conflicting defaults"):
            run((_default(PERSON_PATH, "Person", "child_in_care", True),), paths=paths)
    # So does a Child default on a column a binding encodes.
    with pytest.raises(ValueError, match="already encoded"):
        run((_default(CHILD_PATH, "Child", "input_age", 3),))
    # A selected module that binds nothing still writes its defaults: the
    # whole mapping names the person_role entities.
    rate = Owned("person", "child_rate", "float64")
    alone = run(paths=(CHILD_DEFAULTS_PATH,), output=rate)
    _assert_column(alone, frame, "person", "child_rate", pd.Series([0.5] * rows))
    # A selected path is one the mapping binds or the closure lists, and
    # with a closure, one the closure lists.
    with pytest.raises(ValueError, match="unknown mapping paths"):
        run(paths=("xx/missing.yaml",))
    with pytest.raises(ValueError, match="closure has no paths"):
        run(paths=(OTHER_PATH,), mapping=other)


@PROPERTY
@given(
    tables=concept_frames(max_households=3, max_members=4),
    allocation=st.sampled_from(["reference_unit", "per_adult_share"]),
    asset_test=st.booleans(),
    factor=st.floats(min_value=0.5, max_value=2, allow_nan=False),
)
def test_group_and_scenario_encoding_equal_g4_and_conserve_rent(
    tables, allocation, asset_test, factor
):
    frame = _generated_frame(tables)
    knobs = {
        "rent_allocation": allocation,
        "asset_test": asset_test,
        "rent_factor": factor,
    }
    membership = benefit_unit_membership(
        frame.person,
        frame.table("family"),
        frame.person[UNIT_RULE.membership_column],
        UNIT_RULE,
    )
    expected = MAPPING.encode_groups(
        {entity: frame.table(entity) for entity in ("person", "household")},
        {"Family": membership},
        modules=(GROUP_PATH,),
        knobs=CLOSURE.group_knobs(knobs),
        state_bindings=CLOSURE.state_bindings(),
    ).tables["family"]
    outputs = (
        Owned("family", "input_assets", "float64", rewrite=True),
        Owned("family", "input_rent", "float64", rewrite=True),
        Owned("family", "input_non_beneficiary", "bool", rewrite=True),
        Owned("family", "input_support_channel", "bool", rewrite=True),
    )
    params = _encode_params(groups=True, knobs=knobs)
    for kernel in (CONCEPTS_ENCODE_GROUPS, TRANSPORT_SCENARIO_OVERRIDE):
        result = kernel.run(_context(kernel, frame, params, outputs))
        for output in outputs:
            _assert_column(
                result, frame, "family", output.column, expected[output.column]
            )
    rents = expected.groupby(frame.table("family")[UNIT_RULE.household_column])[
        "input_rent"
    ].sum()
    household_rents = (
        frame.table("household").set_index("household_id")["rent"] * factor
    )
    np.testing.assert_allclose(
        rents.reindex(household_rents.index), household_rents, rtol=1e-12
    )


@st.composite
def receipt_rows(draw):
    count = draw(st.integers(1, 15))
    codes = draw(st.lists(st.sampled_from([-1, 1]), min_size=count, max_size=count))
    seeds = draw(
        st.lists(
            st.floats(min_value=0, max_value=np.nextafter(1.0, 0), allow_nan=False),
            min_size=count,
            max_size=count,
        )
    )
    income = draw(
        st.lists(
            st.floats(min_value=-100, max_value=100, allow_nan=False),
            min_size=count,
            max_size=count,
        )
    )
    return pd.DataFrame(
        {
            "person_id": np.arange(count, dtype=np.int64) * 7 + 1,
            "eligibility_code": codes,
            "take_up_seed": seeds,
            "input_income": income,
        }
    )


@PROPERTY
@given(
    person=receipt_rows(),
    rate=st.floats(min_value=0, max_value=1, allow_nan=False),
    data=st.data(),
)
def test_receipts_imply_eligibility_positive_payment_and_exclusivity_and_stable_draws(
    person, rate, data
):
    contract = _contract(rate)
    out, audit = assign_receipts(person, contract)
    eligible = resolve_judgments(person["eligibility_code"].to_numpy(), "refuse")
    chosen = np.zeros(len(person), dtype=bool)
    for program in contract["programs"]:
        draws = derive_take_up_draws(
            person["take_up_seed"].to_numpy(), program["program"]
        )
        assert ((draws >= 0) & (draws < 1)).all()
        flags = out[program["output"]].to_numpy()
        permitted = eligible.copy()
        if "payment_column" in program:
            permitted &= person[program["payment_column"]].to_numpy() > 0
        expected = permitted & ~chosen & (draws < rate)
        np.testing.assert_array_equal(flags, expected)
        assert not (flags & ~permitted).any()
        chosen |= flags
    assert (out.iloc[:, 1:].sum(axis=1) <= 1).all()
    permutation = data.draw(st.permutations(range(len(person))))
    permuted, permuted_audit = assign_receipts(person.iloc[list(permutation)], contract)
    pd.testing.assert_frame_equal(
        out.set_index("person_id").sort_index(),
        permuted.set_index("person_id").sort_index(),
    )
    assert audit == permuted_audit


def _column_graph(sources, *, rate=0.6, knobs=None):
    graph = population_graph(sources, through="boundary")
    frame, _ = direct_population(sources)
    all_slices = tuple(
        Slice(
            entity,
            tuple(
                column
                for column in frame.table(entity)
                if column != f"{entity}_id"
                and not (
                    entity == "person"
                    and column.startswith("person_")
                    and column.endswith("_id")
                )
            ),
        )
        for entity in frame.schema.entities
    )
    attrs = Node(
        "nz.attributes",
        TRANSPORT_UNIT_ATTRIBUTES.ref,
        population="nz.open",
        inputs=all_slices,
        params=_rule_params(),
        outputs=(
            Owned("family", "family_type", "string"),
            Owned("family", "n_dependent_children", "int64"),
            Owned("family", "is_sole_parent", "bool"),
            Owned("family", "youngest_dependent_child_age", "Int64"),
            Owned("household", "n_family_units", "int64"),
        ),
    )
    encode = Node(
        "nz.encode",
        CONCEPTS_ENCODE.ref,
        population="nz.open",
        inputs=all_slices[:2],
        params=_encode_params(),
        outputs=(
            Owned("person", "input_age", "int64"),
            Owned("person", "input_income", "float64"),
            Owned("person", "eligibility_code", "int64"),
        ),
    )
    contract = _contract(rate)
    receipt = Node(
        "nz.receipts",
        TAKEUP_ASSIGN.ref,
        population="nz.open",
        inputs=(Slice("person", ("eligibility_code", "take_up_seed", "input_income")),),
        params={
            "receipt_contract": canonical_text(contract),
            "receipt_contract_sha256": digest(contract),
        },
        outputs=tuple(
            Owned("person", row["output"], "bool") for row in contract["programs"]
        ),
    )
    group_slices = (
        Slice(
            "person",
            all_slices[0].columns
            + tuple(row["output"] for row in contract["programs"]),
        ),
        all_slices[1],
        all_slices[2],
    )
    group_outputs = (
        Owned("family", "input_assets", "float64"),
        Owned("family", "input_rent", "float64"),
        Owned("family", "input_non_beneficiary", "bool"),
        Owned("family", "input_support_channel", "bool"),
        Owned("family", "input_default", "bool"),
    )
    group = Node(
        "nz.groups",
        CONCEPTS_ENCODE_GROUPS.ref,
        population="nz.open",
        inputs=group_slices,
        params=_encode_params(groups=True),
        outputs=group_outputs,
    )
    branch = Node(
        "nz.scenario",
        "transport.boundary@1",
        structural=StructuralDelta.FILTER,
        base="nz.open",
        inputs=(Slice("person", ("age",)),),
    )
    knobs = (
        {
            "asset_test": False,
            "rent_allocation": "per_adult_share",
            "channel_column": "tenure",
        }
        if knobs is None
        else knobs
    )
    scenario = Node(
        "nz.override",
        TRANSPORT_SCENARIO_OVERRIDE.ref,
        population=branch.id,
        inputs=group_slices,
        params=_encode_params(groups=True, knobs=knobs),
        outputs=tuple(replace(output, rewrite=True) for output in group_outputs[:4]),
    )
    return replace(
        graph, nodes=graph.nodes + (attrs, encode, receipt, group, branch, scenario)
    )


@GRAPH_PROPERTY
@given(
    rate=st.floats(min_value=0, max_value=1, allow_nan=False),
    factor=st.floats(min_value=0.5, max_value=2, allow_nan=False),
)
def test_each_column_kernel_runs_in_real_synthetic_donor_graph_and_rewrites_keep_order(
    tmp_path, rate, factor
):
    sources = write_population_sources(tmp_path / "sources")
    graph = _column_graph(
        sources, rate=rate, knobs={"rent_factor": factor, "asset_test": False}
    )
    registry = population_registry()
    register_column_kernels(registry)
    run = run_population(tmp_path / "run", sources, graph=graph, registry=registry)
    before = run.manifest.population("nz.open")
    after = run.manifest.population("nz.scenario")
    for entity in before.schema.entities:
        np.testing.assert_array_equal(
            before.table(entity)[f"{entity}_id"], after.table(entity)[f"{entity}_id"]
        )
    np.testing.assert_array_equal(after.table("family")["input_assets"], 0.0)
    np.testing.assert_allclose(
        after.table("family")["input_rent"],
        before.table("family")["input_rent"] * factor,
    )
    flags = before.person[["receives_alpha", "receives_beta", "receives_super"]]
    assert (flags.sum(axis=1) <= 1).all()
    assert not (flags["receives_alpha"] & (before.person["input_income"] <= 0)).any()
    assert not before.table("family")["input_default"].any()
    assert run.manifest.known_failures == ()


def test_take_up_refuses_undetermined_even_when_rate_zero_and_keeps_existing_exclusions():
    person = pd.DataFrame(
        {
            "person_id": [7],
            "eligibility_code": [0],
            "input_income": [10.0],
            "take_up_seed": [0.5],
        }
    )
    with pytest.raises(ValueError, match="undetermined"):
        assign_receipts(person, _contract(0))
    person["eligibility_code"] = 1
    person["existing_receipt"] = True
    contract = _contract(1)
    for row in contract["programs"]:
        row["exclude_columns"] = ["existing_receipt"]
    out, _ = assign_receipts(person, contract)
    assert list(out.columns) == [
        "person_id",
        *(program["output"] for program in contract["programs"]),
    ]
    assert out["person_id"].tolist() == [7]
    for program in contract["programs"]:
        assert out[program["output"]].tolist() == [False]
    assert person["existing_receipt"].tolist() == [True]
    allowed, _ = assign_receipts(person.assign(existing_receipt=False), contract)
    assert allowed["receives_alpha"].tolist() == [True]


def test_target_driven_receipts_bind_surface_and_report_expected_and_realized_mass(
    tmp_path,
):
    sources = write_population_sources(tmp_path / "sources")
    frame, _ = direct_population(sources)
    person = frame.person.copy()
    person["eligibility_code"] = 1
    person["input_income"] = person["employment_income"]
    frame = Frame(
        {
            "person": person,
            "household": frame.table("household"),
            "family": frame.table("family"),
        },
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )
    document = reference_document(
        [reference_row("toy_receipts", entity="person", measure="receives_alpha")]
    )
    facts = write_facts(
        tmp_path / "receipt-facts.jsonl",
        [toy_fact("toy_receipts", 60, entity="person")],
    )
    surface, _ = compile_target_surface(
        facts, document, country="xx", references_sha256=digest(document)
    )
    artifact = ArtifactValue(
        payload=surface,
        type=TARGET_SURFACE_TYPE,
        key=RESOURCE_SHA,
        producer_key=RESOURCE_SHA,
        numerics=NumericScope(),
    )
    contract = _contract(1)
    contract["programs"] = [
        {
            "program": "xx.alpha",
            "output": "receives_alpha",
            "judgment_column": "eligibility_code",
            "target": "toy_receipts",
        }
    ]
    contract["exclusion_groups"] = []
    params = {
        "receipt_contract": canonical_text(contract),
        "receipt_contract_sha256": digest(contract),
    }
    result = TAKEUP_ASSIGN.run(
        _context(
            TAKEUP_ASSIGN,
            frame,
            params,
            (Owned("person", "receives_alpha", "bool"),),
            artifacts={"surface": artifact},
        )
    )
    audit = result.receipt["programs"]["receives_alpha"]
    assert audit["target"] == 60
    assert audit["eligible_mass"] == 120
    assert audit["rate"] == 0.5
    direct, _ = assign_receipts(
        person,
        contract,
        weights=frame.resolve_weights("person").values,
        targets={"toy_receipts": 60},
    )
    _assert_column(result, frame, "person", "receives_alpha", direct["receives_alpha"])
    assert audit["realized_mass"] == sum(
        frame.resolve_weights("person").values[direct["receives_alpha"]]
    )
    with pytest.raises(ValueError, match="exceeds eligible"):
        assign_receipts(
            person,
            contract,
            weights=frame.resolve_weights("person").values,
            targets={"toy_receipts": 121},
        )
    money_document = reference_document(
        [reference_row("toy_receipts", entity="person", measure="input_income")]
    )
    money_surface, _ = compile_target_surface(
        facts, money_document, country="xx", references_sha256=digest(money_document)
    )
    with pytest.raises(ValueError, match="person count"):
        TAKEUP_ASSIGN.run(
            _context(
                TAKEUP_ASSIGN,
                frame,
                params,
                (Owned("person", "receives_alpha", "bool"),),
                artifacts={"surface": replace(artifact, payload=money_surface)},
            )
        )
    money_fact = toy_fact("toy_receipts", 60, entity="person")
    money_fact["observed_measure"]["unit"] = "NZD"
    wrong_unit_facts = write_facts(tmp_path / "monetary-facts.jsonl", [money_fact])
    wrong_unit_surface, _ = compile_target_surface(
        wrong_unit_facts, document, country="xx", references_sha256=digest(document)
    )
    with pytest.raises(ValueError, match="person count"):
        TAKEUP_ASSIGN.run(
            _context(
                TAKEUP_ASSIGN,
                frame,
                params,
                (Owned("person", "receives_alpha", "bool"),),
                artifacts={"surface": replace(artifact, payload=wrong_unit_surface)},
            )
        )
    # A v1 contract takes none of v2's optional parameters: each refuses as
    # unknown, exactly as before v2 existed.
    for name in (
        "calibration_bindings",
        "calibration_bindings_sha256",
        "profile_selection",
    ):
        with pytest.raises(ValueError, match=rf"unknown parameter\(s\): \['{name}'\]"):
            TAKEUP_ASSIGN.run(
                _context(
                    TAKEUP_ASSIGN,
                    frame,
                    {**params, name: "{}"},
                    (Owned("person", "receives_alpha", "bool"),),
                    artifacts={"surface": artifact},
                )
            )


def test_wrappers_refuse_missing_resource_ids_missing_columns_and_non_input_overrides(
    tmp_path,
):
    sources = write_population_sources(tmp_path / "sources")
    frame, _ = direct_population(sources)
    params = _encode_params()
    params.pop("mapping_sha256")
    with pytest.raises(ValueError, match="missing required"):
        CONCEPTS_ENCODE.run(
            _context(
                CONCEPTS_ENCODE, frame, params, (Owned("person", "input_age", "int64"),)
            )
        )
    with pytest.raises(ValueError, match="did not encode"):
        CONCEPTS_ENCODE.run(
            _context(
                CONCEPTS_ENCODE,
                frame,
                _encode_params(),
                (Owned("person", "unmapped_input", "float64"),),
            )
        )
    with pytest.raises(ValueError, match="sha256"):
        CONCEPTS_ENCODE.run(
            _context(
                CONCEPTS_ENCODE,
                frame,
                {**_encode_params(), "shares": "{}"},
                (Owned("person", "input_age", "int64"),),
            )
        )
    with pytest.raises(ValueError, match="non-text"):
        CONCEPTS_ENCODE.run(
            _context(
                CONCEPTS_ENCODE,
                frame,
                _encode_params(),
                (Owned("person", "input_age", "string"),),
            )
        )
    with pytest.raises(ValueError, match="non-boolean"):
        CONCEPTS_ENCODE.run(
            _context(
                CONCEPTS_ENCODE,
                frame,
                _encode_params(),
                (Owned("person", "input_age", "bool"),),
            )
        )
    huge_person = frame.person.copy()
    huge_person["age"] = np.int64(2**53 + 1)
    huge_frame = Frame(
        {
            "person": huge_person,
            "household": frame.table("household"),
            "family": frame.table("family"),
        },
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )
    with pytest.raises(ValueError, match="lose values"):
        CONCEPTS_ENCODE.run(
            _context(
                CONCEPTS_ENCODE,
                huge_frame,
                _encode_params(),
                (Owned("person", "input_age", "float64"),),
            )
        )
    complete = _context(
        CONCEPTS_ENCODE,
        frame,
        _encode_params(),
        (Owned("person", "input_age", "int64"),),
    )
    masked_person = complete.tables["person"].copy()
    masked_person["is_in_scope"] = True
    mask_context = replace(
        complete,
        tables={**complete.tables, "person": masked_person},
    )
    with pytest.raises(ValueError, match="all-row"):
        CONCEPTS_ENCODE.run(
            replace(
                mask_context,
                node=replace(
                    complete.node,
                    inputs=(
                        Slice("person", ("age", "is_in_scope"), rows="is_in_scope"),
                    ),
                ),
            )
        )
    with pytest.raises(ValueError, match="all-row"):
        CONCEPTS_ENCODE.run(
            replace(
                mask_context,
                node=replace(
                    complete.node,
                    inputs=(Slice("person", ("age", "is_in_scope")),),
                    outputs=(
                        Owned("person", "input_age", "int64", rows="is_in_scope"),
                    ),
                ),
            )
        )
    with pytest.raises(ValueError, match="declare a data-column slice"):
        CONCEPTS_ENCODE.run(
            replace(complete, tables={"person": complete.tables["person"]})
        )
    with pytest.raises(ValueError, match="rewrites"):
        TRANSPORT_SCENARIO_OVERRIDE.run(
            _context(
                TRANSPORT_SCENARIO_OVERRIDE,
                frame,
                _encode_params(groups=True, knobs={"asset_test": False}),
                (Owned("family", "input_assets", "float64"),),
            )
        )


def test_capabilities_are_deterministic_country_neutral_and_rekey_on_source_edits(
    tmp_path, monkeypatch
):
    for kernel in (
        TRANSPORT_UNIT_ATTRIBUTES,
        GROUP_COLUMNS,
        CONCEPTS_ENCODE,
        CONCEPTS_ENCODE_GROUPS,
        TRANSPORT_SCENARIO_OVERRIDE,
        TAKEUP_ASSIGN,
    ):
        assert "nz" not in kernel.ref
        assert kernel.capabilities.determinism.value == "deterministic"
        assert kernel.capabilities.consumes_se is False
        original_hash = kernel.implementation_hash()
        assert kernel.implementation_hash() == original_hash
        with monkeypatch.context() as patch:
            assert_an_edit_rekeys(kernel, column_kernels, tmp_path, patch)
        assert kernel.capabilities.seed_source is (
            SeedSource.KEYED if kernel is TAKEUP_ASSIGN else SeedSource.NONE
        )


def _donor_frame(sources, **person_columns):
    frame, _ = direct_population(sources)
    person = frame.person.copy()
    for name, value in person_columns.items():
        person[name] = value
    return Frame(
        {
            "person": person,
            "household": frame.table("household"),
            "family": frame.table("family"),
        },
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )


TAKE_UP_RATES = {"xx.claim": 1}


def _with_take_up_rates(params):
    return {
        **params,
        "take_up_rates": canonical_text(TAKE_UP_RATES),
        "take_up_rates_sha256": digest(TAKE_UP_RATES),
    }


@pytest.mark.parametrize(
    "kernel", [CONCEPTS_ENCODE, CONCEPTS_ENCODE_GROUPS, TRANSPORT_SCENARIO_OVERRIDE]
)
def test_encode_kernels_refuse_take_up_rates_so_they_derive_no_draws(tmp_path, kernel):
    """SeedSource.NONE holds: takeup.assign@1 owns the keyed take-up draws."""
    sources = write_population_sources(tmp_path / "sources")
    frame = _donor_frame(sources)
    if kernel is CONCEPTS_ENCODE:
        params = _encode_params()
        outputs = (Owned("person", "input_age", "int64"),)
    else:
        params = _encode_params(groups=True, knobs={"asset_test": False})
        outputs = (Owned("family", "input_assets", "float64", rewrite=True),)
    assert kernel.capabilities.seed_source is SeedSource.NONE
    with pytest.raises(ValueError, match="derives no take-up draws"):
        kernel.run(_context(kernel, frame, _with_take_up_rates(params), outputs))


def test_selected_take_up_threshold_binding_is_refused_without_a_draw(tmp_path):
    mapping = _mapping_with(
        (
            *BINDINGS,
            _binding(
                "input_claims",
                "Person",
                "fact:person.take_up_seed",
                transform=TakeUpThreshold(program="xx.claim"),
            ),
        )
    )
    sources = write_population_sources(tmp_path / "sources")
    frame = _donor_frame(sources)
    params = _encode_params(mapping=mapping)
    outputs = (Owned("person", "input_claims", "bool"),)
    with mock.patch.object(
        mapping_module,
        "derive_take_up_draws",
        side_effect=AssertionError("An encode kernel derived a take-up draw."),
    ):
        with pytest.raises(ValueError, match="derives no take-up draws"):
            CONCEPTS_ENCODE.run(
                _context(CONCEPTS_ENCODE, frame, _with_take_up_rates(params), outputs)
            )
        with pytest.raises(ValueError, match="take-up rate 'xx.claim'"):
            CONCEPTS_ENCODE.run(_context(CONCEPTS_ENCODE, frame, params, outputs))


def test_person_encoding_encodes_only_the_selected_paths(tmp_path):
    mapping = _mapping_with(
        (
            *BINDINGS,
            _binding("input_other", "Person", "fact:person.age", module=OTHER_PATH),
        )
    )
    sources = write_population_sources(tmp_path / "sources")
    frame = _donor_frame(sources)
    params = _encode_params(mapping=mapping)
    result = CONCEPTS_ENCODE.run(
        _context(
            CONCEPTS_ENCODE, frame, params, (Owned("person", "input_age", "int64"),)
        )
    )
    assert result.columns.keys() == {("person", "input_age")}
    _assert_column(result, frame, "person", "input_age", frame.person["age"])
    # The group path's two bindings are outside the selection, so none defer.
    assert result.receipt["n_deferred"] == 0
    with pytest.raises(ValueError, match="did not encode declared column"):
        CONCEPTS_ENCODE.run(
            _context(
                CONCEPTS_ENCODE,
                frame,
                params,
                (Owned("person", "input_other", "int64"),),
            )
        )
    selected = {
        key: value
        for key, value in params.items()
        if key not in {"closure", "closure_sha256"}
    }
    selected["rulespec_paths"] = (OTHER_PATH,)
    other = CONCEPTS_ENCODE.run(
        _context(
            CONCEPTS_ENCODE, frame, selected, (Owned("person", "input_other", "int64"),)
        )
    )
    _assert_column(other, frame, "person", "input_other", frame.person["age"])


def test_group_encoding_keeps_the_state_collision_guard_outside_selected_paths(
    tmp_path,
):
    """encode_groups checks state bindings against every concept binding."""
    mapping = _mapping_with(
        (
            *BINDINGS,
            _binding(
                "input_non_beneficiary",
                "Family",
                "fact:person.age",
                group_rule="sum_over_members",
                module=OTHER_PATH,
            ),
        )
    )
    sources = write_population_sources(tmp_path / "sources")
    frame = _donor_frame(
        sources, receives_alpha=False, receives_beta=False, receives_super=False
    )
    membership = benefit_unit_membership(
        frame.person,
        frame.table("family"),
        frame.person[UNIT_RULE.membership_column],
        UNIT_RULE,
    )
    with pytest.raises(ValueError, match="bound by a concept and by state"):
        mapping.encode_groups(
            {entity: frame.table(entity) for entity in ("person", "household")},
            {"Family": membership},
            modules=(GROUP_PATH,),
            state_bindings=CLOSURE.state_bindings(),
        )
    outputs = (Owned("family", "input_non_beneficiary", "bool"),)
    with pytest.raises(ValueError, match="bound by a concept and by state"):
        CONCEPTS_ENCODE_GROUPS.run(
            _context(
                CONCEPTS_ENCODE_GROUPS,
                frame,
                _encode_params(groups=True, mapping=mapping),
                outputs,
            )
        )


@pytest.mark.parametrize("defect", ["filter", "entity"])
def test_target_receipts_refuse_a_filtered_or_non_person_count_target(tmp_path, defect):
    sources = write_population_sources(tmp_path / "sources")
    frame = _donor_frame(sources, eligibility_code=1)
    entity = "household" if defect == "entity" else "person"
    document = reference_document(
        [
            reference_row(
                "toy_receipts",
                entity=entity,
                measure="receives_alpha",
                filter_="is_female" if defect == "filter" else None,
            )
        ]
    )
    facts = write_facts(
        tmp_path / "receipt-facts.jsonl",
        [toy_fact("toy_receipts", 60, entity=entity)],
    )
    surface, _ = compile_target_surface(
        facts, document, country="xx", references_sha256=digest(document)
    )
    contract = {
        "seed_column": "take_up_seed",
        "programs": [
            {
                "program": "xx.alpha",
                "output": "receives_alpha",
                "judgment_column": "eligibility_code",
                "target": "toy_receipts",
            }
        ],
        "exclusion_groups": [],
    }
    params = {
        "receipt_contract": canonical_text(contract),
        "receipt_contract_sha256": digest(contract),
    }
    artifact = ArtifactValue(
        payload=surface,
        type=TARGET_SURFACE_TYPE,
        key=RESOURCE_SHA,
        producer_key=RESOURCE_SHA,
        numerics=NumericScope(),
    )
    with pytest.raises(ValueError, match="unfiltered person count"):
        TAKEUP_ASSIGN.run(
            _context(
                TAKEUP_ASSIGN,
                frame,
                params,
                (Owned("person", "receives_alpha", "bool"),),
                artifacts={"surface": artifact},
            )
        )
