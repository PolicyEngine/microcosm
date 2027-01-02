"""A rank-only concept orders people, and no rules input may read it.

The frame package itself refuses three ways from a column to a rules input: a
concept binding, a state binding, and a knob that puts one state column in
another's place. Each test here takes one way to one of the two rank-only
concepts, and checks that the same way to an ordinary column is still open. Only
composition sees the others, such as an override or a relation:
``test_transport_rank_only_compose`` in the build package tests those.
"""

import re

import pytest

from microcosm.frame.concept_mapping import (
    ConceptMapping,
    GroupKnobs,
    GroupRule,
    Identity,
    InputBinding,
    InputDeclaration,
    Predicate,
    StateBinding,
    StateTest,
)
from microcosm.frame.concepts import CONCEPTS, AlignmentRelation, TransportRule
from microcosm.frame.input_closure import (
    ClosureClass,
    ClosureEntry,
    EncodedBy,
    InputClosure,
    Knob,
    KnobKind,
    UndeterminedAction,
    UndeterminedPolicy,
)

MODULE = "zz/m.yaml"
RANK_ONLY = [item for item in CONCEPTS if item.transport is TransportRule.RANK_ONLY]
#: An ordinary concept of the same dtype as each rank-only one.
ORDINARY = {"str": "fact:person.sex", "float": "fact:person.take_up_seed"}


def _binding(concept_id: str, **change) -> InputBinding:
    return InputBinding(
        **{
            "engine_input": "x",
            "engine_entity": "person",
            "concepts": (concept_id,),
            "transform": Identity(),
            "relation": AlignmentRelation.APPROXIMATE,
            "note": "evidence",
            **change,
        }
    )


def _mapping(binding: InputBinding) -> ConceptMapping:
    return ConceptMapping(
        engine="test",
        engine_version="0",
        entity_correspondence={"person": "person", "household": "household"},
        input_declaration=InputDeclaration.ENGINE_TYPED,
        bindings=(binding,),
        unmapped={
            item.id: "not in this test"
            for item in CONCEPTS
            if item.id not in binding.reads
        },
    )


def _state(column: str) -> StateBinding:
    on_household = column.startswith("household.")
    return StateBinding(
        engine_input="area_1",
        engine_entity="Family",
        columns=(column,),
        test=StateTest.EQUALS,
        value=1,
        group_rule=GroupRule.HOUSEHOLD_VALUE
        if on_household
        else GroupRule.REFERENCE_MEMBER,
        note="evidence",
        module=MODULE,
    )


def _closure(column: str, values: tuple[str, ...]) -> InputClosure:
    """A closure whose one state input has a knob over ``values``."""
    return InputClosure(
        country="zz",
        content_basis="transport",
        mapping_engine="axiom:zz",
        mapping_engine_version="r1",
        surface_rulespec_commit="r1",
        surface_engine_repository="TheAxiomFoundation/axiom-rules-engine",
        surface_engine_commit="e1",
        modules={MODULE: "0" * 64},
        engine_optional_evidence="the engine has no optional inputs",
        undetermined=UndeterminedPolicy(
            action=UndeterminedAction.REFUSE,
            reason="none can arise",
            alternatives=(UndeterminedAction.NOT_ELIGIBLE,),
            new_default=True,
        ),
        knobs=(
            Knob(
                name="column",
                kind=KnobKind.STATE_COLUMN,
                targets=(column,),
                central=values[0],
                values=values,
                method_card_row="MC9",
                note="which column",
            ),
        ),
        entries=(
            ClosureEntry(
                module=MODULE,
                entity="Family",
                input="area_1",
                closure_class=ClosureClass.ENCODED,
                encoded_by=EncodedBy.STATE_BINDING,
                state_binding=_state(column),
                reason="model state",
            ),
        ),
    )


def test_the_rank_only_concepts_are_the_two_us_pension_ones():
    assert [item.id for item in RANK_ONLY] == [
        "fact:person.us_pension_record",
        "fact:person.us_pension_rank",
    ]


@pytest.mark.parametrize("item", RANK_ONLY, ids=lambda item: item.name)
def test_no_mapping_may_bind_an_input_to_a_rank_only_concept(item):
    binding = _binding(item.id)
    refusal = rf"'x' reads \['{re.escape(item.id)}'\], which is kept only to"
    with pytest.raises(ValueError, match=refusal):
        _mapping(binding)
    ordinary = _binding(ORDINARY[item.dtype])
    assert _mapping(ordinary).bindings == (ordinary,)


def test_a_test_of_the_record_is_a_binding_too():
    # Whether somebody has a record is as closed to the rules as the record.
    record = "fact:person.us_pension_record"
    binding = _binding(
        record, transform=Predicate(((record, ("retirement", "survivor")),))
    )
    with pytest.raises(ValueError, match="no rules input may be bound to it"):
        _mapping(binding)


@pytest.mark.parametrize("item", RANK_ONLY, ids=lambda item: item.name)
def test_no_state_binding_may_read_a_rank_only_concept(item):
    with pytest.raises(ValueError, match=f"'person.{item.name}' is kept only to"):
        _state(f"person.{item.name}")
    assert _state("person.receives_a").columns == ("person.receives_a",)


@pytest.mark.parametrize("item", RANK_ONLY, ids=lambda item: item.name)
def test_no_knob_may_put_a_rank_only_concept_in_a_state_columns_place(item):
    replacement = {"person.receives_a": f"person.{item.name}"}
    with pytest.raises(ValueError, match=f"'person.{item.name}' is kept only to"):
        GroupKnobs(state_columns=replacement)
    GroupKnobs(state_columns={"person.receives_a": "person.receives_b"})


@pytest.mark.parametrize("item", RANK_ONLY, ids=lambda item: item.name)
def test_a_closure_refuses_a_knob_value_before_a_scenario_turns_it(item):
    with pytest.raises(ValueError, match=f"'person.{item.name}' is kept only to"):
        _closure("person.receives_a", ("receives_a", item.name))
    closure = _closure("person.receives_a", ("receives_a", "receives_b"))
    knobs = closure.group_knobs({"column": "receives_b"})
    assert dict(knobs.state_columns) == {"person.receives_a": "person.receives_b"}


def test_a_household_column_of_the_same_name_is_not_the_concept():
    assert _closure("household.area", ("area", "us_pension_rank")).knobs
