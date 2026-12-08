"""Shared declared partitions: compatibility, identity, lineage and refusals."""

from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN
from microcosm.frame.unit_construction import (
    MULTI_UNIT_RULE_FORMAT,
    BenefitUnitRule,
    DependentChildRule,
    MultiUnitRule,
    TaxUnitRule,
    UnitDeclaration,
    _build_partition,
    _Pointers,
    benefit_unit_membership,
    build_benefit_units,
    build_declared_units,
    declared_unit_attributes,
    prepare_census_family_counts,
    prepare_roster_counts,
    reciprocal_partner_rows,
    units_per_household,
)
from test_support.microcosm_frame.concept_frames import concept_frames
from test_support.microcosm_frame.unit_rules import unit_rules

PROPERTY = settings(max_examples=70, deadline=None)
FRAMES = concept_frames(max_households=4, max_members=5, min_id=-(10**8))
TAX = TaxUnitRule(
    entity="tax_unit",
    pairing_eligibility_column="joint_assessment_eligible",
    provenance={
        "eligibility": "Explicit upstream eligibility result, no implicit legal test."
    },
)
BENEFIT = BenefitUnitRule(
    entity="family",
    dependent_child=DependentChildRule(max_age=17, financial_independence=None),
    unparented_child="own_unit",
    split_parents="first_parent_unit",
    provenance={"test": "fixture"},
)
DECLARATION = MultiUnitRule(
    units=(
        UnitDeclaration(kind="benefit_unit", rule=BENEFIT),
        UnitDeclaration(kind="tax_unit", rule=TAX),
    )
)


def _tables():
    person = pd.DataFrame(
        {
            "person_id": [10, 20, 30],
            "person_household_id": [1, 1, 1],
            "age": [45, 40, 10],
            "partner_person_id": pd.array([20, 10, None], dtype="Int64"),
            "parent_1_person_id": pd.array([None, None, 10], dtype="Int64"),
            "parent_2_person_id": pd.array([None, None, 20], dtype="Int64"),
            "joint_assessment_eligible": [True, True, False],
        }
    )
    household = pd.DataFrame(
        {
            "household_id": [1],
            "reference_person_id": pd.array([20], dtype="Int64"),
            SOURCE_HOUSEHOLD_ID_COLUMN: [901],
        }
    )
    return person, household


@PROPERTY
@given(tables=FRAMES, rule=unit_rules())
def test_benefit_kind_is_byte_identical_to_legacy(tables, rule):
    person, household = tables["person"], tables["household"]
    legacy_units, legacy_membership = build_benefit_units(person, household, rule)
    legacy = benefit_unit_membership(person, legacy_units, legacy_membership, rule)
    built = build_declared_units(
        person, household, MultiUnitRule.from_benefit_unit(rule)
    )[rule.entity]
    for left, right in (
        (legacy.units, built.units),
        (legacy.person_unit, built.person_unit),
        (legacy.person_role, built.person_role),
    ):
        assert left.to_json() == right.to_json()
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right)
        else:
            pd.testing.assert_series_equal(left, right)


@PROPERTY
@given(tables=FRAMES, data=st.data())
def test_every_declared_partition_nests_and_preserves_identity(tables, data):
    person, household = tables["person"].copy(), tables["household"].copy()
    person[TAX.pairing_eligibility_column] = data.draw(
        st.lists(st.booleans(), min_size=len(person), max_size=len(person))
    )
    household[SOURCE_HOUSEHOLD_ID_COLUMN] = household["household_id"] + 10**9
    built = build_declared_units(person, household, DECLARATION)
    shuffled = person.iloc[list(data.draw(st.permutations(range(len(person)))))].copy()
    shuffled["employment_income"] = data.draw(st.integers(0, 10**8))
    again = build_declared_units(shuffled, household, DECLARATION)
    for item in DECLARATION.units:
        group, other = built[item.entity], again[item.entity]
        rule = item.rule
        ids = group.units[rule.id_column]
        assert group.person_unit.index.equals(person.index)
        assert group.person_unit.notna().all()
        assert ids.is_unique
        assert set(group.person_unit) == set(ids)
        nested = group.units.set_index(rule.id_column)[rule.household_column]
        assert (
            nested.loc[group.person_unit.to_numpy()].tolist()
            == person["person_household_id"].tolist()
        )
        assert rule.source_household_column in group.units
        assert all("weight" not in column for column in group.units)
        pd.testing.assert_frame_equal(group.units, other.units)
        pd.testing.assert_series_equal(
            group.person_unit.sort_index(), other.person_unit.sort_index()
        )
        pd.testing.assert_series_equal(
            group.person_role.sort_index(), other.person_role.sort_index()
        )
    tax = built[TAX.entity]
    assert tax.person_role.isin(["head", "partner"]).all()
    assert tax.person_unit.value_counts().max() <= 2


@PROPERTY
@given(tables=FRAMES, data=st.data())
def test_unit_weights_inherit_household_once(tables, data):
    person, household = tables["person"].copy(), tables["household"].copy()
    person[TAX.pairing_eligibility_column] = True
    weights = np.asarray(
        data.draw(
            st.lists(
                st.integers(1, 10000), min_size=len(household), max_size=len(household)
            )
        ),
        dtype=float,
    )
    groups = build_declared_units(person, household, DECLARATION)
    tables = {"person": person, "household": household}
    for entity, group in groups.items():
        person[group.person_unit.name] = group.person_unit
        tables[entity] = group.units
    schema, _ = DECLARATION.entity_schema()
    order = np.argsort(household["household_id"].to_numpy())
    tables["household"] = household.iloc[order].reset_index(drop=True)
    frame = Frame(
        tables=tables,
        schema=schema,
        weights={"household": Weights(values=weights[order], kind=WeightKind.DESIGN)},
    )
    for item in DECLARATION.units:
        resolved = frame.resolve_weights(item.entity).values
        counts = units_per_household(household, groups[item.entity].units, item.rule)
        assert float(resolved.sum()) == float(np.dot(weights, counts))
        hh_weight = dict(zip(household["household_id"], weights, strict=True))
        assert resolved.tolist() == [
            hh_weight[value]
            for value in groups[item.entity].units[item.rule.household_column]
        ]


@PROPERTY
@given(eligible=st.tuples(st.booleans(), st.booleans()))
def test_pairing_requires_explicit_eligibility_on_both_members(eligible):
    person, household = _tables()
    person[TAX.pairing_eligibility_column] = [*eligible, False]
    group = build_declared_units(person, household, DECLARATION)[TAX.entity]
    paired = all(eligible)
    assert group.person_unit.tolist() == [10, 10 if paired else 20, 30]
    assert group.person_role.tolist() == [
        "head",
        "partner" if paired else "head",
        "head",
    ]


@PROPERTY
@given(pointer=st.sampled_from([None, 10, 30]))
def test_a_nonreciprocal_or_self_pointer_never_forms_a_pair(pointer):
    person, household = _tables()
    person.loc[1, "partner_person_id"] = pointer
    if pointer == 10:
        # Make the first pointer self-referential instead.
        person.loc[0, "partner_person_id"] = 10
    with pytest.raises(ValueError, match="asymmetric|self"):
        reciprocal_partner_rows(person, household)
    with pytest.raises(ValueError, match="asymmetric|self"):
        build_declared_units(person, household, DECLARATION)


def test_serialized_declaration_is_strict_and_roundtrips():
    encoded = DECLARATION.to_dict()
    assert encoded["format"] == MULTI_UNIT_RULE_FORMAT
    assert MultiUnitRule.from_dict(encoded).to_dict() == encoded
    assert MultiUnitRule.from_spec(encoded).to_dict() == encoded
    schema, nesting = DECLARATION.entity_schema()
    assert schema.group_entities == ("household", "family", "tax_unit")
    assert nesting == {"family": "household", "tax_unit": "household"}
    assert isinstance(nesting, MappingProxyType)
    assert MultiUnitRule.from_benefit_unit(BENEFIT).units[0].rule is BENEFIT


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda row: row.update(extra=True), "unexpected"),
        (lambda row: row["units"][0].update(extra=True), "unexpected"),
        (lambda row: row.update(format="unknown"), "format"),
        (lambda row: row.update(units=[]), "non-empty"),
        (lambda row: row.update(units={}), "Declared units must be a list\\."),
        (lambda row: row["units"].append(row["units"][0]), "repeat"),
        (lambda row: row["units"][0].update(kind="unknown"), "Unknown unit kind"),
        (lambda row: row["units"][1]["rule"].update(extra=True), "unexpected"),
        (lambda row: row["units"][1]["rule"].update(format="unknown"), "format"),
        (
            lambda row: row["units"][1]["rule"].update(entity="person"),
            "cannot be named",
        ),
        (lambda row: row["units"][1]["rule"].update(entity="TaxUnit"), "snake_case"),
        (
            lambda row: row["units"][1]["rule"].update(
                pairing_eligibility_column="bad column"
            ),
            "snake_case",
        ),
        (
            lambda row: row["units"][1]["rule"].update(provenance={"missing": ""}),
            "provenance",
        ),
    ],
)
def test_bad_serialized_declarations_refuse(mutate, message):
    encoded = DECLARATION.to_dict()
    mutate(encoded)
    with pytest.raises(ValueError, match=message):
        MultiUnitRule.from_dict(encoded)


@pytest.mark.parametrize("units", [None, "tax_unit", [], [TAX]])
def test_bad_declaration_lists_refuse(units):
    with pytest.raises(ValueError, match="non-empty"):
        MultiUnitRule(units=units)


def test_kind_and_rule_must_agree():
    with pytest.raises(ValueError, match="requires BenefitUnitRule"):
        UnitDeclaration(kind="benefit_unit", rule=TAX)
    with pytest.raises(ValueError, match="Unknown unit kind"):
        UnitDeclaration(kind="unknown", rule=TAX)
    with pytest.raises(TypeError, match="MultiUnitRule"):
        person, household = _tables()
        build_declared_units(person, household, BENEFIT)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [True, None, False],
        pd.array([True, None, False], dtype="boolean"),
        [1, 1, 0],
        ["true"] * 3,
    ],
)
def test_missing_or_malformed_eligibility_refuses(bad):
    person, household = _tables()
    if bad is None:
        person = person.drop(columns=TAX.pairing_eligibility_column)
    else:
        person[TAX.pairing_eligibility_column] = bad
    with pytest.raises(ValueError, match="eligibility"):
        build_declared_units(person, household, DECLARATION)


@pytest.mark.parametrize(
    "heads, message",
    [
        (np.array([0, 0]), "exactly one"),
        (np.array([-1, 0, 0]), "exactly one"),
        (np.array([0, 0, 3]), "exactly one"),
        (np.array([0.0, 0.0, 0.0]), "exactly one"),
        (np.array([1, 0, 2]), "own unit"),
    ],
)
def test_registered_constructor_must_return_a_valid_partition(heads, message):
    person, household = _tables()
    rows = _Pointers.read(person, household, TAX)
    with pytest.raises(ValueError, match=message):
        _build_partition(person, household, TAX, rows, heads)


def test_registered_constructor_cannot_cross_households():
    person, household = _tables()
    person.loc[2, "person_household_id"] = 2
    person.loc[2, ["parent_1_person_id", "parent_2_person_id"]] = None
    household.loc[1] = [2, 30, 902]
    rows = _Pointers.read(person, household, TAX)
    with pytest.raises(ValueError, match="one household"):
        _build_partition(person, household, TAX, rows, np.array([0, 0, 0]))


def test_changed_eligibility_changes_partition_identity():
    person, household = _tables()
    before = build_declared_units(person, household, DECLARATION)[TAX.entity]
    person[TAX.pairing_eligibility_column] = False
    after = build_declared_units(person, household, DECLARATION)[TAX.entity]
    # Structural membership is part of population identity: no legal proxy is
    # hidden in prepared state, even when the head id remains the same.
    assert before.person_unit.to_json() != after.person_unit.to_json()


def test_support_clones_keep_physical_ids_and_share_original_lineage():
    person, household = _tables()
    clone = person.copy()
    clone["person_id"] += 100
    clone["person_household_id"] += 1
    for column in ("partner_person_id", "parent_1_person_id", "parent_2_person_id"):
        clone[column] += 100
    cloned_household = household.copy()
    cloned_household["household_id"] += 1
    cloned_household["reference_person_id"] += 100
    both = build_declared_units(
        pd.concat([person, clone], ignore_index=True),
        pd.concat([household, cloned_household], ignore_index=True),
        DECLARATION,
    )
    for item in DECLARATION.units:
        group, rule = both[item.entity], item.rule
        assert group.units[rule.id_column].is_unique
        assert set(group.units[rule.household_column]) == {1, 2}
        assert set(group.units[rule.source_household_column]) == {901}
        assert set(group.person_unit[:3]).isdisjoint(set(group.person_unit[3:]))


def test_partner_pointer_input_surface_is_required():
    person, household = _tables()
    with pytest.raises(ValueError, match="need columns"):
        reciprocal_partner_rows(person.drop(columns="partner_person_id"), household)


def test_tax_membership_does_not_need_dependency_facts():
    person, household = _tables()
    person = person.drop(columns=["age", "parent_1_person_id", "parent_2_person_id"])
    declaration = UnitDeclaration(kind="tax_unit", rule=TAX)
    group = build_declared_units(
        person, household, MultiUnitRule(units=(declaration,))
    )[TAX.entity]
    attributes = declared_unit_attributes(
        person, group.units, group.person_unit, declaration
    )
    assert attributes["n_members"].tolist() == [2, 1]
    assert attributes["n_dependent_children"].tolist() == [0, 0]
    assert attributes["youngest_dependent_child_age"].isna().all()


@pytest.mark.parametrize(
    "defect,message",
    [
        ("entries", "must be a list"),
        ("entry", "must be an object"),
        ("declaration", "declared identities"),
        ("identity", "strings or integers"),
        ("duplicate", "duplicate membership identities"),
        ("orphan", "orphan membership"),
        ("empty", "empty households"),
    ],
)
def test_roster_preparation_is_validated_by_the_unit_framework(defect, message):
    tables = {
        "household": pd.DataFrame({"household_id": [10, 20]}),
        "person": pd.DataFrame({"person_id": [1, 2], "person_household_id": [10, 20]}),
    }
    required = {entity: list(table.columns) for entity, table in tables.items()}
    entries = [
        {
            "entity": "household",
            "member_entity": "person",
            "name": "size",
            "entity_id": "household_id",
            "member_id": "person_id",
            "membership": "person_household_id",
            "representation": "one row per physical person",
        }
    ]
    if defect == "entries":
        entries = {}
    elif defect == "entry":
        entries = [None]
    elif defect == "declaration":
        entries[0]["representation"] = ""
    elif defect == "identity":
        tables["person"]["person_id"] = [True, False]
    elif defect == "duplicate":
        tables["person"]["person_id"] = [1, 1]
    elif defect == "orphan":
        tables["person"]["person_household_id"] = [10, 30]
    else:
        tables["person"]["person_household_id"] = [10, 10]
    with pytest.raises(ValueError, match=message):
        prepare_roster_counts(tables, entries, required)


def _census_family_entry(split_parents: str = "parent_1") -> dict:
    return {
        "entity": "household",
        "member_entity": "person",
        "entity_id": "household_id",
        "member_id": "person_id",
        "membership": "person_household_id",
        "partner_id": "partner_person_id",
        "parent_1_id": "parent_1_person_id",
        "parent_2_id": "parent_2_person_id",
        "split_parents": split_parents,
        "outputs": {
            "1": "census_families_type_1",
            "2": "census_families_type_2",
            "3": "census_families_type_3",
        },
        "representation": "Stats NZ Census 2023 family nucleus multiplicity standard.",
    }


def _census_family_required() -> dict[str, set[str]]:
    return {
        "household": {"household_id"},
        "person": {
            "person_id",
            "person_household_id",
            "partner_person_id",
            "parent_1_person_id",
            "parent_2_person_id",
        },
    }


def test_prepare_census_family_counts_covers_all_stats_nz_nucleus_topologies():
    # hh 10: couple without children -> (1, 0, 0)
    # hh 20: couple + adult child with no partner/children -> (0, 1, 0)
    # hh 30: couple + child pointing only to one partner (step-parent case) -> (0, 1, 0)
    # hh 40: one parent + 2 children -> (0, 0, 1)
    # hh 50: 3-gen grandparents + partnered middle child + grandchild -> (1, 1, 0)
    # hh 60: 3-gen lone grandparent + lone parent + grandchild -> (0, 0, 1)
    # hh 70: 2 unrelated couples + 1 sole parent with child -> (2, 0, 1)
    # hh 80: non-family flatmates -> (0, 0, 0)
    # hh 90: split unpartnered parents in same household -> parent_1 gets child (0, 0, 1)
    person = pd.DataFrame(
        {
            "person_id": [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
            ],
            "person_household_id": [
                10,
                10,
                20,
                20,
                20,
                30,
                30,
                30,
                40,
                40,
                40,
                50,
                50,
                50,
                50,
                50,
                60,
                60,
                60,
                70,
                70,
                70,
                70,
                70,
                70,
                80,
                80,
                90,
                90,
                90,
            ],
            "partner_person_id": [
                2,
                1,
                4,
                3,
                pd.NA,
                7,
                6,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                13,
                12,
                15,
                14,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                21,
                20,
                23,
                22,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
            ],
            "parent_1_person_id": [
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                3,
                pd.NA,
                pd.NA,
                6,
                pd.NA,
                9,
                9,
                pd.NA,
                pd.NA,
                12,
                pd.NA,
                14,
                pd.NA,
                17,
                18,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                24,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                28,
            ],
            "parent_2_person_id": [
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                4,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                13,
                pd.NA,
                15,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                29,
            ],
        }
    )
    household = pd.DataFrame({"household_id": [10, 20, 30, 40, 50, 60, 70, 80, 90]})
    tables = {"household": household, "person": person}
    derived = prepare_census_family_counts(
        tables, [_census_family_entry("parent_1")], _census_family_required()
    )
    assert derived == {
        "household": {
            "census_families_type_1",
            "census_families_type_2",
            "census_families_type_3",
        }
    }
    t1 = tables["household"]["census_families_type_1"].tolist()
    t2 = tables["household"]["census_families_type_2"].tolist()
    t3 = tables["household"]["census_families_type_3"].tolist()
    assert t1 == [1, 0, 0, 0, 1, 0, 2, 0, 0]
    assert t2 == [0, 1, 1, 0, 1, 0, 0, 0, 0]
    assert t3 == [0, 0, 0, 1, 0, 1, 1, 0, 1]

    # Split parents under "refuse" policy must raise ValueError.
    with pytest.raises(ValueError, match="different family nuclei"):
        prepare_census_family_counts(
            {"household": household.copy(), "person": person.copy()},
            [_census_family_entry("refuse")],
            _census_family_required(),
        )


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("asymmetric_partner", "reciproc"),
        ("self_partner", "self"),
        ("cross_household_partner", "crosses households"),
        ("dangling_parent", "dangles"),
        ("duplicate_parents", "same person"),
        ("parent_cycle", "cycle"),
        ("empty_household", "empty"),
        ("orphan_member", "orphan"),
        ("duplicate_person", "duplicate"),
        ("bad_split_policy", "split_parents"),
        ("partner_is_parent", "partner cannot also be"),
        ("parent_2_without_parent_1", "parent_2 is set while parent_1 is null"),
    ],
)
def test_prepare_census_family_counts_refuses_invalid_rosters_and_declarations(
    defect: str, message: str
):
    household = pd.DataFrame({"household_id": [10, 20]})
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "person_household_id": [10, 10, 20],
            "partner_person_id": [pd.NA, pd.NA, pd.NA],
            "parent_1_person_id": [pd.NA, pd.NA, pd.NA],
            "parent_2_person_id": [pd.NA, pd.NA, pd.NA],
        }
    )
    entry = _census_family_entry("parent_1")
    if defect == "asymmetric_partner":
        person.loc[0, "partner_person_id"] = 2
    elif defect == "self_partner":
        person.loc[0, "partner_person_id"] = 1
    elif defect == "cross_household_partner":
        person.loc[0, "partner_person_id"] = 3
        person.loc[2, "partner_person_id"] = 1
    elif defect == "dangling_parent":
        person.loc[1, "parent_1_person_id"] = 999
    elif defect == "duplicate_parents":
        person.loc[1, "parent_1_person_id"] = 1
        person.loc[1, "parent_2_person_id"] = 1
    elif defect == "parent_cycle":
        person.loc[0, "parent_1_person_id"] = 2
        person.loc[1, "parent_1_person_id"] = 1
    elif defect == "empty_household":
        person["person_household_id"] = [10, 10, 10]
    elif defect == "orphan_member":
        person.loc[2, "person_household_id"] = 99
    elif defect == "duplicate_person":
        person.loc[1, "person_id"] = 1
    elif defect == "bad_split_policy":
        entry["split_parents"] = "guess"
    elif defect == "partner_is_parent":
        person.loc[0, "partner_person_id"] = 2
        person.loc[1, "partner_person_id"] = 1
        person.loc[1, "parent_1_person_id"] = 1
    elif defect == "parent_2_without_parent_1":
        person.loc[1, "parent_2_person_id"] = 1
    with pytest.raises(ValueError, match=message):
        prepare_census_family_counts(
            {"household": household, "person": person},
            [entry],
            _census_family_required(),
        )


def test_prepare_census_family_counts_step_2e_assigned_parent_role():
    # hh 1: 60yo lone grandparent (ref) + 10yo parentless grandchild -> (0, 0, 1)
    # hh 2: partnered grandparents (60, 58, ref=3) + 10yo parentless grandchild -> (0, 1, 0)
    # hh 3: 40yo parent + 16yo child (ref=7) + 10yo parentless child -> joins 40yo's nucleus -> (0, 0, 1)
    # hh 4: two 10yo children with no person >= 15 -> (0, 0, 0)
    # hh 5: 30yo adult (ref) + 15yo unrelated teen (at threshold, not < 15) -> (0, 0, 0)
    household = pd.DataFrame(
        {
            "household_id": [1, 2, 3, 4, 5],
            "reference_person_id": [1, 3, 7, 9, 11],
        }
    )
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "person_household_id": [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5],
            "age": [60, 10, 60, 58, 10, 40, 16, 10, 10, 8, 30, 15],
            "partner_person_id": pd.array(
                [
                    pd.NA,
                    pd.NA,
                    4,
                    3,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                ],
                dtype="Int64",
            ),
            "parent_1_person_id": pd.array(
                [
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    6,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                    pd.NA,
                ],
                dtype="Int64",
            ),
            "parent_2_person_id": pd.array([pd.NA] * 12, dtype="Int64"),
        }
    )
    entry = _census_family_entry("parent_1")
    entry["age"] = "age"
    entry["reference_person_id"] = "reference_person_id"
    entry["assigned_parent_max_age"] = 15
    req = _census_family_required()
    req["person"] = {*req["person"], "age"}
    req["household"] = {*req["household"], "reference_person_id"}
    tables = {"household": household, "person": person}
    prepare_census_family_counts(tables, [entry], req)
    assert tables["household"]["census_families_type_1"].tolist() == [0, 0, 0, 0, 0]
    assert tables["household"]["census_families_type_2"].tolist() == [0, 1, 0, 0, 0]
    assert tables["household"]["census_families_type_3"].tolist() == [1, 0, 1, 0, 0]


def test_prepare_census_family_counts_rejects_imprecise_float_pointers_above_2_53():
    m = 1 << 53
    household = pd.DataFrame({"household_id": [1]})
    # Exact Int64 storage preserves m vs m+1 -> couple (m, 3) + one-parent (m+1, 4) = (1, 0, 1).
    person_exact = pd.DataFrame(
        {
            "person_id": pd.array([m, m + 1, 3, 4], dtype="int64"),
            "person_household_id": [1, 1, 1, 1],
            "partner_person_id": pd.array([3, pd.NA, m, pd.NA], dtype="Int64"),
            "parent_1_person_id": pd.array([pd.NA, pd.NA, pd.NA, m + 1], dtype="Int64"),
            "parent_2_person_id": pd.array([pd.NA, pd.NA, pd.NA, pd.NA], dtype="Int64"),
        }
    )
    tables_exact = {"household": household.copy(), "person": person_exact}
    prepare_census_family_counts(
        tables_exact, [_census_family_entry("parent_1")], _census_family_required()
    )
    assert (
        tables_exact["household"]["census_families_type_1"].iloc[0],
        tables_exact["household"]["census_families_type_2"].iloc[0],
        tables_exact["household"]["census_families_type_3"].iloc[0],
    ) == (1, 0, 1)

    # Float64 pointer storage rounds m+1 to m and must be refused rather than misattaching.
    person_float = person_exact.copy()
    person_float["parent_1_person_id"] = [np.nan, np.nan, np.nan, float(m + 1)]
    with pytest.raises(ValueError, match="precision"):
        prepare_census_family_counts(
            {"household": household.copy(), "person": person_float},
            [_census_family_entry("parent_1")],
            _census_family_required(),
        )

    # Object Series holding np.float32 / np.float16 scalars above their own precision limits
    # must also be refused (not checked against float64's 2**53 limit).
    for scalar in (np.float32((1 << 24) + 1), np.float16((1 << 11) + 1)):
        m_low = int(scalar)
        p_obj = pd.DataFrame(
            {
                "person_id": pd.array([m_low, m_low + 1, 3, 4], dtype="int64"),
                "person_household_id": [1, 1, 1, 1],
                "partner_person_id": pd.array([3, pd.NA, m_low, pd.NA], dtype="Int64"),
                "parent_1_person_id": pd.Series(
                    [None, None, None, scalar], dtype=object
                ),
                "parent_2_person_id": pd.array([pd.NA] * 4, dtype="Int64"),
            }
        )
        with pytest.raises(ValueError, match="precision"):
            prepare_census_family_counts(
                {"household": household.copy(), "person": p_obj},
                [_census_family_entry("parent_1")],
                _census_family_required(),
            )


def test_prepare_census_family_counts_step_2e_min_age_18_role_order_and_tiebreak():
    entry = _census_family_entry("parent_1")
    entry["age"] = "age"
    entry["reference_person_id"] = "reference_person_id"
    entry["assigned_parent_max_age"] = 15
    entry["assigned_parent_min_age"] = 18
    req = _census_family_required()
    req["person"] = {*req["person"], "age"}
    req["household"] = {*req["household"], "reference_person_id"}

    # 1. 17-year-old + parentless 10-year-old: nobody is >= 18 -> (0, 0, 0).
    t_minor = {
        "household": pd.DataFrame({"household_id": [1], "reference_person_id": [1]}),
        "person": pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_household_id": [1, 1],
                "age": [17, 10],
                "partner_person_id": pd.array([pd.NA, pd.NA], dtype="Int64"),
                "parent_1_person_id": pd.array([pd.NA, pd.NA], dtype="Int64"),
                "parent_2_person_id": pd.array([pd.NA, pd.NA], dtype="Int64"),
            }
        ),
    }
    prepare_census_family_counts(t_minor, [entry], req)
    assert (
        t_minor["household"]["census_families_type_1"].iloc[0],
        t_minor["household"]["census_families_type_2"].iloc[0],
        t_minor["household"]["census_families_type_3"].iloc[0],
    ) == (0, 0, 0)

    # 2. 25yo reference person who is adult child of co-resident couple + parentless 10yo:
    # Step 2e link runs BEFORE role derivation -> 25yo forms a one-parent family (1, 0, 1),
    # matching explicit parent_1_person_id = 3.
    t_multigen = {
        "household": pd.DataFrame({"household_id": [1], "reference_person_id": [3]}),
        "person": pd.DataFrame(
            {
                "person_id": [1, 2, 3, 4],
                "person_household_id": [1, 1, 1, 1],
                "age": [55, 54, 25, 10],
                "partner_person_id": pd.array([2, 1, pd.NA, pd.NA], dtype="Int64"),
                "parent_1_person_id": pd.array([pd.NA, pd.NA, 1, pd.NA], dtype="Int64"),
                "parent_2_person_id": pd.array([pd.NA, pd.NA, 2, pd.NA], dtype="Int64"),
            }
        ),
    }
    prepare_census_family_counts(t_multigen, [entry], req)
    assert (
        t_multigen["household"]["census_families_type_1"].iloc[0],
        t_multigen["household"]["census_families_type_2"].iloc[0],
        t_multigen["household"]["census_families_type_3"].iloc[0],
    ) == (1, 0, 1)

    # 3. Oldest-caregiver fallback tie-break is invariant to row order.
    base_rows = [
        (1, 1, 40, 2, pd.NA, pd.NA),
        (2, 1, 38, 1, pd.NA, pd.NA),
        (3, 1, 40, pd.NA, pd.NA, pd.NA),
        (4, 1, 10, pd.NA, pd.NA, pd.NA),
    ]
    results = []
    for rows in (base_rows, list(reversed(base_rows))):
        t_tie = {
            "household": pd.DataFrame(
                {"household_id": [1], "reference_person_id": [4]}
            ),
            "person": pd.DataFrame(
                {
                    "person_id": [r[0] for r in rows],
                    "person_household_id": [r[1] for r in rows],
                    "age": [r[2] for r in rows],
                    "partner_person_id": pd.array([r[3] for r in rows], dtype="Int64"),
                    "parent_1_person_id": pd.array([r[4] for r in rows], dtype="Int64"),
                    "parent_2_person_id": pd.array([r[5] for r in rows], dtype="Int64"),
                }
            ),
        }
        prepare_census_family_counts(t_tie, [entry], req)
        results.append(
            (
                int(t_tie["household"]["census_families_type_1"].iloc[0]),
                int(t_tie["household"]["census_families_type_2"].iloc[0]),
                int(t_tie["household"]["census_families_type_3"].iloc[0]),
            )
        )
    assert results[0] == results[1] == (0, 1, 0)
