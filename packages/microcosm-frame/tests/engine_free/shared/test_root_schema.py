"""A root schema: one entity, no groups (microcosm#2090, step B1).

A root frame holds a population that is not people in households, such as
firms. These tests pin what a root schema allows and what still fails.
"""

import pickle

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import EntitySchema, Frame
from microcosm.frame.weights import WeightKind, Weights


def _root_frame(ids: np.ndarray, weight: float = 1.0) -> Frame:
    return Frame(
        {
            "firm": pd.DataFrame(
                {"firm_id": ids, "turnover": np.arange(len(ids), dtype=float)}
            )
        },
        EntitySchema.root("firm"),
        {"firm": Weights(np.full(len(ids), weight), kind=WeightKind.DESIGN)},
    )


def test_root_builds_a_schema_with_one_entity_and_no_groups() -> None:
    schema = EntitySchema.root("firm")
    assert schema == EntitySchema(person_entity="firm", group_entities=())
    assert schema.is_root
    assert schema.entities == ("firm",)
    assert schema.person_id_column == "firm_id"
    assert schema.entity_id_column("firm") == "firm_id"
    assert schema.links == ()
    assert pickle.loads(pickle.dumps(schema)) == schema


def test_a_schema_with_groups_is_not_root() -> None:
    assert not EntitySchema(group_entities=("household",)).is_root
    assert not EntitySchema(
        person_entity="person", group_entities=("benunit", "household")
    ).is_root


def test_root_still_refuses_an_empty_entity_and_a_missing_groups_argument() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        EntitySchema.root("")
    with pytest.raises(TypeError):
        EntitySchema()  # type: ignore[call-arg]


def test_a_root_schema_has_no_group_columns() -> None:
    schema = EntitySchema.root("firm")
    with pytest.raises(ValueError, match="Unknown group entity"):
        schema.membership_column("household")
    with pytest.raises(ValueError, match="Unknown group entity"):
        schema.id_column("household")


def test_household_tables_under_an_empty_group_schema_are_refused() -> None:
    with pytest.raises(ValueError, match="Unknown entity table"):
        Frame(
            {
                "person": pd.DataFrame({"person_id": [1]}),
                "household": pd.DataFrame({"household_id": [1]}),
            },
            EntitySchema(group_entities=()),
            {"person": Weights(np.ones(1), kind=WeightKind.DESIGN)},
        )


def test_a_root_frame_carries_its_own_weights() -> None:
    frame = _root_frame(np.arange(1, 6), weight=2.0)
    np.testing.assert_array_equal(frame.resolve_weights("firm").values, np.full(5, 2.0))
    assert float(frame.stratum_mass().sum()) == pytest.approx(10.0)


def test_select_concat_with_columns_and_with_weights_on_a_root_frame() -> None:
    frame = _root_frame(np.arange(1, 6))

    kept = frame.select(np.array([True, False, True, False, True]))
    assert kept.schema == frame.schema
    assert kept.table("firm")["firm_id"].tolist() == [1, 3, 5]

    joined = frame.concat(_root_frame(np.arange(6, 9)))
    assert joined.schema == frame.schema
    assert joined.table("firm")["firm_id"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]

    widened = frame.with_columns("firm", employment=np.arange(5))
    assert widened.table("firm")["employment"].tolist() == [0, 1, 2, 3, 4]

    reweighted = frame.with_weights(
        "firm",
        Weights(np.full(5, 1.0), kind=WeightKind.CALIBRATED),
        mass="conserve",
    )
    assert reweighted.resolve_weights("firm").kind == WeightKind.CALIBRATED
