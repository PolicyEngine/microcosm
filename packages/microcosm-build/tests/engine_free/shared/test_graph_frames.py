"""The functions that build a graph's first frame and the columns a kernel owns.

``created_frame`` gives the frame a root kernel returns: the loaded tables with
the node's declared outputs at their declared dtypes, each column copied once.
Both countries' root kernels used to copy every table with ``copy(deep=True)``
and pass the copies to the ``Frame`` constructor, which copied them again.
``_constructed_frame`` below is that code, and the tests compare the new
function's result with it. Every table here is invented.
"""

from __future__ import annotations

import gc
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from microcosm.build.graph_frames import (
    cast_owned,
    created_frame,
    entity_id_index,
    owned_column,
)
from microcosm.frame import (
    EntitySchema,
    Frame,
    MassChangeRecord,
    WeightKind,
    Weights,
)
from microcosm.graph.decl import Owned
from microcosm.graph.population import dtype_for_token
from test_support.microcosm_build.frame_contents import frame_contents_sha256
from test_support.microcosm_frame.table_layouts import (
    block_layout,
    memory_digest,
    shares_memory,
)

_SCHEMA = EntitySchema(group_entities=("benunit", "household"))


def _frame() -> Frame:
    """Four people in two households, with a column of each dtype a node may
    declare and one added after the table was built, in a block of its own. The
    person table has an index, attributes and a name for its columns."""

    person = pd.DataFrame(
        {
            "person_id": np.array([11, 12, 13, 14], dtype=np.int64),
            "person_benunit_id": np.array([21, 21, 22, 23], dtype=np.int64),
            "person_household_id": np.array([31, 31, 31, 32], dtype=np.int64),
            "pay": np.array([100.0, 0.1, 0.0, 250.5]),
            "age": np.array([40.0, 38.0, 7.0, 70.0]),
            "is_disabled": np.array([0, 1, 0, 1], dtype=np.int64),
            "region": pd.array(["a", None, "b", "a"], dtype=dtype_for_token("string")),
            "hours": pd.array([35, None, 0, 12], dtype="Int64"),
        }
    )
    person["rent"] = np.array([10.0, 20.0, 0.0, 5.0])
    person.index = pd.Index([7, 5, 3, 1], name="row")
    person.columns.name = "person_column"
    person.attrs["survey"] = "invented"
    return Frame(
        {
            "person": person,
            "benunit": pd.DataFrame(
                {"benunit_id": np.array([21, 22, 23], dtype=np.int64)}
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.array([31, 32], dtype=np.int64),
                    "rooms": np.array([4, 2], dtype=np.int64),
                }
            ),
        },
        _SCHEMA,
        {"household": Weights(np.array([1.5, 2.5]), WeightKind.DESIGN)},
        pd.Series(["a", "a", "b", "b"], person.index, dtype=object, name="stratum"),
        mass_log=(
            MassChangeRecord(
                entity="household",
                old_total=4.0,
                new_total=4.0,
                declared_factor=1.0,
                reason="an invented conserving step",
            ),
        ),
        metadata={"source": "invented", "time_period": "2023"},
    )


#: Outputs of which some need a cast and some are already at their dtype.
_OUTPUTS = (
    Owned("person", "pay", "float32"),
    Owned("person", "age", "Int64"),
    Owned("person", "is_disabled", "bool"),
    Owned("person", "region", "string"),
    Owned("person", "rent", "float64"),
    Owned("household", "rooms", "int32"),
)


def _constructed_frame(
    frame: Frame, outputs: tuple[Owned, ...], metadata: dict[str, object]
) -> Frame:
    """The first frame as both countries' kernels built it before."""

    tables = {entity: frame.table(entity).copy(deep=True) for entity in frame.entities}
    for owned in outputs:
        column = tables[owned.entity][owned.column]
        tables[owned.entity][owned.column] = column.astype(
            dtype_for_token(owned.dtype)
        ).array
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=metadata,
    )


def _blocks(table: pd.DataFrame) -> list[tuple[object, ...]]:
    """The table's blocks, whatever order pandas lists them in."""

    return sorted(block_layout(table), key=repr)


def test_created_frame_holds_what_the_frame_constructor_gave() -> None:
    frame = _frame()
    metadata = {**frame.metadata, "time_period": "2024"}

    created = created_frame(frame, _OUTPUTS, metadata=metadata)

    expected = _constructed_frame(frame, _OUTPUTS, metadata)
    assert frame_contents_sha256(created) == frame_contents_sha256(expected)
    for entity in frame.entities:
        assert _blocks(created.table(entity)) == _blocks(expected.table(entity)), entity
    for owned in _OUTPUTS:
        assert created.table(owned.entity)[owned.column].dtype == dtype_for_token(
            owned.dtype
        )


def test_created_frame_keeps_the_frames_metadata_unless_given_its_own() -> None:
    frame = _frame()

    assert created_frame(frame, _OUTPUTS).metadata == frame.metadata
    for metadata in ({"time_period": "2024"}, {}):
        created = created_frame(frame, _OUTPUTS, metadata=metadata)
        assert dict(created.metadata) == metadata


def test_created_frame_shares_no_memory_with_its_input_and_leaves_it_unchanged() -> (
    None
):
    frame = _frame()
    before = {entity: memory_digest(frame.table(entity)) for entity in frame.entities}

    created = created_frame(frame, _OUTPUTS)

    for entity in frame.entities:
        assert shares_memory(created.table(entity), frame.table(entity)) == [], entity
        assert memory_digest(frame.table(entity)) == before[entity], entity
    assert not np.shares_memory(created.strata.to_numpy(), frame.strata.to_numpy())


def test_created_frame_names_every_declared_output_a_table_lacks() -> None:
    outputs = (
        Owned("person", "pay", "float32"),
        Owned("person", "shoe_size", "float64"),
        Owned("household", "gardens", "int64"),
    )

    with pytest.raises(
        ValueError, match="person.shoe_size, household.gardens"
    ) as error:
        created_frame(_frame(), outputs)

    assert "person.pay" not in str(error.value)


def _measured_frame() -> Frame:
    """200,000 people in 100,000 benefit units and households, with 40 float
    columns in each table."""

    people, groups = 200_000, 100_000
    generator = np.random.default_rng(0)
    membership = np.arange(people, dtype=np.int64) // 2

    def table(entity: str, identifiers: dict[str, np.ndarray]) -> pd.DataFrame:
        rows = len(identifiers[f"{entity}_id"])
        return pd.DataFrame(
            identifiers
            | {
                f"{entity}_amount_{number}": generator.normal(size=rows)
                for number in range(40)
            }
        )

    return Frame(
        {
            "person": table(
                "person",
                {
                    "person_id": np.arange(people, dtype=np.int64),
                    "person_benunit_id": membership,
                    "person_household_id": membership.copy(),
                },
            ),
            "benunit": table(
                "benunit", {"benunit_id": np.arange(groups, dtype=np.int64)}
            ),
            "household": table(
                "household", {"household_id": np.arange(groups, dtype=np.int64)}
            ),
        },
        _SCHEMA,
        {"household": Weights(np.ones(groups), WeightKind.DESIGN)},
    )


@pytest.mark.parametrize(
    ("cast_prefix", "cast_dtype", "limit"),
    [
        pytest.param("person_amount_0", "float32", 1.2, id="one_column_cast"),
        pytest.param("", "int64", 1.4, id="every_amount_cast"),
    ],
)
def test_created_frame_needs_memory_for_one_copy_of_its_tables(
    cast_prefix: str, cast_dtype: str, limit: float
) -> None:
    """The peak above the input, as a share of the input tables' size.

    Every amount is a declared output, as a root node declares its columns.
    The code this replaced needed 2.70 times the tables with one of them cast.
    With all of them cast, the peak also holds one table's cast columns, and not
    every table's.
    """

    frame = _measured_frame()
    outputs = tuple(
        Owned(
            entity, column, cast_dtype if column.startswith(cast_prefix) else "float64"
        )
        for entity in frame.entities
        for column in frame.table(entity).columns
        if "_amount_" in column
    )
    table_bytes = sum(
        int(frame.table(entity).memory_usage(index=False).sum())
        for entity in frame.entities
    )
    created_frame(_frame(), _OUTPUTS)  # loads what a first call loads, unmeasured
    gc.collect()
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        created = created_frame(frame, outputs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert created.table("person")["person_amount_0"].dtype == np.dtype(cast_dtype)
    assert (peak - baseline) / table_bytes <= limit


@pytest.mark.parametrize("entity", ["person", "household"])
def test_entity_id_index_holds_a_copy_of_the_entitys_ids(entity: str) -> None:
    frame = _frame()
    identifiers = frame.table(entity)[f"{entity}_id"]

    index = entity_id_index(frame, entity)

    assert index.name == f"{entity}_id"
    assert index.tolist() == identifiers.tolist()
    assert not np.shares_memory(index.to_numpy(), identifiers.to_numpy())


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_owned_column_is_a_cast_copy_indexed_by_entity_id(dtype: str) -> None:
    frame = _frame()
    before = memory_digest(frame.table("person"))

    owned = owned_column(frame, "person", "pay", dtype)

    pd.testing.assert_series_equal(
        owned,
        pd.Series(
            np.array([100.0, 0.1, 0.0, 250.5], dtype=dtype),
            index=pd.Index([11, 12, 13, 14], name="person_id"),
            name="pay",
        ),
    )
    assert not np.shares_memory(
        owned.to_numpy(), frame.table("person")["pay"].to_numpy()
    )
    assert memory_digest(frame.table("person")) == before


def test_owned_column_copies_a_nullable_column_already_at_its_dtype() -> None:
    frame = _frame()

    owned = owned_column(frame, "person", "hours", "Int64")

    assert owned.dtype == pd.Int64Dtype()
    assert owned.isna().tolist() == [False, True, False, False]
    assert (
        shares_memory(owned.reset_index(drop=True).to_frame(), frame.table("person"))
        == []
    )


def test_cast_owned_returns_a_column_already_at_its_dtype_itself() -> None:
    pay = pd.Series([1.0, 2.0], name="pay")

    assert cast_owned(pay, "float64") is pay
    assert cast_owned(pay, "float32").dtype == np.float32
