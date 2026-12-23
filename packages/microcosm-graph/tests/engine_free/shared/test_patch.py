"""Storing a step's result shares the population's unchanged columns.

``patch`` turns a kernel's result into the next population version. It builds
the next frame with ``Frame.replace_tables`` from tables taken with
``copy_for_pandas_writes``, so every column and table the step leaves alone
keeps the memory of the incumbent population's, and pandas copies a column
only when a write reaches it. These tests pin that contract:

- storing one changed column or a frame mass record allocates at most a fifth
  of the population's tables, measured with ``tracemalloc``, and storing new
  weights copies no table;
- a table pandas holds in more than 100 NumPy blocks is rebuilt once, which
  costs one copy of that table and no copy of any other;
- over 120 steps that each rewrite a different column of one table, and over
  100 steps that rewrite the same column, the memory the latest population
  holds after every step stays within 2.2 copies of the table;
- a step's result must name the owned ids exactly, without a cast between
  integer and float labels;
- ``run_graph`` compares the shared columns and weight vectors of every
  population it keeps once at the end of the run, so a ``ufunc.at`` write
  into one, which read-only memory does not stop, fails the run and evicts
  what the run wrote, and it compares nothing when the run keeps no
  population; the same refusal raised earlier, while a step's result is
  stored or inside a kernel that builds a ``Frame``, evicts what the run
  wrote too;
- a stored population's tables refuse item writes, and a pandas write into a
  later population's table leaves the earlier population's values as they
  were.

Synthetic frames only: no data file, no country package, no engine.
"""

from __future__ import annotations

import gc
import hashlib
import tracemalloc
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import (
    EntitySchema,
    Frame,
    SharedColumnChangedError,
    WeightKind,
    Weights,
)
from microcosm.graph.decl import (
    Graph,
    Node,
    Owned,
    Slice,
    SourceRef,
    StructuralDelta,
    WeightUpdate,
    compile_graph,
)
from microcosm.graph.executor import NodeRejected, run_graph
from microcosm.graph.kernel import (
    Capabilities,
    Determinism,
    KernelContext,
    KernelRegistry,
    KernelResult,
    KernelRole,
)
from microcosm.graph.manifest import RunManifest
from microcosm.graph.population import Population, PopulationError, patch
from microcosm.graph.store import ContentStore
from microcosm.graph.weight_update import weight_update_receipt

#: The most a step that stores a changed column or a frame mass record may
#: allocate above its input, as a share of the population's tables.
ONE_STEP_SHARE = 0.2
#: The most memory the latest population may hold after the column chain, in
#: copies of the table the chain rewrites.
CHAIN_HELD_COPIES = 2.2
#: pandas warns of a fragmented table above this many blocks, and ``patch``
#: rebuilds a table that holds more NumPy blocks than this.
MOST_NUMPY_BLOCKS = 100

PEOPLE = 20_000
NUMBER_COLUMNS = 40
SCHEMA = EntitySchema(group_entities=("household",))


def _number_columns(
    prefix: str, rows: int, count: int, generator: np.random.Generator
) -> dict[str, np.ndarray]:
    return {f"{prefix}{position}": generator.random(rows) for position in range(count)}


def _person_table(
    people: int, columns: int, generator: np.random.Generator
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "person_id": np.arange(people, dtype=np.int64),
            "person_household_id": np.arange(people, dtype=np.int64) // 2,
            "flag": pd.array(generator.random(people) < 0.5, dtype="boolean"),
            "count": pd.array(np.arange(people) % 7, dtype="Int64"),
            **_number_columns("person_value_", people, columns, generator),
        }
    )


def _household_table(
    households: int, columns: int, generator: np.random.Generator
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "household_id": np.arange(households, dtype=np.int64),
            **_number_columns("household_value_", households, columns, generator),
        }
    )


def _wide_population(
    *, people: int = PEOPLE, person_columns: int = NUMBER_COLUMNS
) -> Population:
    """Two people a household, with ``person_columns`` number columns a person.

    The household table has :data:`NUMBER_COLUMNS` number columns.
    """

    generator = np.random.default_rng(20261222)
    households = people // 2
    frame = Frame(
        {
            "person": _person_table(people, person_columns, generator),
            "household": _household_table(households, NUMBER_COLUMNS, generator),
        },
        SCHEMA,
        {"household": Weights(np.ones(households), WeightKind.DESIGN)},
    )
    return Population.from_frame(frame, "source")


def _fragmented_population() -> Population:
    """A population whose person table pandas holds in over 100 NumPy blocks.

    A table read back from a checkpoint holds one block per column. Each
    column inserted below is a block of its own, and ``Frame.adopt`` keeps the
    table as it is given.
    """

    generator = np.random.default_rng(20261223)
    households = PEOPLE // 2
    person = _person_table(PEOPLE, 0, generator)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        for position in range(MOST_NUMPY_BLOCKS + 20):
            person[f"person_value_{position}"] = generator.random(PEOPLE)
    frame = Frame.adopt(
        {
            "person": person,
            "household": _household_table(households, NUMBER_COLUMNS, generator),
        },
        SCHEMA,
        {"household": Weights(np.ones(households), WeightKind.DESIGN)},
    )
    assert _numpy_block_count(frame.table("person")) > MOST_NUMPY_BLOCKS
    return Population.from_frame(frame, "source")


def _numpy_block_count(table: pd.DataFrame) -> int:
    """How many of the blocks pandas holds ``table`` in hold NumPy arrays."""

    return sum(isinstance(block.values, np.ndarray) for block in table._mgr.blocks)


def _table_bytes(frame: Frame, entities: tuple[str, ...] | None = None) -> int:
    return sum(
        int(frame.table(entity).memory_usage(index=True, deep=True).sum())
        for entity in (frame.entities if entities is None else entities)
    )


def _traced_peak[Result](run: Callable[[], Result]) -> tuple[int, Result]:
    """The most memory ``run`` allocated at once above what it started with."""

    gc.collect()
    tracemalloc.start()
    try:
        started, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        outcome = run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak - started, outcome


def _rewrite(column: str) -> Node:
    """An ordinary member of ``source`` that rewrites one person column."""

    return Node(
        f"rewrite_{column}",
        "test@1",
        inputs=(Slice("person", ("person_id",)),),
        outputs=(Owned("person", column, "float64"),),
        population="source",
    )


def _new_values(population: Population, column: str, offset: float) -> KernelResult:
    person_ids = population.frame.table("person")["person_id"].to_numpy(copy=True)
    values = np.linspace(offset, offset + 1.0, len(person_ids))
    return KernelResult(
        columns={("person", column): pd.Series(values, index=pd.Index(person_ids))}
    )


def _shares_memory(earlier: Frame, later: Frame, entity: str, column: str) -> bool:
    return np.shares_memory(
        earlier.table(entity)[column].to_numpy(), later.table(entity)[column].to_numpy()
    )


def _column_digest(frame: Frame, entity: str, column: str) -> str:
    values = frame.table(entity)[column].to_numpy(copy=True)
    return hashlib.sha256(values.tobytes()).hexdigest()


# ----------------------------------------------------------------------
# Memory a step needs while its result is stored
# ----------------------------------------------------------------------


def test_storing_one_changed_column_copies_no_table() -> None:
    population = _wide_population()
    node = _rewrite("person_value_3")
    result = _new_values(population, "person_value_3", 7.0)
    population_bytes = _table_bytes(population.frame)

    peak, updated = _traced_peak(lambda: patch(population, node, result))

    assert peak <= ONE_STEP_SHARE * population_bytes, (
        f"Storing one column allocated {peak / population_bytes:.2f} times the "
        "population's tables."
    )
    assert np.array_equal(
        updated.frame.table("person")["person_value_3"].to_numpy(),
        result.columns[("person", "person_value_3")].to_numpy(),
    )
    assert not _shares_memory(
        population.frame, updated.frame, "person", "person_value_3"
    )
    for entity, column in (
        ("person", "person_value_0"),
        ("person", "flag"),
        ("household", "household_value_0"),
    ):
        assert _shares_memory(population.frame, updated.frame, entity, column)


def test_storing_a_masked_column_shares_the_rows_it_leaves_alone() -> None:
    population = _wide_population()
    node = Node(
        "rewrite_flagged",
        "test@1",
        inputs=(Slice("person", ("flag",)),),
        outputs=(Owned("person", "person_value_5", "float64", rows="flag"),),
        population="source",
    )
    person = population.frame.table("person")
    flagged = person["flag"].to_numpy(dtype=np.bool_, na_value=False)
    flagged_ids = person["person_id"].to_numpy(copy=True)[flagged]
    result = KernelResult(
        columns={
            ("person", "person_value_5"): pd.Series(
                np.full(len(flagged_ids), -1.0), index=pd.Index(flagged_ids)
            )
        }
    )
    population_bytes = _table_bytes(population.frame)

    peak, updated = _traced_peak(lambda: patch(population, node, result))

    assert peak <= ONE_STEP_SHARE * population_bytes
    stored = updated.frame.table("person")["person_value_5"].to_numpy()
    incumbent = person["person_value_5"].to_numpy()
    assert (stored[flagged] == -1.0).all()
    assert np.array_equal(stored[~flagged], incumbent[~flagged])
    assert _shares_memory(population.frame, updated.frame, "person", "person_value_6")


def test_storing_a_new_column_appends_it_and_shares_the_others() -> None:
    population = _wide_population()
    node = Node(
        "new_column",
        "test@1",
        inputs=(Slice("person", ("person_id",)),),
        outputs=(Owned("person", "added", "float64"),),
        population="source",
    )
    result = _new_values(population, "added", 3.0)
    population_bytes = _table_bytes(population.frame)

    peak, updated = _traced_peak(lambda: patch(population, node, result))

    assert peak <= ONE_STEP_SHARE * population_bytes
    person = updated.frame.table("person")
    assert list(person.columns) == [
        *population.frame.table("person").columns,
        "added",
    ]
    assert updated.owners[("person", "added")] == "new_column"
    assert _shares_memory(population.frame, updated.frame, "person", "person_value_0")


def test_storing_new_weights_copies_no_table() -> None:
    population = _wide_population()
    node = Node(
        "normalize",
        "test@1",
        structural=StructuralDelta.REWEIGHT,
        base="source",
        weights=WeightUpdate("household", "design", "scale every household"),
        mass="declared",
    )
    frame = population.frame
    before = frame.stratum_mass()
    household_ids = frame.table("household")["household_id"].tolist()
    result = KernelResult(
        weights=Weights(frame.weights_for("household").values * 2.0, WeightKind.DESIGN),
        receipt={
            "weight_update": weight_update_receipt(household_ids),
            "mass": {
                "policy": "declared",
                "before": float(before.sum()),
                "after": float(before.sum()) * 2.0,
                "stratum_before": {key: float(value) for key, value in before.items()},
                "stratum_after": {
                    key: float(value) * 2.0 for key, value in before.items()
                },
            },
        },
    )
    population_bytes = _table_bytes(frame)

    peak, updated = _traced_peak(lambda: patch(population, node, result))

    # The REWEIGHT's checks of its ids hold Python sets of them, which cost
    # more than a fifth of these tables; a copy of the tables would cost one.
    assert peak < population_bytes, (
        f"Storing new weights allocated {peak / population_bytes:.2f} times the "
        "population's tables."
    )
    assert np.array_equal(
        updated.frame.weights_for("household").values,
        frame.weights_for("household").values * 2.0,
    )
    for entity in frame.entities:
        for column in frame.table(entity).columns:
            assert _shares_memory(frame, updated.frame, entity, str(column))


def test_storing_a_frame_mass_record_shares_every_unchanged_column() -> None:
    population = _wide_population()
    node = _rewrite("person_value_8")
    total = population.frame.weights_for("household").total
    values = _new_values(population, "person_value_8", 2.0)
    result = KernelResult(
        columns=values.columns,
        receipt={
            "frame_mass_log_append": [
                {
                    "entity": "household",
                    "old_total": total,
                    "new_total": total,
                    "declared_factor": 1.0,
                    "reason": "conservation check",
                }
            ]
        },
    )
    population_bytes = _table_bytes(population.frame)

    peak, updated = _traced_peak(lambda: patch(population, node, result))

    assert peak <= ONE_STEP_SHARE * population_bytes
    assert len(updated.frame.mass_log) == len(population.frame.mass_log) + 1
    assert updated.frame.mass_log[-1].reason == "conservation check"
    assert _shares_memory(population.frame, updated.frame, "person", "person_value_0")
    assert _shares_memory(
        population.frame, updated.frame, "household", "household_value_0"
    )


def test_a_step_that_rebuilds_a_fragmented_table_copies_only_that_table() -> None:
    population = _fragmented_population()
    node = _rewrite("person_value_3")
    result = _new_values(population, "person_value_3", 5.0)
    person_bytes = _table_bytes(population.frame, ("person",))
    population_bytes = _table_bytes(population.frame)

    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        peak, updated = _traced_peak(lambda: patch(population, node, result))

    assert peak <= person_bytes + ONE_STEP_SHARE * population_bytes, (
        f"The rebuild allocated {peak / person_bytes:.2f} times the person table."
    )
    stored = updated.frame.table("person")
    assert _numpy_block_count(stored) <= len(
        {dtype for dtype in stored.dtypes if isinstance(dtype, np.dtype)}
    )
    pd.testing.assert_frame_equal(
        stored.drop(columns="person_value_3"),
        population.frame.table("person").drop(columns="person_value_3"),
    )
    assert _shares_memory(
        population.frame, updated.frame, "household", "household_value_0"
    )


def test_memory_held_after_120_column_rewrites_stays_within_two_tables() -> None:
    steps = 120
    _warm_up()
    tracemalloc.start()
    try:
        started, _ = tracemalloc.get_traced_memory()
        # Each new column also costs pandas and the shared-column check a few
        # kilobytes whatever the number of rows; with 10,000 people that stays
        # small next to the table.
        population = _wide_population(people=10_000, person_columns=steps + 10)
        person_bytes = _table_bytes(population.frame, ("person",))
        most_held = 0
        largest_block_count = 0
        for step in range(steps):
            column = f"person_value_{step}"
            result = _new_values(population, column, float(step))
            population = patch(population, _rewrite(column), result)
            del result
            gc.collect()
            held, _ = tracemalloc.get_traced_memory()
            most_held = max(most_held, held - started)
            largest_block_count = max(
                largest_block_count,
                _numpy_block_count(population.frame.table("person")),
            )
    finally:
        tracemalloc.stop()

    # Read after every step: the rebuild at over 100 NumPy blocks frees the
    # blocks earlier steps split, so memory read only after it would not show
    # what the latest population held just before it.
    assert most_held <= CHAIN_HELD_COPIES * person_bytes, (
        f"The latest population held up to {most_held / person_bytes:.2f} "
        "copies of the person table."
    )
    assert largest_block_count <= MOST_NUMPY_BLOCKS + 1
    person = population.frame.table("person")
    for step in range(steps):
        assert person[f"person_value_{step}"].iloc[0] == float(step)


def _nullable_population(*, people: int, nullable_columns: int) -> Population:
    """A population whose person table also holds ``nullable_columns`` Int64 columns."""

    population = _wide_population(people=people, person_columns=1)
    person = population.frame.table("person").copy()
    for position in range(nullable_columns):
        person[f"person_count_{position}"] = pd.array(
            np.arange(people) % (position + 2), dtype="Int64"
        )
    return Population.from_frame(
        population.frame.replace_tables(person=person), "source"
    )


def _warm_up() -> None:
    """Build a small population and store a step, outside any measurement.

    A process allocates some memory once, the first time it imports a module
    or builds a kind of pandas object, and keeps it. Doing that before
    ``tracemalloc`` starts keeps it out of what a test reads, whichever tests
    ran before it in the process.
    """

    population = _nullable_population(people=10, nullable_columns=2)
    for step in range(2):
        patch(
            population,
            _rewrite("person_value_0"),
            _new_values(population, "person_value_0", float(step)),
        )


def test_memory_held_after_100_rewrites_of_one_column_stays_within_two_tables() -> None:
    """Rewriting one column again and again never rebuilds the table.

    Each rewrite replaces the one block that holds the column, so the table
    never holds more than 100 NumPy blocks. Its 40 nullable columns are each
    two arrays, so anything a step adds to every array of the table shows.
    """

    steps = 100
    _warm_up()
    tracemalloc.start()
    try:
        started, _ = tracemalloc.get_traced_memory()
        # pandas keeps a list of references for each block it shares, and
        # clears the list once it passes 500 entries, which adds up to about
        # 200 KiB whatever the number of rows; with 5,000 people that stays
        # small next to the table.
        population = _nullable_population(people=5_000, nullable_columns=40)
        person_bytes = _table_bytes(population.frame, ("person",))
        most_held = 0
        for step in range(steps):
            result = _new_values(population, "person_value_0", float(step))
            population = patch(population, _rewrite("person_value_0"), result)
            del result
            gc.collect()
            held, _ = tracemalloc.get_traced_memory()
            most_held = max(most_held, held - started)
    finally:
        tracemalloc.stop()

    assert most_held <= CHAIN_HELD_COPIES * person_bytes, (
        f"The latest population held up to {most_held / person_bytes:.2f} "
        "copies of the person table."
    )
    assert population.frame.table("person")["person_value_0"].iloc[0] == float(
        steps - 1
    )


def test_the_column_chain_shares_the_table_it_does_not_write() -> None:
    population = _wide_population(people=2_000, person_columns=12)
    first = population
    for step in range(10):
        column = f"person_value_{step}"
        population = patch(
            population, _rewrite(column), _new_values(population, column, step)
        )
    assert _shares_memory(first.frame, population.frame, "household", "household_id")
    assert _shares_memory(
        first.frame, population.frame, "household", "household_value_0"
    )
    assert _shares_memory(first.frame, population.frame, "person", "person_value_11")


# ----------------------------------------------------------------------
# Writes into a population's columns
# ----------------------------------------------------------------------


def test_a_stored_nullable_column_refuses_writes_through_to_numpy() -> None:
    population = _wide_population(people=2_000)
    updated = patch(
        population,
        _rewrite("person_value_1"),
        _new_values(population, "person_value_1", 1.0),
    )
    flag = updated.frame.table("person")["flag"]
    assert not flag.isna().any()
    values = flag.to_numpy()
    with pytest.raises(ValueError, match="read-only"):
        values[0] = not values[0]


def test_a_pandas_write_into_a_later_population_leaves_the_earlier_one() -> None:
    earlier = _wide_population(people=2_000)
    later = patch(
        earlier,
        _rewrite("person_value_1"),
        _new_values(earlier, "person_value_1", 1.0),
    )
    digest = _column_digest(earlier.frame, "person", "person_value_0")
    assert _shares_memory(earlier.frame, later.frame, "person", "person_value_0")

    # The table object the later frame stores, as code reaching a private
    # attribute would write to it.
    stored = later.frame._tables["person"]
    stored.loc[stored.index[0], "person_value_0"] = -5.0

    assert _column_digest(earlier.frame, "person", "person_value_0") == digest
    earlier.frame.check_shared_columns()


# ----------------------------------------------------------------------
# The ids a step's result names
# ----------------------------------------------------------------------


def _two_people(person_ids: list[int]) -> Population:
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray(person_ids, dtype=np.int64),
                    "person_household_id": np.zeros(2, dtype=np.int64),
                    "age": np.asarray([1.0, 2.0]),
                }
            ),
            "household": pd.DataFrame({"household_id": np.zeros(1, dtype=np.int64)}),
        },
        SCHEMA,
        {"household": Weights(np.ones(1), WeightKind.DESIGN)},
    )
    return Population.from_frame(frame, "source")


def _ages(labels: pd.Index) -> KernelResult:
    return KernelResult(
        columns={("person", "age"): pd.Series([10.0, 20.0], index=labels)}
    )


def test_storing_refuses_ids_that_equal_the_owned_ids_only_as_floats() -> None:
    # 2**53 + 1 has no float64 of its own: as a float it is 2**53.
    population = _two_people([2**53, 2**53 + 1])
    labels = pd.Index([2.0**53, 2.0**53 + 2.0], dtype="float64")

    with pytest.raises(PopulationError, match="must equal the declared owned ids"):
        patch(population, _rewrite("age"), _ages(labels))


def test_storing_refuses_a_boolean_index_for_integer_ids() -> None:
    population = _two_people([0, 1])
    labels = pd.Index([False, True], dtype="bool")

    with pytest.raises(PopulationError, match="must equal the declared owned ids"):
        patch(population, _rewrite("age"), _ages(labels))


def test_storing_accepts_a_float_index_that_names_every_id() -> None:
    population = _two_people([5, 7])
    labels = pd.Index([7.0, 5.0], dtype="float64")

    updated = patch(population, _rewrite("age"), _ages(labels))

    assert updated.frame.table("person")["age"].tolist() == [20.0, 10.0]


# ----------------------------------------------------------------------
# run_graph compares the shared columns of the populations it keeps
# ----------------------------------------------------------------------


class _Kernel:
    def __init__(
        self,
        ref: str,
        capabilities: Capabilities,
        compute: Callable[[KernelContext], KernelResult],
    ) -> None:
        self.ref = ref
        self.capabilities = capabilities
        self.compute = compute

    def implementation_hash(self) -> str:
        return hashlib.sha256(self.ref.encode()).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        return self.compute(context)


def _created(context: KernelContext) -> KernelResult:
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3], dtype=np.int64),
            "person_household_id": np.asarray([10, 10, 20], dtype=np.int64),
            "age": np.asarray([10.0, 20.0, 30.0], dtype=np.float64),
        }
    )
    household = pd.DataFrame({"household_id": np.asarray([10, 20], dtype=np.int64)})
    return KernelResult(
        frame=Frame(
            {"person": person, "household": household},
            SCHEMA,
            {"household": Weights(np.asarray([1.0, 2.0]), WeightKind.DESIGN)},
        )
    )


def _doubled(context: KernelContext) -> KernelResult:
    table = context.tables["person"]
    target = str(context.params["target"])
    return KernelResult(
        columns={
            ("person", target): pd.Series(
                table["age"].to_numpy(dtype=np.float64) * 2.0,
                index=pd.Index(table["person_id"], name="person_id"),
            )
        }
    )


def _everyone(context: KernelContext) -> KernelResult:
    person_ids = context.tables["person"]["person_id"]
    return KernelResult(keep=pd.Series(True, index=person_ids, dtype="bool"))


def _older(context: KernelContext) -> KernelResult:
    table = context.tables["person"]
    return KernelResult(
        columns={
            ("person", "age"): pd.Series(
                table["age"].to_numpy(dtype=np.float64) + 100.0,
                index=pd.Index(table["person_id"], name="person_id"),
            )
        }
    )


def _framed(context: KernelContext) -> KernelResult:
    """Build a ``Frame`` over the context's person table, as the US post-transfer
    kernels do, and pass every person."""

    person = context.tables["person"]
    household_ids = np.unique(person["person_household_id"].to_numpy())
    frame = Frame(
        {"person": person, "household": pd.DataFrame({"household_id": household_ids})},
        SCHEMA,
        {"household": Weights(np.ones(len(household_ids)), WeightKind.DESIGN)},
    )
    person_ids = frame.table("person")["person_id"]
    return KernelResult(
        columns={
            ("person", "third"): pd.Series(
                "pass", index=pd.Index(person_ids, name="person_id"), dtype="string"
            )
        },
        receipt={"outcome": "pass"},
    )


def _registry() -> KernelRegistry:
    registry = KernelRegistry()
    registry.register(
        _Kernel(
            "created@1",
            Capabilities(Determinism.DETERMINISTIC, structural=StructuralDelta.CREATE),
            _created,
        )
    )
    registry.register(
        _Kernel("doubled@1", Capabilities(Determinism.DETERMINISTIC), _doubled)
    )
    registry.register(
        _Kernel(
            "everyone@1",
            Capabilities(Determinism.DETERMINISTIC, structural=StructuralDelta.FILTER),
            _everyone,
        )
    )
    registry.register(
        _Kernel("older@1", Capabilities(Determinism.DETERMINISTIC), _older)
    )
    registry.register(
        _Kernel("framed@1", Capabilities(Determinism.DETERMINISTIC), _framed)
    )
    registry.register(
        _Kernel(
            "framed.check@1",
            Capabilities(Determinism.DETERMINISTIC, role=KernelRole.GATE),
            _framed,
        )
    )
    return registry


def _graph() -> Graph:
    """``survey``, then two members that each add one column to its people."""

    members = tuple(
        Node(
            target,
            "doubled@1",
            inputs=(Slice("person", ("age",)),),
            outputs=(Owned("person", target, "float64"),),
            params={"target": target},
            population="survey",
        )
        for target in ("first", "second")
    )
    created = Node(
        "survey",
        "created@1",
        sources=("survey",),
        structural=StructuralDelta.CREATE,
        outputs=(Owned("person", "age", "float64"),),
    )
    return Graph("toy", (SourceRef("survey", "csv-tables"),), (created, *members))


def _framing_graph(kernel: str) -> Graph:
    """:func:`_graph`, then ``third``, a member of ``survey`` whose kernel builds a
    ``Frame`` over the people it reads."""

    base = _graph()
    third = Node(
        "third",
        kernel,
        inputs=(Slice("person", ("age",)),),
        outputs=(Owned("person", "third", "string"),),
        population="survey",
    )
    return Graph(base.country, base.sources, (*base.nodes, third))


def _rewriting_graph() -> Graph:
    """:func:`_graph`, then ``everyone``, a selection of every person, whose
    member ``older`` rewrites ``age``.

    Storing ``older``'s result replaces the ``age`` column that ``everyone``
    shares with ``survey``, so ``Frame.replace_tables`` compares it during the
    run.
    """

    base = _graph()
    everyone = Node(
        "everyone",
        "everyone@1",
        inputs=(Slice("person", ("age",)),),
        structural=StructuralDelta.FILTER,
        base="survey",
    )
    older = Node(
        "older",
        "older@1",
        inputs=(Slice("person", ("age",)),),
        outputs=(Owned("person", "age", "float64", rewrite=True),),
        population="everyone",
    )
    return Graph(base.country, base.sources, (*base.nodes, everyone, older))


def _source(tmp_path: Path) -> Path:
    root = tmp_path / "survey"
    root.mkdir()
    (root / "value.txt").write_text("0", encoding="utf-8")
    return root


def _run_writing_after(
    tmp_path: Path,
    node_id: str,
    write: Callable[[Population], None],
    *,
    retain: tuple[str, ...] | None = None,
) -> None:
    """Run the graph, calling ``write`` on the live population ``node_id`` made."""

    def observe(observed_id: str, population: Population) -> None:
        if observed_id == node_id:
            write(population)

    run_graph(
        compile_graph(_graph()),
        sources={"survey": _source(tmp_path)},
        store=ContentStore(tmp_path / "store"),
        kernels=_registry(),
        retain_populations=retain,
        _population_observer=observe,
        _population_observer_detach=False,
    )


def _add_at_into_age(population: Population) -> None:
    np.add.at(population.frame.table("person")["age"].to_numpy(), [0], 1.0)


def _add_at_into_weights(population: Population) -> None:
    np.add.at(population.frame.weights_for("household").values, [0], 1.0)


def test_run_graph_refuses_a_ufunc_at_write_into_a_shared_column(
    tmp_path: Path,
) -> None:
    with pytest.raises(SharedColumnChangedError) as refusal:
        _run_writing_after(tmp_path, "first", _add_at_into_age)
    assert ("person", "age") in refusal.value.changed_columns


def test_run_graph_refuses_a_ufunc_at_write_into_a_shared_weight_vector(
    tmp_path: Path,
) -> None:
    with pytest.raises(SharedColumnChangedError) as refusal:
        _run_writing_after(tmp_path, "first", _add_at_into_weights)
    assert ("weights", "household") in refusal.value.changed_columns


def test_run_graph_compares_each_kept_population_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[Frame] = []
    original = Frame.check_shared_columns

    def counting(frame: Frame) -> None:
        checked.append(frame)
        original(frame)

    monkeypatch.setattr(Frame, "check_shared_columns", counting)

    manifest = run_graph(
        compile_graph(_graph()),
        sources={"survey": _source(tmp_path)},
        store=ContentStore(tmp_path / "store"),
        kernels=_registry(),
    )

    # The manifest wraps each kept frame in a view over the same stored tables.
    assert [id(frame._tables) for frame in checked] == [
        id(view._tables) for view in manifest.populations.values()
    ]


def test_run_graph_compares_nothing_when_it_keeps_no_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[Frame] = []

    def counting(frame: Frame) -> None:
        checked.append(frame)

    monkeypatch.setattr(Frame, "check_shared_columns", counting)

    _run_writing_after(tmp_path, "first", _add_at_into_age, retain=())

    assert checked == []


def test_a_run_refused_for_a_changed_shared_column_leaves_nothing_to_reuse(
    tmp_path: Path,
) -> None:
    source = _source(tmp_path)
    store = ContentStore(tmp_path / "store")

    def observe(observed_id: str, population: Population) -> None:
        if observed_id == "first":
            _add_at_into_age(population)

    with pytest.raises(SharedColumnChangedError) as refusal:
        run_graph(
            compile_graph(_graph()),
            sources={"survey": source},
            store=store,
            kernels=_registry(),
            _population_observer=observe,
            _population_observer_detach=False,
        )
    assert any("evicted" in note for note in getattr(refusal.value, "__notes__", ()))

    manifest = run_graph(
        compile_graph(_graph()),
        sources={"survey": source},
        store=store,
        kernels=_registry(),
    )

    assert not any(receipt.hit for receipt in manifest.nodes.values())
    person = manifest.populations["survey"].table("person")
    assert person["age"].tolist() == [10.0, 20.0, 30.0]
    assert person["first"].tolist() == [20.0, 40.0, 60.0]
    assert person["second"].tolist() == [20.0, 40.0, 60.0]


def test_a_run_refused_during_its_steps_for_a_changed_shared_column_leaves_nothing_to_reuse(
    tmp_path: Path,
) -> None:
    source = _source(tmp_path)
    store = ContentStore(tmp_path / "store")

    def observe(observed_id: str, population: Population) -> None:
        if observed_id == "first":
            _add_at_into_age(population)

    with pytest.raises(SharedColumnChangedError) as refusal:
        run_graph(
            compile_graph(_rewriting_graph()),
            sources={"survey": source},
            store=store,
            kernels=_registry(),
            _population_observer=observe,
            _population_observer_detach=False,
        )
    # Raised by Frame.replace_tables while ``older``'s result is stored, before
    # the run reaches its end-of-run comparison.
    assert "check_columns_leaving" in {entry.name for entry in refusal.traceback}
    assert any("evicted" in note for note in getattr(refusal.value, "__notes__", ()))

    manifest = run_graph(
        compile_graph(_rewriting_graph()),
        sources={"survey": source},
        store=store,
        kernels=_registry(),
    )

    assert not any(receipt.hit for receipt in manifest.nodes.values())
    survey = manifest.populations["survey"].table("person")
    assert survey["age"].tolist() == [10.0, 20.0, 30.0]
    assert survey["second"].tolist() == [20.0, 40.0, 60.0]
    assert manifest.populations["everyone"].table("person")["age"].tolist() == [
        110.0,
        120.0,
        130.0,
    ]


@pytest.mark.parametrize(
    ("kernel", "retain"),
    [("framed@1", None), ("framed.check@1", ())],
    ids=["ordinary_kernel", "validation_check_kernel"],
)
def test_a_run_refused_inside_a_kernel_for_a_changed_shared_column_leaves_nothing_to_reuse(
    tmp_path: Path, kernel: str, retain: tuple[str, ...] | None
) -> None:
    # A kernel that builds a Frame over its context compares the memory its
    # tables share with the populations. Neither a node's failure nor a
    # validation check's "fail" verdict may stand in for that refusal.
    source = _source(tmp_path)
    store = ContentStore(tmp_path / "store")

    def observe(observed_id: str, population: Population) -> None:
        if observed_id == "first":
            _add_at_into_age(population)

    with pytest.raises(SharedColumnChangedError) as refusal:
        run_graph(
            compile_graph(_framing_graph(kernel)),
            sources={"survey": source},
            store=store,
            kernels=_registry(),
            retain_populations=retain,
            _population_observer=observe,
            _population_observer_detach=False,
        )
    assert "_framed" in {entry.name for entry in refusal.traceback}
    assert any("evicted" in note for note in getattr(refusal.value, "__notes__", ()))

    manifest = run_graph(
        compile_graph(_framing_graph(kernel)),
        sources={"survey": source},
        store=store,
        kernels=_registry(),
    )

    assert not any(receipt.hit for receipt in manifest.nodes.values())
    survey = manifest.populations["survey"].table("person")
    assert survey["age"].tolist() == [10.0, 20.0, 30.0]
    assert survey["second"].tolist() == [20.0, 40.0, 60.0]
    assert survey["third"].tolist() == ["pass", "pass", "pass"]


def _failing_run(
    tmp_path: Path, error: BaseException, *, write_after_first: bool
) -> tuple[tuple[str, ...], Callable[[], RunManifest]]:
    """Run :func:`_graph` with ``third`` after it, whose kernel raises ``error``.

    With ``write_after_first``, a raw write changes ``age`` after ``first``
    ran, so ``second`` computes from the changed memory. Returns the notes on
    the error the run raised, and a function that resumes the run on the same
    store with a ``third`` that succeeds and returns its manifest.
    """

    def third(succeeds: bool) -> _Kernel:
        def compute(context: KernelContext) -> KernelResult:
            if not succeeds:
                raise error
            return _doubled(context)

        return _Kernel("third@1", Capabilities(Determinism.DETERMINISTIC), compute)

    def registry(succeeds: bool) -> KernelRegistry:
        kernels = _registry()
        kernels.register(third(succeeds))
        return kernels

    base = _graph()
    graph = Graph(
        base.country,
        base.sources,
        (
            *base.nodes,
            Node(
                "third",
                "third@1",
                inputs=(Slice("person", ("age",)),),
                outputs=(Owned("person", "third", "float64"),),
                params={"target": "third"},
                population="survey",
            ),
        ),
    )
    source = _source(tmp_path)
    store = ContentStore(tmp_path / "store")

    def observe(observed_id: str, population: Population) -> None:
        if write_after_first and observed_id == "first":
            _add_at_into_age(population)

    expected = NodeRejected if isinstance(error, Exception) else type(error)
    with pytest.raises(expected) as failure:
        run_graph(
            compile_graph(graph),
            sources={"survey": source},
            store=store,
            kernels=registry(succeeds=False),
            _population_observer=observe,
            _population_observer_detach=False,
        )

    def resume() -> RunManifest:
        return run_graph(
            compile_graph(graph),
            sources={"survey": source},
            store=store,
            kernels=registry(succeeds=True),
        )

    return tuple(getattr(failure.value, "__notes__", ())), resume


# Error types, not instances: a run adds its notes to the error it raises, so
# each test builds its own.
_UNRELATED_FAILURES = pytest.mark.parametrize(
    "error_type",
    [RuntimeError, KeyboardInterrupt],
    ids=["kernel_error", "interrupt"],
)


@_UNRELATED_FAILURES
def test_a_run_failing_for_another_reason_after_a_raw_write_leaves_nothing_to_reuse(
    tmp_path: Path, error_type: type[BaseException]
) -> None:
    # The run leaves by an error that is not the shared-column refusal, so it
    # never reaches its end-of-run comparison. The populations it built so far
    # are compared on the way out, and the raw write evicts what it wrote.
    notes, resume = _failing_run(
        tmp_path, error_type("an unrelated failure"), write_after_first=True
    )
    assert any("evicted" in note and "'age'" in note for note in notes)

    manifest = resume()

    assert not any(receipt.hit for receipt in manifest.nodes.values())
    person = manifest.populations["survey"].table("person")
    assert person["age"].tolist() == [10.0, 20.0, 30.0]
    assert person["second"].tolist() == [20.0, 40.0, 60.0]
    assert person["third"].tolist() == [20.0, 40.0, 60.0]


@_UNRELATED_FAILURES
def test_a_run_failing_without_a_raw_write_keeps_its_work_for_a_resumed_run(
    tmp_path: Path, error_type: type[BaseException]
) -> None:
    notes, resume = _failing_run(
        tmp_path, error_type("an unrelated failure"), write_after_first=False
    )
    assert not any("evicted" in note for note in notes)

    manifest = resume()

    hits = {node_id for node_id, receipt in manifest.nodes.items() if receipt.hit}
    assert hits == {"survey", "first", "second"}
    person = manifest.populations["survey"].table("person")
    assert person["third"].tolist() == [20.0, 40.0, 60.0]


def test_a_failed_run_whose_comparison_cannot_finish_leaves_nothing_to_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Whether a raw write changed the memory is then unknown, so the run's
    # writes cannot stay, as when its sources cannot be re-derived.
    def unfinished(frame: Frame) -> None:
        raise MemoryError("no memory left to compare")

    with monkeypatch.context() as patched:
        patched.setattr(Frame, "check_shared_columns", unfinished)
        notes, resume = _failing_run(
            tmp_path, RuntimeError("an unrelated failure"), write_after_first=False
        )
    assert any("evicted" in note and "could not be compared" in note for note in notes)

    manifest = resume()

    assert not any(receipt.hit for receipt in manifest.nodes.values())


@pytest.mark.parametrize(
    "error_type", [KeyboardInterrupt, MemoryError], ids=["interrupt", "memory_error"]
)
def test_a_run_whose_end_of_run_comparison_is_stopped_after_a_raw_write_leaves_nothing_to_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException]
) -> None:
    # Every node has run when the end-of-run comparison starts. If it stops
    # for a reason that is not the refusal, the comparison on the way out must
    # still find the raw write.
    source = _source(tmp_path)
    store = ContentStore(tmp_path / "store")
    original = Frame.check_shared_columns
    error = error_type("the comparison was stopped")
    calls: list[Frame] = []

    def stopped_once(frame: Frame) -> None:
        calls.append(frame)
        if len(calls) == 1:
            raise error
        original(frame)

    def observe(observed_id: str, population: Population) -> None:
        if observed_id == "first":
            _add_at_into_age(population)

    with monkeypatch.context() as patched:
        patched.setattr(Frame, "check_shared_columns", stopped_once)
        with pytest.raises(error_type) as failure:
            run_graph(
                compile_graph(_graph()),
                sources={"survey": source},
                store=store,
                kernels=_registry(),
                _population_observer=observe,
                _population_observer_detach=False,
            )
    assert failure.value is error
    notes = getattr(failure.value, "__notes__", ())
    assert any("evicted" in note and "'age'" in note for note in notes)

    manifest = run_graph(
        compile_graph(_graph()),
        sources={"survey": source},
        store=store,
        kernels=_registry(),
    )

    assert not any(receipt.hit for receipt in manifest.nodes.values())
    person = manifest.populations["survey"].table("person")
    assert person["second"].tolist() == [20.0, 40.0, 60.0]
