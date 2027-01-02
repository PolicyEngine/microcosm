#!/usr/bin/env python3
"""Time the graph library on a synthetic population.

Each case builds the same invented population: 1,000,000 people in 500,000
households, with 75 float64, 20 int64 and 5 bool person columns drawn from
``numpy.random.default_rng(0)``, and the frame's default strata. The graph has
one CREATE step that builds that population and five steps that each read ten
float and four integer columns and write the sum of the first two.

Cases:

- ``steps`` runs the graph twice into one new store in a temporary folder. For
  each run it prints the wall time of ``run_graph``, the time spent inside the
  steps' own ``run``, the difference between the two, and one SHA-256 over
  every stored object's key and payload table.
- ``context`` projects the first step's input with ``_project_context``
  (1,000,000 people, its 14 input columns, the two structural ones and the
  strata) and prints the median time of ``_context_digest``, the hash the
  executor compares before and after each step's ``run``.
- ``store`` stores the CREATE step's result with ``_write_node``, as a
  step that changes rows is stored (a column object for each column, then
  the frame), and loads it back as its cache hit does, with
  ``_load_cached_result``. It does both ``--repeats`` times into a new store
  and prints the median time of each, the store's bytes on disk against the
  population's bytes in memory, and the SHA-256 over every stored object's key
  and payload table.
- ``text`` times two text columns of ``--persons`` values each: a column of
  the graph's ``string`` dtype token (python storage, ``pd.NA``) holding
  40,000 distinct labels, 5% of them missing, and the frame's strata, an
  object column of ``str`` values. For each it prints the median time of
  storing it with the content store's ``_write_series`` and loading it with
  ``_read_series``, for the string column also of ``storage_equal`` on two
  equal copies, and a SHA-256 over the stored files' names and bytes. Since
  microcosm#2456 those two functions write each file through a writer that
  hashes it and forces it to disk, and read it through a reader that hashes
  it, so the times include that work; on a ``main`` from before then they
  write and read a folder's files without it.

To compare a branch with ``main``, run this same file under each checkout's
environment, one after the other on a quiet machine:

    cd <main worktree> && uv run python <branch>/tools/benchmark_graph_library.py context
    cd <branch> && uv run python tools/benchmark_graph_library.py context

It calls only functions that ``main`` also has, and writes only to its
temporary folder, which it deletes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.graph import (
    Capabilities,
    ContentStore,
    Determinism,
    Graph,
    KernelBase,
    KernelContext,
    KernelRegistry,
    KernelResult,
    Node,
    Owned,
    Slice,
    SourceRef,
    StructuralDelta,
    compile_graph,
    run_graph,
)
from microcosm.graph import executor as graph_executor
from microcosm.graph import store as graph_store
from microcosm.graph.population import Population, dtype_for_token, storage_equal

PERSONS = 1_000_000
FLOAT_COLUMNS = 75
INT_COLUMNS = 20
BOOL_COLUMNS = 5
STEPS = 5
FLOATS_PER_STEP = 10
INTS_PER_STEP = 4
SCHEMA = EntitySchema(person_entity="person", group_entities=("household",))
STRUCTURAL_COLUMNS = frozenset({"person_id", "person_household_id", "household_id"})


def build_frame(persons: int) -> Frame:
    """The invented population: every value comes from ``default_rng(0)``."""

    generator = np.random.default_rng(0)
    households = persons // 2
    person: dict[str, np.ndarray] = {
        "person_id": np.arange(persons, dtype=np.int64),
        "person_household_id": np.arange(persons, dtype=np.int64) // 2,
    }
    for index in range(FLOAT_COLUMNS):
        person[f"f{index}"] = generator.random(persons)
    for index in range(INT_COLUMNS):
        person[f"i{index}"] = generator.integers(0, 100_000, persons)
    for index in range(BOOL_COLUMNS):
        person[f"b{index}"] = generator.random(persons) < 0.5
    household = {
        "household_id": np.arange(households, dtype=np.int64),
        "h_value": generator.random(households),
    }
    return Frame(
        {"person": pd.DataFrame(person), "household": pd.DataFrame(household)},
        SCHEMA,
        {"household": Weights(np.ones(households), WeightKind.DESIGN)},
    )


class CreatePopulation(KernelBase):
    """Builds the invented population."""

    ref = "benchmark.create@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC, structural=StructuralDelta.CREATE
    )

    def __init__(self, persons: int) -> None:
        self.persons = persons
        self.seconds = 0.0

    def run(self, context: KernelContext) -> KernelResult:
        started = time.perf_counter()
        try:
            return KernelResult(frame=build_frame(self.persons))
        finally:
            self.seconds += time.perf_counter() - started


class SumTwoColumns(KernelBase):
    """Adds its first two input columns: deliberately little work."""

    ref = "benchmark.sum@1"
    capabilities = Capabilities(Determinism.DETERMINISTIC)

    def __init__(self) -> None:
        self.seconds = 0.0

    def run(self, context: KernelContext) -> KernelResult:
        started = time.perf_counter()
        try:
            person = context.tables["person"]
            first, second = context.node.inputs[0].columns[:2]
            total = person[first].to_numpy() + person[second].to_numpy()
            ids = pd.Index(person["person_id"].to_numpy(copy=True), name="person_id")
            output = context.node.outputs[0]
            return KernelResult(
                columns=MappingProxyType(
                    {
                        (output.entity, output.column): pd.Series(
                            total, index=ids, dtype="float64"
                        )
                    }
                )
            )
        finally:
            self.seconds += time.perf_counter() - started


def step_nodes() -> tuple[Node, ...]:
    """The five steps; step ``n`` reads floats ``10n`` to ``10n + 9``."""

    nodes = []
    for step in range(STEPS):
        floats = [
            f"f{index}"
            for index in range(step * FLOATS_PER_STEP, (step + 1) * FLOATS_PER_STEP)
        ]
        ints = [
            f"i{index}"
            for index in range(step * INTS_PER_STEP, (step + 1) * INTS_PER_STEP)
        ]
        nodes.append(
            Node(
                id=f"step{step}",
                kernel=SumTwoColumns.ref,
                inputs=(Slice("person", tuple(floats + ints)),),
                outputs=(Owned("person", f"out{step}", "float64"),),
                population="create",
            )
        )
    return tuple(nodes)


def create_node() -> Node:
    sample = build_frame(10)
    outputs = tuple(
        Owned(entity, column, str(sample.table(entity)[column].dtype))
        for entity in sample.entities
        for column in sample.table(entity).columns
        if column not in STRUCTURAL_COLUMNS
    )
    return Node(
        id="create",
        kernel=CreatePopulation.ref,
        outputs=outputs,
        structural=StructuralDelta.CREATE,
        sources=("seed",),
    )


def payload_tables_sha256(store_root: Path) -> str:
    """One SHA-256 over each stored object's key and payload table."""

    digest = hashlib.sha256()
    for meta_path in sorted((store_root / "objects").glob("*/*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        entry = [meta["key"], meta["payloads"]]
        digest.update(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def steps_case(persons: int, repeats: int) -> None:
    del repeats  # each run is reported on its own
    create = CreatePopulation(persons)
    step = SumTwoColumns()
    kernels = KernelRegistry()
    kernels.register(create)
    kernels.register(step)
    graph = Graph(
        "benchmark",
        (SourceRef("seed", "raw-bytes-v1"),),
        (create_node(), *step_nodes()),
    )
    compiled = compile_graph(graph)
    with tempfile.TemporaryDirectory(prefix="benchmark-graph-library-") as folder:
        root = Path(folder)
        seed = root / "seed.bin"
        seed.write_bytes(b"seed")
        store_root = root / "store"
        for run, label in enumerate(
            ("every step computes", "every step is read from the store"), start=1
        ):
            create.seconds = step.seconds = 0.0
            started = time.perf_counter()
            run_graph(
                compiled,
                sources={"seed": seed},
                store=ContentStore(store_root),
                kernels=kernels,
                resume="auto",
                retain_populations=(),
            )
            wall = time.perf_counter() - started
            inside = create.seconds + step.seconds
            print(
                f"steps run {run} ({label}): run_graph {wall:.2f} s, "
                f"inside the steps' run {inside:.2f} s, "
                f"around the steps {wall - inside:.2f} s"
            )
            print(
                f"steps run {run} payload tables sha256 "
                f"{payload_tables_sha256(store_root)}"
            )


def context_case(persons: int, repeats: int) -> None:
    population = Population.from_frame(build_frame(persons), "create")
    first_step = step_nodes()[0]
    context = graph_executor._project_context(
        first_step,
        population,
        key=hashlib.sha256(b"benchmark_graph_library context").hexdigest(),
        sources={},
        tolerances={},
        numerics={},
    )
    person = context.tables["person"]
    print(
        f"context: {first_step.id}'s input, {len(person):,} people, "
        f"{len(person.columns)} person columns, strata of dtype {context.strata.dtype}"
    )
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        graph_executor._context_digest(context)
        timings.append(time.perf_counter() - started)
    print(
        f"context: _context_digest median {statistics.median(timings):.3f} s "
        f"over {repeats} runs (each: {', '.join(f'{t:.3f}' for t in timings)})"
    )


def store_case(persons: int, repeats: int) -> None:
    frame = build_frame(persons)
    node = create_node()
    population = Population.from_frame(frame, node.id)
    frame_bytes = sum(
        int(frame.table(entity).memory_usage(deep=True).sum())
        for entity in frame.entities
    )
    columns = sum(len(frame.table(entity).columns) for entity in frame.entities)
    print(
        f"store: the create step's result, {persons:,} people, {columns} columns, "
        f"{frame_bytes / 2**30:.3f} GiB in memory"
    )
    key = hashlib.sha256(b"benchmark_graph_library store").hexdigest()
    implementation = hashlib.sha256(CreatePopulation.ref.encode()).hexdigest()
    store_timings: list[float] = []
    load_timings: list[float] = []
    with tempfile.TemporaryDirectory(prefix="benchmark-graph-library-") as folder:
        store_root = Path(folder) / "store"
        for _ in range(repeats):
            started = time.perf_counter()
            _artifacts, record = graph_executor._write_node(
                ContentStore(store_root),
                node,
                key=key,
                kernel_impl_hash=implementation,
                capabilities=CreatePopulation.capabilities,
                result=KernelResult(frame=frame),
                population=population,
                receipt={"rows": persons},
                opaque_artifacts={},
                verify_existing=True,
            )
            store_timings.append(time.perf_counter() - started)
            started = time.perf_counter()
            graph_executor._load_cached_result(
                ContentStore(store_root), node, None, record
            )
            load_timings.append(time.perf_counter() - started)
            stored_bytes = sum(
                path.stat().st_size for path in store_root.rglob("*") if path.is_file()
            )
            tables_sha256 = payload_tables_sha256(store_root)
            shutil.rmtree(store_root)
    for label, timings in (
        ("storing", store_timings),
        ("loading as a cache hit", load_timings),
    ):
        print(
            f"store: {label} median {statistics.median(timings):.3f} s over "
            f"{repeats} runs (each: {', '.join(f'{t:.3f}' for t in timings)})"
        )
    print(
        f"store: {stored_bytes / 2**30:.3f} GiB on disk, "
        f"{stored_bytes / frame_bytes:.2f} times the population in memory"
    )
    print(f"store: payload tables sha256 {tables_sha256}")


def text_columns(persons: int) -> dict[str, pd.Series]:
    """The ``text`` case's two columns, with ``persons`` values each.

    The string column's labels come from ``default_rng(0)``. The strata are
    those of a frame of ``persons`` people with no other column.
    """

    generator = np.random.default_rng(0)
    labels = np.char.add(
        "E0", generator.integers(0, 40_000, persons).astype(str)
    ).astype(object)
    labels[generator.random(persons) < 0.05] = None
    households = persons // 2
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(persons, dtype=np.int64),
                    "person_household_id": np.arange(persons, dtype=np.int64) // 2,
                }
            ),
            "household": pd.DataFrame(
                {"household_id": np.arange(households, dtype=np.int64)}
            ),
        },
        SCHEMA,
        {"household": Weights(np.ones(households), WeightKind.DESIGN)},
    )
    return {
        "string": pd.Series(labels, dtype=dtype_for_token("string")),
        "strata": frame.strata,
    }


def median_seconds(function: Callable[[], object], repeats: int) -> float:
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        timings.append(time.perf_counter() - started)
    return statistics.median(timings)


def stored_files_sha256(root: Path) -> str:
    """One SHA-256 over the names and bytes of the files under ``root``."""

    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_text_column(folder: Path, series: pd.Series) -> tuple[dict, object]:
    """Write ``series``'s files into ``folder`` with the store's column writer.

    Returns the series' specification and what ``read_text_column`` needs to
    read the files back: the payload table of the files' SHA-256 and sizes,
    or ``None`` from a store that takes a folder (before microcosm#2456).
    """

    if not hasattr(graph_store, "_StagedPayloads"):
        return graph_store._write_series(folder, series), None
    writer = graph_store._StagedPayloads(folder)
    spec = graph_store._write_series(writer, "", series)
    return spec, writer.table()


def read_text_column(
    folder: Path, spec: dict, table: object, *, label: str
) -> pd.Series:
    """Read the series ``write_text_column`` wrote into ``folder``."""

    if table is None:
        return graph_store._read_series(folder, spec, label=label)
    reader = graph_store._RecordedPayloads(folder, {"payloads": table})
    return graph_store._read_series(reader, "", spec, label=label)


def text_case(persons: int, repeats: int) -> None:
    with tempfile.TemporaryDirectory(prefix="benchmark-graph-library-") as folder:
        root = Path(folder)
        for name, series in text_columns(persons).items():
            store_timings = []
            for run in range(repeats):
                target = root / f"{name}-{run}"
                target.mkdir()
                started = time.perf_counter()
                write_text_column(target, series)
                store_timings.append(time.perf_counter() - started)
                shutil.rmtree(target)
            stored = root / name
            stored.mkdir()
            spec, table = write_text_column(stored, series)
            loaded = read_text_column(stored, spec, table, label=name)
            if not storage_equal(loaded, series):
                raise AssertionError(f"The stored {name} column read back differs.")
            load = median_seconds(
                lambda stored=stored, spec=spec, table=table, name=name: (
                    read_text_column(stored, spec, table, label=name)
                ),
                repeats,
            )
            report = (
                f"text: {name} ({series.dtype}), {len(series):,} values: "
                f"store median {statistics.median(store_timings):.3f} s, "
                f"load median {load:.3f} s"
            )
            if name == "string":
                equal = series.copy(deep=True)
                compare = median_seconds(
                    lambda series=series, equal=equal: storage_equal(series, equal),
                    repeats,
                )
                report += f", storage_equal median {compare:.3f} s"
            print(f"{report}, over {repeats} runs")
            print(f"text: {name} stored files sha256 {stored_files_sha256(stored)}")
            shutil.rmtree(stored)


CASES: dict[str, Callable[[int, int], None]] = {
    "steps": steps_case,
    "context": context_case,
    "store": store_case,
    "text": text_case,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument(
        "--persons",
        type=int,
        default=PERSONS,
        help="people in the invented population (default %(default)s)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="timed runs whose median a timing case prints (default %(default)s)",
    )
    arguments = parser.parse_args(argv)
    if arguments.persons < 2 or arguments.repeats < 1:
        parser.error("--persons must be at least 2 and --repeats at least 1.")
    print(f"graph library: {graph_executor.__file__}")
    print(
        f"python {platform.python_version()}, numpy {np.__version__}, "
        f"pandas {pd.__version__}, {platform.machine()}"
    )
    CASES[arguments.case](arguments.persons, arguments.repeats)


if __name__ == "__main__":
    main()
