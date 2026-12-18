"""Population retention across the transport CLI's passes.

Each pass names the population versions the CLI may read from its manifest,
so a pass frees the rest once their last reader has run, and the prepared population is
dropped before the next pass starts. With the run clock pinned, every output
byte, the graph store included, matches a run that retains everything.
"""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.transport import cli
from microcosm.build.transport import compose as compose_module
from microcosm.build.transport.compose import compose_transport_graph
from microcosm.graph import compile_graph
from microcosm.graph import executor as executor_module
from test_support.microcosm_build.transport_composed import (
    make_composed_fixture,
    toy_extension,
)


@pytest.fixture(scope="module")
def composed(tmp_path_factory):
    return make_composed_fixture(tmp_path_factory.mktemp("composed"))


@pytest.fixture(scope="module")
def extended(composed):
    """The graph with two extension checkpoints, and its endpoints."""
    extension = compose_module.TransportExtension(
        toy_extension,
        checkpoints=("nz.test.scn.rules", "nz.test.validate.compare"),
    )
    graph = compose_transport_graph(
        composed.spec, replace(composed.config, extensions=(extension,))
    )
    endpoints = compose_module.transport_endpoints(
        composed.spec, extensions=(extension,)
    )
    return SimpleNamespace(graph=graph, endpoints=endpoints)


class _Recorder:
    """Wraps ``run_graph`` and records what each pass keeps.

    For each pass it records the retention it was asked for, the versions and
    mass ledgers its manifest attaches, and its compiled versions. It holds
    weak references to the tables of every population a pass attaches, and at
    the start of each pass records whether each earlier pass's tables are
    still alive, so it never keeps a population alive itself.
    """

    def __init__(self, run_graph) -> None:
        self.run_graph = run_graph
        self.passes: list[SimpleNamespace] = []
        self.tables: list[list[weakref.ref]] = []

    def __call__(self, compiled_pass, **kwargs):
        alive = [any(table() is not None for table in tables) for tables in self.tables]
        manifest = self.run_graph(compiled_pass, **kwargs)
        self.passes.append(
            SimpleNamespace(
                retained=kwargs["retain_populations"],
                populations=set(manifest.populations),
                ledgers=set(manifest.mass_ledgers),
                versions=set(compiled_pass.versions.values()),
                alive=alive,
            )
        )
        self.tables.append(
            [
                weakref.ref(view.entity(entity))
                for view in manifest.populations.values()
                for entity in view.entities
            ]
        )
        return manifest


def _execute(composed, extended, out: Path, **options):
    return cli.execute_transport_graph(
        extended.graph,
        composed.registry,
        composed.sources,
        out=out,
        endpoints=extended.endpoints,
        pending_outputs=composed.pending_outputs,
        **options,
    )


def _inventory(root: Path) -> dict:
    return {
        path.relative_to(root): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_each_pass_keeps_only_the_versions_it_reads(
    composed, extended, tmp_path, monkeypatch
):
    prepare = next(
        node for node in extended.graph.nodes if node.kernel == "export.prepare@1"
    )
    prepared_version = compile_graph(extended.graph).versions[prepare.id]
    checkpoints = 2 + len(extended.endpoints["checkpoints"])
    terminals = len(extended.endpoints["terminal"])
    assert checkpoints == 4
    out = tmp_path / "out"
    cold = _Recorder(cli.run_graph)
    monkeypatch.setattr(cli, "run_graph", cold)
    # Reference counting alone must free the prepared population.
    enabled = gc.isenabled()
    gc.disable()
    try:
        _execute(composed, extended, out)
    finally:
        if enabled:
            gc.enable()

    assert [step.retained for step in cold.passes] == [
        *([()] * checkpoints),
        (prepared_version,),
        *([()] * terminals),
        None,
    ]
    for step in cold.passes[:-1]:
        assert step.populations == set(step.retained)
        assert step.ledgers <= set(step.retained)
    # The final pass keeps every version: the explorer reads them, and the
    # caller receives that manifest.
    assert cold.passes[-1].populations == cold.passes[-1].versions
    # The pass after the prepare pass starts with the prepared tables gone.
    assert cold.tables[checkpoints]
    assert cold.passes[checkpoints + 1].alive[checkpoints] is False

    # Under --resume require the skeleton H5 is only validated, so the prepare
    # pass keeps no population either.
    warm = _Recorder(cold.run_graph)
    monkeypatch.setattr(cli, "run_graph", warm)
    _execute(composed, extended, out, resume="require")
    assert [step.retained for step in warm.passes] == [
        *([()] * (checkpoints + 1 + terminals)),
        None,
    ]
    for step in warm.passes[:-1]:
        assert step.populations == set()


def test_retention_changes_no_output_byte(composed, extended, tmp_path, monkeypatch):
    # Run-level fields (start and finish times, wall times) are the only
    # clock reads in a run; pin them so two runs can be compared byte for byte.
    monkeypatch.setattr(executor_module, "_now", lambda: "2026-01-01T00:00:00+00:00")
    monkeypatch.setattr(
        executor_module, "time", SimpleNamespace(perf_counter=lambda: 0.0)
    )
    _execute(composed, extended, tmp_path / "retained")
    run_graph = cli.run_graph

    def keep_everything(compiled_pass, **kwargs):
        kwargs["retain_populations"] = None
        return run_graph(compiled_pass, **kwargs)

    monkeypatch.setattr(cli, "run_graph", keep_everything)
    _execute(composed, extended, tmp_path / "everything")
    retained = _inventory(tmp_path / "retained")
    assert {"checkpoint-extension-0.json", "checkpoint-extension-1.json"} <= {
        path.as_posix() for path in retained
    }
    assert retained == _inventory(tmp_path / "everything")
