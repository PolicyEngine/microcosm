"""Population retention across the transport CLI's passes.

Each pass names the population versions it reads from its manifest, so a pass
frees the rest once their last reader has run, and the prepared population is
dropped before the next pass starts. Retention changes memory only: every
output byte, the graph store included, matches a run that retains everything.
"""

from __future__ import annotations

import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.transport import cli
from microcosm.graph import compile_graph
from microcosm.graph import executor as executor_module
from test_support.microcosm_build.transport_composed import make_composed_fixture


@pytest.fixture(scope="module")
def composed(tmp_path_factory):
    return make_composed_fixture(tmp_path_factory.mktemp("composed"))


def _inventory(root: Path) -> dict:
    return {
        path.relative_to(root): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _execute(composed, graph, out: Path) -> None:
    cli.execute_transport_graph(
        graph,
        composed.registry,
        composed.sources,
        out=out,
        endpoints=composed.endpoints,
        pending_outputs=composed.pending_outputs,
    )


def test_each_pass_keeps_only_the_versions_it_reads(composed, tmp_path, monkeypatch):
    graph = composed.graph(extended=True)
    compiled = compile_graph(graph)
    prepare = next(node for node in graph.nodes if node.kernel == "export.prepare@1")
    prepared_version = compiled.versions[prepare.id]
    passes = []
    manifests = []
    run_graph = cli.run_graph

    def recorded(compiled_pass, **kwargs):
        alive = [manifest() is not None for manifest in manifests]
        manifest = run_graph(compiled_pass, **kwargs)
        passes.append(
            (
                kwargs["retain_populations"],
                set(manifest.populations),
                set(manifest.mass_ledgers),
                set(compiled_pass.versions.values()),
                alive,
            )
        )
        manifests.append(weakref.ref(manifest))
        return manifest

    monkeypatch.setattr(cli, "run_graph", recorded)
    # Reference counting alone must free the prepared manifest.
    gc.disable()
    try:
        _execute(composed, graph, tmp_path / "out")
    finally:
        gc.enable()

    retained = [names for names, *_ in passes]
    checkpoints = 2 + len(composed.endpoints.get("checkpoints", ()))
    terminals = len(composed.endpoints["terminal"])
    assert retained == [
        *([()] * checkpoints),
        (prepared_version,),
        *([()] * terminals),
        None,
    ]
    for names, populations, ledgers, _, _ in passes[:-1]:
        assert populations == set(names)
        assert ledgers <= set(names)
    # The final pass keeps every version: the explorer reads them, and the
    # caller receives that manifest.
    _, populations, _, versions, _ = passes[-1]
    assert populations == versions
    # The pass after the prepare pass starts with the prepared manifest gone.
    prepare_index = checkpoints
    assert passes[prepare_index + 1][4][prepare_index] is False


def test_retention_changes_no_output_byte(composed, tmp_path, monkeypatch):
    graph = composed.graph(extended=True)
    # Run-level fields (start and finish times, wall times) are the only
    # clock reads in a run; pin them so two runs can be compared byte for byte.
    monkeypatch.setattr(executor_module, "_now", lambda: "2026-01-01T00:00:00+00:00")
    monkeypatch.setattr(
        executor_module, "time", SimpleNamespace(perf_counter=lambda: 0.0)
    )
    _execute(composed, graph, tmp_path / "retained")
    run_graph = cli.run_graph

    def keep_everything(compiled_pass, **kwargs):
        kwargs["retain_populations"] = None
        return run_graph(compiled_pass, **kwargs)

    monkeypatch.setattr(cli, "run_graph", keep_everything)
    _execute(composed, graph, tmp_path / "everything")
    retained = _inventory(tmp_path / "retained")
    assert retained
    assert retained == _inventory(tmp_path / "everything")
