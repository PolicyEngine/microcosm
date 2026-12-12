"""Pin the NZ assignment stream even when all three declarations agree."""

import json

import pytest

from microcosm.build.transport import compose
from microcosm.graph.randomness import keyed_uniform


@pytest.mark.parametrize("node_id", ["nz.geo.assign", "nz.geo.derive", "nz.geo.gate"])
def test_nz_geography_stream(node_id: str) -> None:
    """Only assignment draws, but all three kernels check the stream."""
    spec = compose.load_transport_spec("nz")
    nodes = compose.transport_resource(spec, "transport_graph")["nodes"]
    (node,) = (row for row in nodes if row["id"] == node_id)
    params = node["params"]
    stream = compose._param(spec, params["stream"], None)
    definition = json.loads(compose._param(spec, params["definition"], None))

    expected = ("sha256-u53-v1", "nz-joint-geography", 0, 21)
    assert stream == expected
    assert tuple(definition["stream"]) == expected
    # Validate coordinate types without drawing. False and 0.0 both equal 0.
    keyed_uniform(stream=stream, keys=[])
    keyed_uniform(stream=tuple(definition["stream"]), keys=[])
