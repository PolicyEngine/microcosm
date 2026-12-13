"""Check the resource selections in the packaged NZ geography graph."""

import json
from hashlib import sha256
from importlib.resources import files

import pytest

from microcosm.build.reference_profiles import REFERENCE_DOCUMENT_KEYS
from microcosm.build.transport import compose


@pytest.mark.parametrize(
    "node_id, parameter, resource",
    [
        ("nz.geo.support", "definition", "transport_atomic_geography_support"),
        ("nz.facts.precal", "references", "precal_references"),
        ("nz.create", "unit_rule", "benefit_unit_rule"),
    ],
)
def test_nz_geography_resource_binding(node_id, parameter, resource):
    """Each node reads the intended JSON view and hashes the entire file."""
    spec = compose.load_transport_spec("nz")
    nodes = compose.transport_graph_document(spec)["nodes"]
    (node,) = (row for row in nodes if row["id"] == node_id)
    selection = node["params"][parameter]
    digest = node["params"][f"{parameter}_sha256"]
    for selector, encoding in ((selection, "json"), (digest, "sha256")):
        assert isinstance(selector, dict)
        assert selector["resource"].removesuffix(".json") == resource
        assert not selector.get("path")
        assert selector["encoding"] == encoding

    payload = files("microcosm.build").joinpath("nz", f"{resource}.json").read_bytes()
    expected = json.loads(payload)
    if parameter == "references":
        # The kernel sees a subset of the file whose bytes the digest covers.
        expected = {k: v for k, v in expected.items() if k in REFERENCE_DOCUMENT_KEYS}
    assert json.loads(compose._param(spec, selection, None)) == expected
    assert compose._param(spec, digest, None) == sha256(payload).hexdigest()
