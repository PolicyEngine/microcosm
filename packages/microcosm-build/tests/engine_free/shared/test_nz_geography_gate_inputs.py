from microcosm.build.transport import compose


def test_nz_geography_household_inputs() -> None:
    """Check the household columns each node requests from the packaged graph."""
    spec = compose.load_transport_spec("nz")
    graph = compose.transport_resource(spec, "transport_graph")
    nodes = {node["id"]: node for node in graph["nodes"]}

    # The assignment test supplies a full table, which can hide a missing input.
    assigned = {"nz_atomic_area", "nz_area_system", "nz_area_basis"}
    derived = {"ta_code", "household_region_code", "as_area", "as_area_alt"}
    for node_id, kernel, required in (
        ("nz.geo.derive", "geography.derive@1", assigned),
        ("nz.geo.gate", "geography.gate@1", assigned | derived),
    ):
        node = nodes[node_id]
        assert node["population"] == "nz.open"
        assert node["kernel"] == kernel
        household_inputs = {
            column
            for item in node["inputs"]
            if item["entity"] == "household"
            for column in item["columns"]
        }
        missing = required - household_inputs
        assert not missing, f"{node_id} lacks household inputs {sorted(missing)}"
