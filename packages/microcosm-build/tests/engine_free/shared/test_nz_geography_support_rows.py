"""Check NZ geography support against committed aggregates, without source replay."""

import json

from microcosm.build.transport import compose
from test_support.paths import paths_for


def _support_node(spec):
    nodes = compose.transport_resource(spec, "transport_graph")["nodes"]
    (support,) = (node for node in nodes if node["id"] == "nz.geo.support")
    return support


def test_nz_geography_support_reads_the_precalibration_surface():
    support = _support_node(compose.load_transport_spec("nz"))
    (edge,) = support["artifact_inputs"]
    assert edge["name"] == "surface"
    assert edge["producer"] == "nz.facts.precal"
    assert edge["artifact"] == "surface"


def _by_area(rows):
    indexed = {row["codes"]["area"]: row for row in rows}
    assert len(indexed) == len(rows), "duplicate support area"
    return indexed


def test_nz_geography_support_rows_match_audit_anchors_and_crosswalk():
    spec = compose.load_transport_spec("nz")
    resources = spec["resources"]
    selection = _support_node(spec)["params"]["definition"]
    assert selection["resource"] == "transport_atomic_geography_support"
    assert selection["encoding"] == "json"
    definition = json.loads(compose._resource_param(spec, selection))
    transport = _by_area(definition["rows"])
    base = _by_area(resources["atomic_geography_support"]["rows"])

    # The joint builder puts unanchored cells in a separate outside_ta_cells list.
    root = paths_for("microcosm-build").repository
    report = root / "docs/nz-joint-geography-report.json"
    cells = json.loads(report.read_text(encoding="utf-8"))["cells"]
    audit = {cell["area"]: cell for cell in cells}
    assert len(audit) == len(cells), "duplicate audit area"
    assert transport.keys() == base.keys() == audit.keys()

    anchors = {}
    for ref in resources["precal_references"]["target_references"]:
        if ref["metadata"].get("precal_use") != "atomic_geography_support":
            continue
        selector = ref["ledger_selector"]
        assert selector["geography_level"] == "local_authority"
        code = selector["geography_id"]
        assert code not in anchors
        anchors[code] = ref["name"]
    assert anchors
    assert anchors.keys() == {f"nz-ta-{cell['ta_code']}" for cell in cells}

    crosswalk = resources["as_area_crosswalk"]["rows"]
    modal = {row["ta_code"]: str(row["modal_area"]) for row in crosswalk}
    assert len(modal) == len(crosswalk), "duplicate crosswalk TA"

    for area, cell in audit.items():
        ta = cell["ta_code"]
        assert ta != "999"
        assert area == f"{ta}|{cell['region_code']}|{cell['as_area']}"
        population_code = f"nz-ta-{ta}"
        for row in (base[area], transport[area]):
            codes = row["codes"]
            assert codes["ta_code"] == ta
            assert codes["region_code"] == cell["region_code"]
            assert codes["as_area"] == str(cell["as_area"])
            assert codes["population_code"] == population_code
            assert row["target"] == anchors[population_code]
        assert transport[area]["population_share"] == base[area]["population_share"]
        assert transport[area]["codes"]["as_area_alt"] == modal[ta]
