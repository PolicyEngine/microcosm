"""Check internal consistency of the committed NZ aggregates without source replay."""

import json
import math
from collections import defaultdict

import pytest

from microcosm.build.transport import compose
from test_support.paths import paths_for


def test_nz_support_shares_match_audited_cell_populations() -> None:
    root = paths_for("microcosm-build").repository
    report = root / "docs/nz-joint-geography-report.json"
    audit = json.loads(report.read_text(encoding="utf-8"))
    cells = {cell["area"]: cell for cell in audit["cells"]}
    assert cells
    assert len(cells) == len(audit["cells"]) == audit["atomic_cell_count"]

    # Only anchored Census cells contribute, including cells with zero population.
    totals = defaultdict(int)
    for cell in cells.values():
        population = cell["population"]
        assert type(population) is int and population >= 0
        totals[cell["ta_code"]] += population

    reported = {row["ta_code"]: row["population"] for row in audit["ta_totals"]}
    assert len(reported) == len(audit["ta_totals"])
    assert all(total > 0 for total in totals.values())
    assert totals == reported
    assert sum(totals.values()) == audit["anchored_census_population"]

    resources = compose.load_transport_spec("nz")["resources"]
    for name in ("atomic_geography_support", "transport_atomic_geography_support"):
        rows = resources[name]["rows"]
        shares = {row["codes"]["area"]: row["population_share"] for row in rows}
        assert len(shares) == len(rows), name
        assert shares.keys() == cells.keys(), name
        for area, cell in cells.items():
            expected = cell["population"] / totals[cell["ta_code"]]
            share = shares[area]
            assert math.isfinite(share), (name, area)
            assert share == pytest.approx(expected, rel=0, abs=1e-15), (name, area)
