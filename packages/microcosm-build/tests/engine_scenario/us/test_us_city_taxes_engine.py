"""Hand calculations for single adults and a whole-file comparison."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.us_city_taxes import CITIES, city_inputs
from microcosm.frame.adapters.engine_release import release_engine_simulation
from tools.report_us_city_taxes import CORE, markdown, report


def population(copies=1):
    ids = np.arange(1, 8 * copies + 1)
    tables = {
        key: pd.DataFrame({key + "_id": ids})
        for key in ("household", "tax_unit", "family", "marital_unit", "spm_unit")
    }
    tables["person"] = pd.DataFrame({f"person_{key}_id": ids for key in tables}).assign(
        person_id=ids,
        age=[72, 72, 40, 40, 40, 40, 40, 40] * copies,
        rent=([100.0] * 2 + [0.0] * 6) * copies,
        employment_income_before_lsr=([0.0] * 2 + [50_000.0] * 6) * copies,
    )
    tables["household"] = tables["household"].assign(
        household_weight=10_000.0,
        state_fips=[8, 8, 10, 10, 36, 36, 42, 42] * copies,
        county_fips=[8031, 8005, 10003, 10003, 36119, 36119, 42101, 42045] * copies,
        place_fips=[20000, 4000, 77580, 50800, 84000, 50617, 60000, 13208] * copies,
    )
    return tables


def single_run(tables):
    from policyengine_us import Microsimulation
    from policyengine_us.data import USSingleYearDataset

    sim = Microsimulation(dataset=USSingleYearDataset(**tables), dataset_end_year=2024)
    try:
        return {
            key: np.array(sim.calculate(key, 2024), dtype=float)
            for key in (*CORE, *(c.output for c in CITIES.values()))
        }
    finally:
        release_engine_simulation(sim)


def test_resident_amounts():
    tables = population()
    h, p, _ = city_inputs(tables["household"], tables["person"])
    tables["household"] = tables["household"].join(h)
    tables["person"] = tables["person"].join(p)
    amounts = single_run(tables)
    # Rent paid caps the rebate below even the $372 minimum.
    # NY single, $50,000 less $8,000 standard deduction, no credits.
    ny = 8500 * 0.04 + 3200 * 0.045 + 2200 * 0.0525 + 28100 * 0.055
    for city, row, amount in (
        ("Denver", 0, 100),
        ("Wilmington", 2, 50_000 * 0.0125),
        ("Yonkers", 4, ny * 0.1675),
        ("Philadelphia", 6, 50_000 * 0.0375),
    ):
        expected = np.zeros(8)
        expected[row] = amount
        assert amounts[CITIES[city].output] == pytest.approx(expected)


def test_report_matches_single_runs(tmp_path):
    tables = population(10)
    path = tmp_path / "sample.h5"
    with pd.HDFStore(path, "w") as store:
        for key, table in tables.items():
            store.put(key, table)
    digest = hashlib.sha256(path.read_bytes()).digest()
    result = report(path, batch=40)
    assert hashlib.sha256(path.read_bytes()).digest() == digest
    assert "Resident estimates only" in markdown(result)
    assert "household_id" not in json.dumps(result)
    assert result["cities"]["Philadelphia"]["taxable_wages"] == {
        "before": 0,
        "after": 10 * 10_000 * 50_000,
    }
    assert result["states"]["CO"]["co_denver_property_tax_relief"] == {
        "before": 0,
        "after": 10 * 10_000 * 100,
    }
    before = single_run(tables)
    index = np.arange(80) % 8
    tables["household"] = tables["household"].assign(
        in_denver=index == 0, in_wilmington=index == 2, in_yonkers=index == 4
    )
    tables["person"] = tables["person"].assign(
        pa_philadelphia_wage_tax_resident=index == 6,
        pa_philadelphia_wage_tax_taxable_wages=np.where(index == 6, 50_000.0, 0.0),
    )
    after = single_run(tables)
    for name, city in CITIES.items():
        state = tables["household"].state_fips == city.fips
        assert result["cities"][name]["homes"] == 100_000
        for label, run in (("before", before), ("after", after)):
            for key in CORE:
                expected = round(run[key][state].sum() * 10_000, -6)
                assert result["states"][city.state][key][label] == expected
            tax = round(run[city.output][state].sum() * 10_000, -6)
            assert result["cities"][name][city.output][label] == tax


def test_cli_withholds_small_groups_and_incomplete_places(tmp_path, monkeypatch):
    from tools import report_us_city_taxes as tool

    tables = population()
    tables["household"].loc[7, "place_fips"] = np.nan
    path = tmp_path / "small.h5"
    with pd.HDFStore(path, "w") as store:
        for key, table in tables.items():
            store.put(key, table, format="table")
    output = tmp_path / "result.json"
    page = tmp_path / "result.md"

    def inspect_batch(tables, year):
        assert year == 2024
        assert "in_yonkers" not in tables["household"]
        assert "in_wilmington" not in tables["household"]
        return {c.output: np.zeros(len(tables["household"])) for c in CITIES.values()}

    monkeypatch.setattr(tool, "_score", inspect_batch)
    monkeypatch.setattr(
        "sys.argv",
        [
            "report_us_city_taxes.py",
            str(path),
            "--json-out",
            str(output),
            "--markdown-out",
            str(page),
            "--batch",
            "4",
        ],
    )
    tool.main()
    data = json.loads(output.read_text())
    assert set(data["states"].values()) == {"suppressed"}
    assert data["cities"]["Denver"] == data["cities"]["Philadelphia"] == "suppressed"
    assert data["unavailable"]["in_yonkers"] == {
        "homes": "suppressed",
        "missing": "place_fips",
    }
    assert "place_fips" in page.read_text()
    assert "household_id" not in page.read_text()
