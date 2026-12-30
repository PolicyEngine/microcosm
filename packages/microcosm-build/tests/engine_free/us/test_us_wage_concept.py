"""Fixed-weight report on invented returns."""

from types import SimpleNamespace

import numpy as np

from test_support.microcosm_build.us_county_files import load_tool, population_tables
from test_support.paths import paths_for


def test_fixed_weights_split_whole_returns_and_cap_each_worker(monkeypatch):
    monkeypatch.syspath_prepend(str(paths_for("microcosm-build").repository / "tools"))
    tool = load_tool("report_us_wage_concept")
    tables = population_tables([2, 1, 1], household_order=[1, 0, 2])
    hh = tables["household"]
    hh["household_weight"] = [3, 2, 1]
    hh["state_fips"] = [36, 6, 6]
    hh["household_support_clone_index"] = [1, 0, 0]
    hh["household_support_channel"] = ["puf_tax_detail", "asec", "asec"]
    kind = "traditional_401k_contributions"

    def calculate(batch, year):
        assert year == 2024
        ids = batch["person"]["person_id"].to_numpy()[::-1]
        units = batch["tax_unit"]["tax_unit_id"].to_numpy()[::-1]
        gross = np.array([60_000, 10_000, 500, 2_000])[ids - 1]
        deductions = np.array([5_000, 0, 600, 0])[ids - 1]
        return {
            "person_id": ids,
            "tax_unit_id": units,
            "employment_income": gross,
            "irs_employment_income": np.maximum(0, gross - deductions),
            "employment_income_before_lsr": gross,
            kind: deductions,
            tool.variables.SOI_FILER_VARIABLE: units != 1140,
            "adjusted_gross_income": np.where(units == 1000, 65_000, 0),
        }, [kind]

    def row(name, target, family="irs_soi", **extra):
        meta = dict(
            agi_lower_bound="-inf",
            agi_upper_bound="inf",
            filing_status="All",
            measure_mode="sum",
        )
        return SimpleNamespace(
            name=name, value=target, family=family, metadata=meta | extra
        )

    specs = [
        row("amount", 100_000),
        row("returns", 5, measure_mode="indicator_sum"),
        row("ny", 0, state_fips="36"),
        row("below", 1, agi_upper_bound="65000"),
        row("cbo", 1, "cbo"),
        row("bea", 1, "bea"),
    ]
    result = tool.report(tables, 2024, specs, 1, calculate)
    assert result == tool.report(tables, 2024, specs, 3, calculate)
    rows = result["rows"]
    # Two copies of a two-earner return plus three of a fully deferred one.
    assert rows["amount"]["estimates"] == {
        "all": {"old": 141_500.0000, "new": 130_000.0000},
        "survey": {"old": 140_000.0000, "new": 130_000.0000},
        "tax_file": {"old": 1_500.0000, "new": 0.0000},
    }
    assert rows["amount"]["old_miss_pct"] == 41.5000
    assert rows["amount"]["new_miss_pct"] == 30.0000
    assert rows["returns"]["estimates"]["all"] == {"old": 5, "new": 2}
    assert rows["ny"]["old_miss_pct"] is None
    assert rows["ny"]["estimates"] == rows["below"]["estimates"]
    assert rows["ny"]["estimates"]["all"]["old"] == 1_500.0000
    # The nonfiler adds 2,000 to CBO and BEA.
    assert rows["cbo"]["estimates"]["all"]["new"] == 132_000.0000
    assert rows["bea"]["estimates"]["all"]["new"] == 143_500.0000
    assert result["totals"]["all"] == {
        kind: 11_800.0000,
        "payroll_7000": 31_500.0000,
        "payroll_43000": 109_500.0000,
    }
    assert result["totals"]["tax_file"][kind] == 1_800.0000
    del hh["household_support_clone_index"]
    del hh["household_support_channel"]
    assert set(tool.report(tables, 2024, specs, 2, calculate)["totals"]) == {"all"}


def test_report_compiles_local_facts_at_file_year(monkeypatch, tmp_path):
    from test_support.microcosm_build.us_fiscal_targets import (
        _bea_national_fact,
        _cbo_income_source_projection_fact,
        _dynamic_ledger_fact,
        packaged_reference_facts,
    )

    monkeypatch.syspath_prepend(str(paths_for("microcosm-build").repository / "tools"))
    tool = load_tool("report_us_wage_concept")
    facts = [
        *packaged_reference_facts(),
        _cbo_income_source_projection_fact(2024, "wages_and_salaries", value=100),
        _bea_national_fact(
            record_set_concept="total_wages_salaries",
            measure_id="wages_salaries_amount",
            groupby_value_id="a034rc",
            value=200,
        ),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2024.table_1_4.all.wages_salaries_amount",
            source_name="irs_soi",
            source_concept="form_1040_line_1z",
            measure_id="wages_salaries_amount",
            value=300,
            period_value=2024,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2024.table_1_4",
            groupby_dimension="us:statutes/26/62#adjusted_gross_income",
            groupby_value_id="all",
        ),
    ]

    def load(path):
        assert path == tmp_path / "facts"
        return SimpleNamespace(facts=facts)

    monkeypatch.setattr(tool.release, "load_ledger_consumer_artifact", load)
    specs = tool.wage_targets(tmp_path / "facts", 2024)
    assert {s.family: s.value for s in specs} == {
        "cbo": 100.0000,
        "bea": 200.0000,
        "irs_soi": 300.0000,
    }
