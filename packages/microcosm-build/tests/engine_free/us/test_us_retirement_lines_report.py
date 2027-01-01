"""Fixed-weight comparisons on invented returns only."""

from types import SimpleNamespace

import numpy as np
import pytest

from test_support.microcosm_build.us_county_files import load_tool, population_tables
from test_support.paths import paths_for


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(paths_for("microcosm-build").repository / "tools"))
    return load_tool("report_us_retirement_lines")


def _case(tool, repeats=1):
    tables = population_tables([1, 1, 2, 1] * repeats)
    hh = tables["household"]
    hh["household_weight"] = [2, 3, 4, 5] * repeats
    hh["state_fips"] = [6, 36, 6, 36] * repeats
    hh["household_support_clone_index"] = [1, 1, 1, 0] * repeats
    hh["household_support_channel"] = (["puf_tax_detail"] * 3 + ["asec"]) * repeats

    def calculate(batch, year):
        assert year == 2024
        ids = batch["person"]["person_id"].to_numpy()[::-1]
        units = batch["tax_unit"]["tax_unit_id"].to_numpy()[::-1]
        pos = (ids - 1) % 5
        # The spouses in the third household hold different pieces of each line.
        pension = np.array([0, 3, 8, 0, 4])[pos]
        return {
            **{name: np.zeros(len(ids)) for name in tool.PERSON_COLUMNS},
            "person_id": ids,
            "tax_unit_id": units,
            "taxable_pension_income": pension,
            "pension_income": pension,
            "taxable_401k_distributions": np.array([5, 7, 0, 8, 0])[pos],
            "tax_exempt_403b_distributions": np.array([0, 0, 0, 0, 2])[pos],
            "taxable_ira_distributions": np.array([1, 0, 6, 0, 2])[pos],
            "taxable_sep_distributions": np.array([1, 4, 0, 7, 2])[pos],
            tool.variables.SOI_FILER_VARIABLE: np.ones(len(units), bool),
            "adjusted_gross_income": np.zeros(len(units)),
            "tax_unit_itemizes": (units - 1000) % 280 == 140,
        }

    def row(name, source="taxable_pension_income", **extra):
        meta = dict(
            source_variable=source,
            agi_lower_bound="-inf",
            agi_upper_bound="inf",
            filing_status="All",
            measure_mode="sum",
        )
        return SimpleNamespace(name=name, value=100 * repeats, metadata=meta | extra)

    specs = [
        row("5b"),
        row("count", measure_mode="indicator_sum"),
        row("5a", "total_pension_income"),
        row("4b", "ira_distributions"),
        row("ca", state_fips="6"),
        row("itemizers", itemized_only="true"),
    ]
    return tables, specs, calculate


def test_tax_unit_overlap_before_suppression(tool):
    tables, specs, calculate = _case(tool)
    totals = tool._collect(tables, 2024, specs, 1, calculate)
    for size in (3, 4):
        assert tool._collect(tables, 2024, specs, size, calculate) == totals
    rows = totals["rows"]
    # 5b starts at 3*3 + 4*8 + 5*4. Accounts add 2*5 + 3*7 + 4*8.
    assert rows["5b"]["estimates"] == {
        "all": {"records": 4, "old": 61.0000, "new": 124.0000},
        "tax_file": {"records": 3, "old": 41.0000, "new": 104.0000},
        "survey": {"records": 1, "old": 20.0000, "new": 20.0000},
    }
    assert rows["count"]["estimates"]["all"] == {"records": 4, "old": 12, "new": 14}
    assert rows["5a"]["estimates"]["all"]["new"] == 134.0000
    assert rows["4b"]["estimates"]["all"]["new"] == 88.0000
    assert rows["ca"]["estimates"]["all"]["new"] == 74.0000
    assert rows["itemizers"]["estimates"]["all"]["new"] == 64.0000
    for name, expected in {
        "taxable_pension_income": [
            (2, 10.0000, 0.0000),
            (3, 21.0000, 9.0000),
            (4, 32.0000, 32.0000),
        ],
        "ira_distributions": [
            (3, 12.0000, 0.0000),
            (4, 28.0000, 24.0000),
            (2, 2.0000, 2.0000),
        ],
    }.items():
        for key, (count, accounts, line) in zip(
            ("zero_line", "exceeds_line", "covered"), expected, strict=True
        ):
            assert totals["overlap"][name][key] == {
                "records": 1,
                "tax_units": count,
                "account_dollars": accounts,
                "line_dollars": line,
            }


@pytest.mark.parametrize("repeats", [1, 99, 100])
def test_suppress_unweighted_groups_across_batches(tool, repeats):
    tables, specs, calculate = _case(tool, repeats)
    result = tool.report(tables, 2024, specs, 37, calculate)
    assert result == tool.report(tables, 2024, specs, 4 * repeats, calculate)
    rows = result["rows"]
    if repeats < 100:
        for groups in result["overlap"].values():
            assert set(groups.values()) == {"fewer than 100 records"}
        assert rows["5b"]["estimates"]["survey"] == "fewer than 100 records"
        assert rows["itemizers"]["estimates"]["all"] == "fewer than 100 records"
    else:
        assert rows["5b"]["estimates"]["all"] == {
            "old": 6100.0000,
            "new": 12400.0000,
            "old_miss_pct": -39.0000,
            "new_miss_pct": 24.0000,
        }
        assert rows["5b"]["estimates"]["survey"]["new_miss_pct"] == -80.0000
        assert rows["5b"]["estimates"]["tax_file"]["new_miss_pct"] == 4.0000
        assert (
            result["overlap"]["ira_distributions"]["covered"]["account_dollars"]
            == 200.0000
        )
