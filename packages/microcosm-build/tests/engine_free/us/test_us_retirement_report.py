"""Whole-return overlap and publication of fixed-weight retirement totals."""

from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from test_support.microcosm_build.us_county_files import load_tool, population_tables
from test_support.paths import paths_for


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(paths_for("microcosm-build").repository / "tools"))
    return load_tool("report_us_retirement_lines")


def households(n):
    tables = population_tables([1, 1, 2, 1] * n)
    hh = tables["household"]
    hh["household_weight"] = [2, 3, 4, 1] * n
    hh["state_fips"] = [6, 6, 36, 36] * n
    hh["household_support_clone_index"] = [1, 1, 1, 0] * n
    hh["household_support_channel"] = (["puf_tax_detail"] * 3 + ["asec"]) * n
    return tables


def calculate(batch, year):
    from microcosm.data.us_engine_variables import SOI_FILER_VARIABLE

    ids = batch["person"]["person_id"].to_numpy()[::-1]
    units = batch["tax_unit"]["tax_unit_id"].to_numpy()[::-1]
    # Spouses hold the covered line and the account separately.
    old = np.array([0, 2, 10, 0, 4])[(ids - 1) % 5]
    extra = np.array([3, 5, 0, 7, 1])[(ids - 1) % 5]
    return {
        "person_id": ids,
        "tax_unit_id": units,
        SOI_FILER_VARIABLE: np.ones(len(units), dtype=bool),
        "adjusted_gross_income": np.zeros(len(units)),
        "taxable_pension_income": old,
        "pension_income": old,
        "taxable_ira_distributions": old,
        "taxable_401k_distributions": extra,
        "taxable_sep_distributions": extra,
        "taxable_403b_distributions": np.zeros(len(ids)),
        "keogh_distributions": np.zeros(len(ids)),
        "tax_exempt_401k_distributions": np.ones(len(ids)),
        "tax_exempt_403b_distributions": np.zeros(len(ids)),
    }


def specs(tool):
    for line in tool.LINES:
        for mode in ("sum", "indicator_sum"):
            meta = dict(
                source_variable=line,
                agi_lower_bound="-inf",
                agi_upper_bound="inf",
                filing_status="All",
                measure_mode=mode,
            )
            if mode == "indicator_sum":
                meta["state_fips"] = "06"
            yield SimpleNamespace(
                name=line + mode, value=10000, family="irs_soi", metadata=meta
            )


def test_four_households_and_small_groups(tool):
    tables = households(1)
    targets = list(specs(tool))
    rows = defaultdict(lambda: defaultdict(Counter))
    overlap = defaultdict(lambda: defaultdict(Counter))
    tool._accumulate(tables, calculate(tables, 2024), targets, rows, overlap)
    for line in tool.TAXABLE:
        assert rows[line + "sum"]["all"] == dict(records=4, old=50.0000, new=100.0000)
        assert rows[line + "indicator_sum"]["all"] == dict(records=2, old=3, new=5)
        for group, weight, account, base in (
            ("zero_line", 2, 3, 0),
            ("above_line", 3, 5, 2),
            ("covered", 4, 7, 10),
        ):
            assert overlap[line][group] == dict(
                records=1,
                tax_units=weight,
                account_dollars=weight * account,
                line_dollars=weight * base,
            )
    for size in (1, 3, 4):
        result = tool.report(tables, 2024, targets, size, calculate)
        for groups in result["overlap"].values():
            assert set(groups.values()) == {"fewer than 100 records"}
        for row in result["rows"].values():
            assert set(row["estimates"].values()) == {"fewer than 100 records"}


def test_published_totals_are_batch_invariant(tool):
    tables = households(100)
    targets = list(specs(tool))
    result = tool.report(tables, 2024, targets, 400, calculate)
    for size in (1, 3):
        assert tool.report(tables, 2024, targets, size, calculate) == result
    for line in tool.TAXABLE:
        estimates = result["rows"][line + "sum"]["estimates"]
        # Per four households, old = 3*2 + 4*10 + 4 and extra = 6 + 15 + 28 + 1.
        assert estimates["all"] == dict(
            records=400, old=5000.0000, new=10000.0000, old_miss_pct=-50, new_miss_pct=0
        )
        assert estimates["survey"]["new"] == 500.0000
        assert estimates["tax_file"]["new"] == 9500.0000
        assert result["overlap"][line]["covered"]["account_dollars"] == 2800.0000
    # One exempt dollar per person adds 2 + 3 + 2*4 + 1 each time.
    total = result["rows"]["total_pension_incomesum"]["estimates"]
    assert total["all"]["new"] == 11400.0000
    assert tool._publish({"records": 99, "tax_units": 500}) == "fewer than 100 records"


@pytest.mark.parametrize(
    "extra,column",
    [
        ({"itemized_only": "true"}, "tax_unit_itemizes"),
        ({"ledger_filter_eitc_child_count": "1"}, "eitc_child_count"),
        (
            {
                "ledger_domain": "individual_income_tax_returns_with_earned_income_credit"
            },
            "eitc",
        ),
    ],
)
def test_row_filters_reach_the_estimates(tool, extra, column):
    target = next(specs(tool))
    target.metadata.update(extra)

    def filtered(batch, year):
        values = calculate(batch, year)
        # Keep the third of every four households, whose weight is 4.
        keep = ((values["tax_unit_id"] - 1000) // 70) % 4 == 2
        return values | {column: keep.astype(float)}

    result = tool.report(households(100), 2024, [target], 400, filtered)
    estimate = result["rows"][target.name]["estimates"]["all"]
    # 100 households of weight 4 with a line of 10 and 7 more in accounts.
    assert (estimate["records"], estimate["new"]) == (100, 6800.0000)


def test_unknown_filters_and_files_without_roles_are_refused(tool):
    tables = households(1)
    target = next(specs(tool))
    target.metadata["ledger_filter_amount_basis"] = "gross"
    with pytest.raises(ValueError, match="Unsupported IRS filters"):
        tool.report(tables, 2024, [target], 4, calculate)
    del target.metadata["ledger_filter_amount_basis"]
    roles = ["household_support_clone_index", "household_support_channel"]
    tables["household"] = tables["household"].drop(columns=roles)
    with pytest.raises(ValueError, match="Support roles are required"):
        tool.report(tables, 2024, [target], 4, calculate)
