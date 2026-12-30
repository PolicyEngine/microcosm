"""Synthetic aligned person and tax-unit scores."""

from types import SimpleNamespace

import pandas as pd
import pytest

from tools import validate_us_ira_participation as ira


def scores():
    def result(values, weights):
        return SimpleNamespace(values=values, weights=weights)

    people = [2, 2, 3, 4]
    units = [2, 3, 4]
    return {
        "traditional_ira_contributions": result([1000, 500, 0, 250], people),
        "roth_ira_contributions": result([100, 0, 200, 0], people),
        "ira_active_participant": result([1, 0, 1, 0], people),
        "traditional_ira_deduction": result([900, 100, 250], units),
        "dependent_traditional_ira_deduction": result([500, 100, 0], units),
        "tax_unit_is_filer": result([1, 1, 0], units),
    }


def test_people_and_filing_returns():
    metrics = ira._metrics(scores())
    traditional = metrics["traditional_ira_contributions"]
    assert traditional == {"records": 3, "weighted_count": 8, "amount_dollars": 4000}
    assert metrics["roth_ira_contributions"]["weighted_count"] == 5
    assert metrics["roth_ira_contributions"]["amount_dollars"] == 800
    assert metrics["active_share"] == 0.25
    assert metrics["dependent_dollars"] == 1300
    assert metrics["all_person_deduction_dollars"] == 3100
    assert metrics["parent_dollars"] == 1800
    assert metrics["traditional_ira_deduction"] == {
        "records": 1,
        "weighted_count": 2,
        "amount_dollars": 800,
    }
    rows = ira._benchmark_comparisons(metrics, ira._benchmarks(), 2025)
    assert len(rows) == 6
    assert not any(row["same_tax_year"] for row in rows)
    assert rows[0]["amount_ratio"] == 4000 / 25807585000
    assert rows[0]["count_ratio"] == 8 / 5900726
    assert rows[-1]["count_ratio"] == 2 / 2503934
    assert rows[-1]["amount_ratio"] == 800 / 13771289000
    matched = ira._benchmark_comparisons(metrics, ira._benchmarks(), 2023)
    assert [r["benchmark_year"] for r in matched if r["same_tax_year"]] == [2023] * 3


def test_no_contributors():
    data = scores()
    data["traditional_ira_contributions"].values = [0] * 4
    assert ira._metrics(data)["active_share"] is None


@pytest.mark.parametrize(
    "variable,field,bad",
    [
        ("roth_ira_contributions", "weights", [2, 2, 3, 5]),
        ("ira_active_participant", "values", [1, 2, 0, 0]),
        ("traditional_ira_contributions", "values", [0, 0, 0, -1]),
        ("tax_unit_is_filer", "weights", [2, 3, float("nan")]),
        ("tax_unit_is_filer", "values", [1, 0]),
        ("dependent_traditional_ira_deduction", "values", [901, 0, 0]),
    ],
)
def test_invalid_scores(variable, field, bad):
    data = scores()
    setattr(data[variable], field, bad)
    with pytest.raises(ValueError):
        ira._metrics(data)


@pytest.mark.parametrize("variable", list(scores()))
def test_stored_results(variable):
    frame = SimpleNamespace(
        entities=["person"], table=lambda _: pd.DataFrame({variable: [0]})
    )
    with pytest.raises(ValueError, match=variable):
        ira._check_columns(frame)


@pytest.mark.parametrize("period", [[], [2025], [2024.5], [2024, 2024]])
def test_invalid_base_period(tmp_path, period):
    path = tmp_path / "input.h5"
    with pd.HDFStore(path, "w") as store:
        if period:
            store.put("_time_period", pd.Series(period))
    with pytest.raises(ValueError, match="_time_period"):
        ira.validate_ira_participation(before_h5=path, after_h5=path, year=2025)


def test_options(tmp_path):
    path = tmp_path / "input.h5"
    path.touch()
    with pytest.raises(ValueError, match="2024"):
        ira.validate_ira_participation(before_h5=path, after_h5=path, year=2023)
    with pytest.raises(ValueError, match="positive"):
        ira.validate_ira_participation(
            before_h5=path, after_h5=path, year=2024, maximum_microsim_batch_size=0
        )
    args = ["--before-h5", str(path), "--after-h5", str(path), "--year", "2024"]
    with pytest.raises(SystemExit):
        ira.main([*args, "--out", str(path)])
