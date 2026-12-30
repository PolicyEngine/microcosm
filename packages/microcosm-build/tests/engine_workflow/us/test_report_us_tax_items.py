"""Invented national facts and a five-household finished file."""

import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_support.microcosm_build.us_batched_target_materialization import _nested_frame
from test_support.microcosm_build.us_fiscal_targets import (
    _cbo_income_source_projection_fact,
    _dynamic_ledger_fact,
)


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "tools"))
    import report_us_tax_items

    return report_us_tax_items


def _fact(table, measure, value, label="all", lo=None, hi=None):
    return _dynamic_ledger_fact(
        source_record_id=f"{table}.{label}.{measure}",
        source_name="irs_soi",
        source_concept=measure,
        measure_id=measure,
        period_value=2023,
        value=value,
        layout_record_set_id=table,
        groupby_value_id=label,
        universe_constraints=[
            {
                "variable": "us:statutes/26/62#adjusted_gross_income",
                "operator": op,
                "value": edge,
            }
            for op, edge in ((">=", lo), ("<", hi))
            if edge is not None
        ],
    )


@pytest.fixture
def facts():
    rows = [
        _cbo_income_source_projection_fact(2023, "adjusted_gross_income", value=100),
        _cbo_income_source_projection_fact(2024, "adjusted_gross_income", value=125),
    ]
    edges = [
        None,
        5,
        10,
        15,
        20,
        25,
        30,
        35,
        40,
        45,
        50,
        55,
        60,
        75,
        100,
        200,
        500,
        1000,
        1500,
        2000,
        5000,
        10000,
        None,
    ]
    amounts = {5: 15, 15: 15, 200: 10, 500: 20, 1000: 100, 1500: 200, None: 640}
    for measure in ("charitable_amount", "charitable_returns"):
        rows.append(
            _fact("irs_soi.ty2023.table_2_1.itemized_all_returns", measure, 1000)
        )
        for i, (lo, hi) in enumerate(pairwise(edges)):
            rows.append(
                _fact(
                    "irs_soi.ty2023.table_2_1.itemized_charitable_by_agi",
                    measure,
                    amounts.get(hi, 0),
                    str(i),
                    lo and lo * 1000,
                    hi and hi * 1000,
                )
            )
    for measure, value in (
        ("net_capital_loss_amount", 3000),
        ("net_capital_loss_returns", 1),
        ("self_employed_health_insurance_ald", 80),
        ("self_employed_health_insurance_ald_returns", 10),
    ):
        rows.append(_fact("irs_soi.ty2023.table_1_4", measure, value))
    for row in rows:
        if row["lineage"]["source_record_id"].endswith("_returns"):
            row["observed_measure"]["unit"] = "count"
    return rows


def test_join_before_threshold(tool, facts):
    refs = list(tool.references(facts, 2024))
    assert len(refs) == 15
    assert refs[1][1] == (-np.inf, 100_000)
    assert refs[1][2]["dollars"]["value"] == 37.5
    assert [ref[3] for ref in refs[1:4]] == [True, False, True]
    assert refs[1][2]["returns"]["value"] == 30
    assert refs[7][2]["dollars"]["value"] == 3000
    assert refs[9][2]["returns"]["status"] == "no fact"


def test_age_only_dollars(tool, facts):
    ref = list(tool.references(facts, 2024))[8][2]
    assert ref["dollars"]["value"] == 100
    assert ref["dollars"]["factor"] == 1.25
    assert ref["returns"]["value"] == 10
    assert ref["returns"]["factor"] == 1


@pytest.mark.parametrize("amount, verdict", [(110, "hold"), (110.001, "miss")])
def test_separate_comparisons(tool, facts, amount, verdict):
    units = pd.DataFrame({"weight": [10], tool.HEALTH: [amount / 10]})
    row = tool.compare(units, *list(tool.references(facts, 2024))[8])
    assert row["verdict"] == {"dollars": verdict, "returns": "hold"}
    assert row["difference_pct"]["returns"] == 0
    assert row["model"]["effective"] == 1


def test_weighted_concentration_and_tie(tool, facts):
    units = pd.DataFrame(
        {
            "weight": [1] * 10 + [2],
            "itemizes": True,
            tool.AGI: 10_000_000,
            tool.GIFTS: [10] * 9 + [2, 1],
            "charitable_cash_donations": [10] * 9 + [2, 1],
            "charitable_non_cash_donations": [0] * 10 + [12],
            "tax_unit_id": range(11),
        }
    )
    row = tool.compare(units, *list(tool.references(facts, 2024))[6])
    model = row["model"]
    assert model["effective"] == pytest.approx(94**2 / 908)
    assert model["top_ten_share"] == pytest.approx(92 / 94)
    cash, other = (model["largest"][name] for name in tool.COMPONENTS)
    assert len(cash) == 10
    assert cash[-1] == {"amount": 2, "weight": 1, "share": 2 / 94}
    assert other == [{"amount": 12, "weight": 2, "share": 1}]
    assert "tax_unit_id" not in json.dumps(row)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "year"])
def test_bad_fact_stops(tool, facts, fault):
    if fault == "missing":
        facts.pop()
    elif fault == "duplicate":
        facts.append(facts[-1])
    else:
        facts[-1]["period"]["value"] = 2022
    with pytest.raises(ValueError, match="self_employed_health_insurance_ald_returns"):
        list(tool.references(facts, 2024))


def test_finished_file(tool, facts, tmp_path, capsys):
    frame = _nested_frame()
    p = frame.person.person_id.to_numpy()
    # Dependent 2 gives the only deductible gift. Unit 20 (person 4)
    # has no income, does not file, and must not add a second capped loss.
    frame = frame.with_columns(
        "person",
        age=np.where(p == 2, 10, 40),
        employment_income=np.where(np.isin(p, [2, 4]), 0, 11_000_000),
        capital_gains=np.where(np.isin(p, [1, 4]), -12_000, 0),
        charitable_cash_donations=np.where(p == 2, 50_000, 0),
        tax_unit_role_input=np.where(
            p == 2, "DEPENDENT", np.where(np.isin(p, [6, 8]), "SPOUSE", "HEAD")
        ),
    )
    h5, ledger, out = (
        tmp_path / name for name in ("homes.h5", "facts.jsonl", "report.json")
    )
    tool.release._dataset_from_frame(frame, assert_no_formula_owned_columns=False).save(
        str(h5)
    )
    ledger.write_text("\n".join(map(json.dumps, facts)))
    args = ["--h5", str(h5), "--ledger-facts", str(ledger), "--out", str(out)]
    assert tool.main(args) == 0
    screen = capsys.readouterr().out
    assert "2 unjudged" in screen.splitlines()[0]
    assert "50000.0" not in [
        line for line in screen.splitlines() if "top ten share" in line
    ]
    report = json.loads(out.read_text())
    assert report["h5_sha256"] == hashlib.sha256(h5.read_bytes()).hexdigest()
    assert (
        report["ledger_facts_sha256"] == hashlib.sha256(ledger.read_bytes()).hexdigest()
    )
    assert all(report[k] for k in ("time", "commit", "policyengine_us_version"))
    assert "_id" not in out.read_text()
    rows = report["items"]
    assert rows[6]["model"]["dollars"] == 50_000
    assert rows[6]["model"]["largest"][tool.COMPONENTS[0]] == [
        {"amount": 50_000, "weight": 1, "share": 1}
    ]
    assert rows[7]["model"]["dollars"] == 3000
    assert rows[7]["model"]["returns"] == 1
    assert rows[7]["model"]["effective"] == 1
    shares = [line for line in screen.splitlines() if "top ten share" in line]
    assert shares == [
        "charitable_cash_donations top ten share 100.00%",
        "charitable_non_cash_donations top ten share 0.00%",
    ]


def test_missing_class_stops_before_model(tool, facts, tmp_path, capsys):
    h5, ledger, out = (
        tmp_path / name for name in ("period.h5", "facts.jsonl", "out.json")
    )
    pd.Series([2024]).to_hdf(h5, key="_time_period")
    facts.pop(3)
    ledger.write_text("\n".join(map(json.dumps, facts)))
    assert (
        tool.main(["--h5", str(h5), "--ledger-facts", str(ledger), "--out", str(out)])
        == 2
    )
    captured = capsys.readouterr()
    assert "charitable_amount" in captured.err
    assert not captured.out and not out.exists()


def test_optional_facts_and_signed_head_income(tool, facts):
    table = "irs_soi.ty2023.table_1_2.all_returns"
    facts.extend(
        [
            _fact(table, "adjusted_gross_income", 80, "head_of_household"),
            _fact(table, "return_count", 2, "head_of_household"),
            _fact(
                "irs_soi.ty2023.table_1_4", "student_loan_interest_deduction_amount", 20
            ),
        ]
    )
    refs = list(tool.references(facts, 2024))
    assert refs[11][2]["dollars"]["value"] == 25
    assert refs[11][2]["returns"]["status"] == "no fact"
    units = pd.DataFrame(
        {"weight": [1, 1, 2], tool.HEAD: [True, True, False], tool.AGI: [-10, 110, 900]}
    )
    row = tool.compare(units, *refs[-1])
    assert row["model"]["per_return"] == row["irs"]["per_return"] == 50
    assert row["verdict"] == {"returns": "shown", "dollars": "shown"}
