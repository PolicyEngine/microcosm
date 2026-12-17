"""Tier 2 step T10p: trading profit net of the R&D credit.

The rule is tested on synthetic rows only; no test reads a T10p value from
data. The flag is tested through the real build at test size.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_profit import (
    uk_corporation_tax_liability,
    uk_corporation_tax_profit,
)
from microcosm.build.uk_runtime.firm_profit_net_of_rd_credit import (
    UK_FIRM_PROFIT_NET_LABEL,
    uk_firm_profit_net_of_rd_credit,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_tax_doubles import (
    RDEC_RATE,
    uk_firm_tax_doubles,
)
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
KEY = "uk_firm_profit_net_of_rd_credit"
FLAG = "profit_net_of_rd_credit"
PROFIT = "firm_taxable_trading_profit"
RD = "firm_qualifying_rd_expenditure"


def _rows(profit, spend, status=1) -> pd.DataFrame:
    n = len(profit)
    return pd.DataFrame(
        {
            PROFIT: np.asarray(profit, dtype=np.float64),
            RD: np.asarray(spend, dtype=np.float64),
            "ons_legal_status": np.broadcast_to(status, n).astype(np.int64),
            "firm_weight": np.arange(1, n + 1, dtype=np.float64),
        }
    )


def test_the_rate_is_the_merged_schemes() -> None:
    assert RDEC_RATE == 0.20


def test_the_credit_comes_off_profit_and_stops_at_zero() -> None:
    net, record = uk_firm_profit_net_of_rd_credit(
        _rows([100.0, 100.0, 10.0, 0.0, 50.0], [0.0, 200.0, 100.0, 50.0, 250.0])
    )
    assert net.tolist() == [100.0, 60.0, 0.0, 0.0, 0.0]
    assert record["rate"] == 0.20
    assert record["claimant_rows"] == 4
    assert record["rows_changed"] == 3
    assert record["firms_changed"] == 2 + 3 + 5
    assert record["floored_rows"] == 2  # the credit exceeds the profit
    assert record["floored_firms"] == 3 + 4
    assert record["floored_credit_gbp"] == pytest.approx(3 * 20 + 4 * 10)
    assert record["weighted_profit_before_gbp"] == 100 + 200 + 30 + 250
    assert record["weighted_profit_after_gbp"] == 100 + 120
    assert record["label"] == UK_FIRM_PROFIT_NET_LABEL
    json.dumps(record)


def test_the_tax_rules_return_the_liability_the_profit_came_from() -> None:
    """Why the step is right: profit plus credit is the inverted profit, so tax
    before the credit is HMRC's liability again."""

    liability = np.geomspace(1e3, 1e9, 60)
    profit = uk_corporation_tax_profit(liability)
    spend = profit * np.linspace(0.0, 4.9, 60)
    net, record = uk_firm_profit_net_of_rd_credit(_rows(profit, spend))
    assert record["floored_rows"] == 0
    np.testing.assert_allclose(
        uk_corporation_tax_liability(net + RDEC_RATE * spend), liability, rtol=1e-9
    )


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        (_rows([-1.0], [0.0]), "trading profit"),
        (_rows([np.nan], [0.0]), "trading profit"),
        (_rows([1.0], [-1.0]), "R&D"),
        (_rows([1.0], [np.nan]), "R&D"),
        (_rows([1.0], [1.0], status=4), "outside ONS legal status 1"),
    ],
)
def test_bad_rows_stop(frame, match) -> None:
    with pytest.raises(ValueError, match=match):
        uk_firm_profit_net_of_rd_credit(frame)


# --- the flag through the real build at test size ------------------------------------


class _Paper:
    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(np.float64)
                - firms["firm_input_costs"].to_numpy(np.float64)
            ),
            provenance={"rules": "paper formula test double"},
        )


RECIPE = {
    "profit_dir": FIXTURES / "firm_ct_2024",
    "rd_tax_credits_dir": FIXTURES / "firm_rd_tax_credits_2024_25",
}


def _build(root: Path, name: str, **kwargs):
    rules = _Paper()
    return build_uk_firm_dataset(
        processed_dir=FIXTURES / "firm_2024_25",
        attributes_dir=FIXTURES / "firm_attributes_2025",
        output_dir=root / name,
        rules=rules,
        config=UKFirmGenerationConfig(
            seed=42,
            n_iterations=20,
            sample_window_fraction=0.02,
            sample_tail_fraction=0.005,
            firm_rules=rules,
        ).with_vintage("2024-25"),
        **{**RECIPE, **kwargs},
    )


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    root = tmp_path_factory.mktemp("t10p_profit")
    return _build(root, "off"), _build(root, "on", **{FLAG: True})


def test_the_default_never_enters_the_new_code(tmp_path, monkeypatch, builds) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("called on the default path")

    assert inspect.signature(build_uk_firm_dataset).parameters[FLAG].default is False
    monkeypatch.setattr(firm_build, "uk_firm_profit_net_of_rd_credit", refuse)
    plain = _build(tmp_path, "plain")
    pd.testing.assert_frame_equal(plain["table"], builds[0]["table"])
    assert KEY not in plain["receipt"]
    assert FLAG not in plain["receipt"]["config"]


@pytest.mark.parametrize("missing", ["profit_dir", "rd_tax_credits_dir"])
def test_flag_dependencies(tmp_path, monkeypatch, missing) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the generator ran")

    monkeypatch.setattr(firm_build, "generate_uk_firm_population", refuse)
    with pytest.raises(ValueError, match="needs profit_dir and rd_tax_credits_dir"):
        _build(tmp_path, "x", **{FLAG: True, missing: None})


def test_only_claimants_profit_moves(builds) -> None:
    ref, step = builds[0]["table"], builds[1]["table"]
    pd.testing.assert_frame_equal(ref.drop(columns=PROFIT), step.drop(columns=PROFIT))
    claims = ref[RD].to_numpy() > 0
    assert claims.any()
    expected = np.where(
        claims, np.maximum(ref[PROFIT] - 0.20 * ref[RD], 0.0), ref[PROFIT]
    )
    np.testing.assert_array_equal(step[PROFIT].to_numpy(), expected)


def test_the_receipt(builds) -> None:
    off, on = (b["receipt"] for b in builds)
    assert on["config"][FLAG] is True
    record = on[KEY]
    assert KEY not in off
    # The band table describes the profit before the step.
    assert on["uk_firm_profit"]["bands"] == off["uk_firm_profit"]["bands"]
    assert record["weighted_profit_before_gbp"] == pytest.approx(
        off["uk_firm_profit"]["weighted_profit_gbp"], rel=1e-12
    )
    assert record["weighted_profit_after_gbp"] == pytest.approx(
        on["uk_firm_profit"]["weighted_profit_gbp"], rel=1e-12
    )
    assert record["hmrc_liability_gbp"] == 87_945e6
    table = builds[1]["table"]
    taxes = uk_firm_tax_doubles(table)
    weight = table["firm_weight"].to_numpy(np.float64)
    for name, key in (
        ("corporation_tax_before_credits", "tax_before_credit_gbp"),
        ("corporation_tax", "tax_after_credit_gbp"),
    ):
        assert record[key] == pytest.approx(float(np.dot(weight, taxes[name])))
