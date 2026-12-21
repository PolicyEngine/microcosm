"""The opt-in R&D credit netting for the base without the stratum (step RDX).

Every table read here is made up and written by the test
(``test_support.microcosm_build.uk_firm_stratum_tables``); the R&D source is
the repository's test fixture. The option nets the R&D credit out of profit
with the large-firm stratum's own function, so the formula's unit checks are
in ``test_uk_firm_large_firm_stratum.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.firm_build import (
    UK_FIRM_RD_CREDIT_NETTING_RULE,
    build_uk_firm_dataset,
)
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_large_firm_stratum import (
    UK_FIRM_LARGE_FIRM_STRATUM_RDEC_RATE,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.microcosm_build.uk_firm_stratum_tables import (
    write_made_up_build_inputs,
)
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
RD_DIR = FIXTURES / "firm_rd_tax_credits_2024_25"


class _StandardRateDouble:
    """Test-only rules double, 0.20 x (turnover - inputs); not UK VAT law."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(np.float64)
                - firms["firm_input_costs"].to_numpy(np.float64)
            ),
            provenance={"rules": "standard-rate test double"},
        )


def _build(paths: dict[str, Path], output: Path, **options):
    rules = _StandardRateDouble()
    config = UKFirmGenerationConfig.fast(
        seed=42, n_iterations=20, firm_rules=rules
    ).with_vintage("2024-25")
    return build_uk_firm_dataset(
        processed_dir=paths["processed"],
        attributes_dir=paths["attributes"],
        output_dir=output,
        rules=rules,
        config=config,
        paybill_dir=paths["paybill"],
        employment_allowance=True,
        public_sector_dir=paths["public_sector"],
        bpe_dir=paths["bpe"],
        **options,
    )


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return write_made_up_build_inputs(tmp_path_factory.mktemp("tables") / "repo")


@pytest.fixture(scope="module")
def builds(paths, tmp_path_factory):
    both = {"profit_dir": paths["profit"], "rd_tax_credits_dir": RD_DIR}
    return {
        "off": _build(paths, tmp_path_factory.mktemp("off") / "out", **both),
        "on": _build(
            paths,
            tmp_path_factory.mktemp("on") / "out",
            rd_credit_netting=True,
            **both,
        ),
    }


def _by_id(table: pd.DataFrame) -> pd.DataFrame:
    return table.set_index("firm_id").sort_index()


def _flat(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _flat(item, f"{prefix}.{key}" if prefix else str(key))
    else:
        yield prefix, value


def test_with_the_option_off_nothing_is_written(builds) -> None:
    receipt = builds["off"]["receipt"]
    assert "uk_firm_rd_credit_netting" not in receipt
    assert "rd_credit_netting" not in receipt["config"]
    assert "uk_firm_large_firm_stratum_rd_netting" not in receipt


def test_with_the_option_on_profit_is_netted_of_the_credit(builds) -> None:
    before = _by_id(builds["off"]["table"])
    after = _by_id(builds["on"]["table"])
    assert before.index.equals(after.index)
    t = before["firm_taxable_trading_profit"].to_numpy(np.float64)
    rd = after["firm_qualifying_rd_expenditure"].to_numpy(np.float64)
    assert (rd > 0).any()
    expected = np.maximum(t - UK_FIRM_LARGE_FIRM_STRATUM_RDEC_RATE * rd, 0.0)
    np.testing.assert_array_equal(
        after["firm_taxable_trading_profit"].to_numpy(np.float64), expected
    )
    # Every other column is unchanged, row for row.
    pd.testing.assert_frame_equal(
        after.drop(columns="firm_taxable_trading_profit"),
        before.drop(columns="firm_taxable_trading_profit"),
    )
    record = builds["on"]["receipt"]["uk_firm_rd_credit_netting"]
    weight = after["firm_weight"].to_numpy(np.float64)
    assert record["rule"] == UK_FIRM_RD_CREDIT_NETTING_RULE
    assert record["rdec_rate"] == 0.2
    assert record["claimant_rows"] == int((rd > 0).sum())
    assert math.isclose(record["weighted_profit_before_gbp"], float((weight * t).sum()))
    assert math.isclose(
        record["weighted_profit_after_gbp"], float((weight * expected).sum())
    )
    assert builds["on"]["receipt"]["config"]["rd_credit_netting"] is True


def test_the_receipt_differs_only_in_the_named_keys(builds) -> None:
    off = dict(_flat(builds["off"]["receipt"]))
    on = dict(_flat(builds["on"]["receipt"]))
    differing = {key for key in off.keys() | on.keys() if off.get(key) != on.get(key)}
    netting = {key for key in differing if key.startswith("uk_firm_rd_credit_netting.")}
    assert netting
    assert differing - netting == {
        "output.sha256",
        "uk_firm_profit.weighted_profit_gbp",
        "config.rd_credit_netting",
    }


def test_the_option_is_refused_with_the_stratum(paths, tmp_path) -> None:
    with pytest.raises(ValueError, match="refused with large_firm_stratum"):
        _build(
            paths,
            tmp_path / "out",
            profit_dir=paths["profit"],
            rd_tax_credits_dir=RD_DIR,
            rd_credit_netting=True,
            large_firm_stratum=True,
            large_firm_stratum_dir=paths["stratum"],
            large_firm_stratum_spread=0.85,
            sut_industry_dir=paths["sut"],
            sut_input_ratio=True,
            public_headcount_by_industry_dir=paths["public_industry"],
            legal_status_counts=True,
            bpe_mid_headcount=True,
            out_of_frame_no_employees=True,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("missing", ["profit_dir", "rd_tax_credits_dir"])
def test_the_option_needs_both_profit_and_rd(paths, tmp_path, missing) -> None:
    options = {"profit_dir": paths["profit"], "rd_tax_credits_dir": RD_DIR}
    del options[missing]
    with pytest.raises(ValueError, match="needs profit_dir and rd_tax_credits_dir"):
        _build(paths, tmp_path / "out", rd_credit_netting=True, **options)
    assert not (tmp_path / "out").exists()
