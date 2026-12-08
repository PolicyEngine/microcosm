"""UK firm headcount coverage (tier 2, step 5): a post-solve draw bundle."""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pandas as pd
import pytest

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import (
    LARGE_EMPLOYMENT_MEAN,
    UKFirmGenerationConfig,
)
from microcosm.build.uk_runtime.firm_headcount import (
    UK_FIRM_BPE_LEGAL_STATUS_FILE,
    UK_FIRM_BPE_SIZE_BANDS_FILE,
)
from microcosm.build.uk_runtime.firm_headcount_coverage import (
    UK_FIRM_HEADCOUNT_COVERAGE_BANDS,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
PAYBILL = FIXTURES / "firm_paybill_2024"
BPE = FIXTURES / "firm_bpe_2025"
KEY = "uk_firm_headcount_coverage"
#: Table columns the headcount pieces may change.
HEADCOUNT_COLUMNS = {
    "firm_employees",
    "firm_paybill",
    "ons_employment",
    "firm_employee_size_band",
    "firm_mean_pay",
    "firm_sic_division",
    "firm_is_public_sector",
}


class _Paper:
    """Test rules: the paper formula."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        liability = 0.20 * (
            firms["firm_turnover"].to_numpy(np.float64)
            - firms["firm_input_costs"].to_numpy(np.float64)
        )
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=liability,
            provenance={"rules": "paper test double"},
        )


def _config(rules, **overrides):
    return UKFirmGenerationConfig(
        seed=42,
        n_iterations=20,
        sample_window_fraction=0.02,
        sample_tail_fraction=0.005,
        firm_rules=rules,
        **overrides,
    ).with_vintage("2024-25")


def _build(tmp_path, name, config_overrides=None, **kwargs):
    rules = _Paper()
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / name,
        rules=rules,
        config=_config(rules, **(config_overrides or {})),
        paybill_dir=PAYBILL,
        **kwargs,
    )


def test_the_default_build_never_enters_the_bundle(tmp_path, monkeypatch) -> None:
    # R1 and R5.
    import microcosm.build.uk_runtime.firm_build as firm_build

    def _refuse(*args, **kwargs):
        raise AssertionError("a step-5 helper ran without the flag")

    monkeypatch.setattr(firm_build, "check_uk_firm_headcount_coverage", _refuse)
    monkeypatch.setattr(firm_build, "uk_firm_headcount_coverage_record", _refuse)
    default = _build(tmp_path, "default")["receipt"]
    assert KEY not in default
    assert "headcount_coverage" not in default["inputs"]
    assert not any("coverage" in key for key in default["config"])
    bpe_only = _build(tmp_path, "bpe", bpe_dir=BPE)["receipt"]
    assert KEY not in bpe_only and "headcount_coverage" not in bpe_only["inputs"]
    assert "mid_band_remap" not in bpe_only["uk_firm_headcount"]
    assert "large_band_remap" not in bpe_only["uk_firm_headcount"]


def test_the_flag_refuses_what_it_cannot_take(tmp_path) -> None:
    # R2.
    with pytest.raises(ValueError, match="headcount_coverage needs bpe_dir"):
        _build(tmp_path, "a", headcount_coverage=True)
    with pytest.raises(ValueError, match="bpe_turnover"):
        _build(tmp_path, "b", headcount_coverage=True, bpe_dir=BPE, bpe_turnover=True)
    with pytest.raises(ValueError, match="large_employment_mean"):
        _build(
            tmp_path,
            "c",
            config_overrides={"large_employment_mean": LARGE_EMPLOYMENT_MEAN},
            headcount_coverage=True,
            bpe_dir=BPE,
        )


def test_the_flag_is_the_three_old_flags(tmp_path) -> None:
    # R3.
    spelled = _build(
        tmp_path, "old", bpe_dir=BPE, bpe_mid_headcount=True, bpe_large_headcount=True
    )
    flag = _build(tmp_path, "new", bpe_dir=BPE, headcount_coverage=True)
    pd.testing.assert_frame_equal(spelled["table"], flag["table"])
    stripped = copy.deepcopy(flag["receipt"])
    del stripped[KEY]
    del stripped["inputs"]["headcount_coverage"]
    assert stripped == spelled["receipt"]
    assert flag["receipt"]["inputs"]["headcount_coverage"] == {
        UK_FIRM_BPE_SIZE_BANDS_FILE: sha256_file(BPE / UK_FIRM_BPE_SIZE_BANDS_FILE),
        UK_FIRM_BPE_LEGAL_STATUS_FILE: sha256_file(BPE / UK_FIRM_BPE_LEGAL_STATUS_FILE),
    }
    assert not any(
        field.name == "headcount_coverage"
        for field in dataclasses.fields(UKFirmGenerationConfig)
    )


def test_the_solve_is_untouched(tmp_path) -> None:
    # R4.
    plain = _build(tmp_path, "plain")
    flag = _build(tmp_path, "flag", bpe_dir=BPE, headcount_coverage=True)
    a, h = plain["table"], flag["table"]
    shared = [c for c in a.columns if c in h.columns and c not in HEADCOUNT_COLUMNS]
    assert {"firm_weight", "firm_turnover", "firm_input_costs"} <= set(shared)
    assert any(c.startswith("firm_vat") for c in shared)
    pd.testing.assert_frame_equal(a[shared], h[shared])
    pd.testing.assert_frame_equal(plain["result"].firms, flag["result"].firms)
    assert plain["receipt"]["validation"] == flag["receipt"]["validation"]


def test_the_bpe_files_are_pinned() -> None:
    # R6 and R7.
    assert sha256_file(BPE / UK_FIRM_BPE_SIZE_BANDS_FILE) == (
        "b636affd3b889f987f2787fbd9f44c79def85584550b4a205f0a4bd1bfa67275"
    )
    assert sha256_file(BPE / UK_FIRM_BPE_LEGAL_STATUS_FILE) == (
        "c4c2706bdaa79a268fdc3da247701da1b99f6db6f1b334455448b9100918db44"
    )
    bands = pd.read_csv(BPE / UK_FIRM_BPE_SIZE_BANDS_FILE)
    table_1 = bands[
        (bands["table"] == "Table 1") & (bands["sector"] == "private_sector")
    ]
    table_1 = table_1.set_index("size_band")["employees_thousand"]
    rows = table_1.drop(["All businesses", "All employers"])
    # Thirteen rows: the unregistered row carries 0 employees.
    assert len(rows) == 13
    assert abs(rows.sum() - table_1["All businesses"]) <= 5
    table_2 = bands[
        (bands["table"] == "Table 2") & (bands["sector"] == "private_sector")
    ]
    table_2 = table_2.set_index("size_band")["employees_thousand"]
    upper = rows.index[rows.index.get_loc("2 to 4") :]
    pd.testing.assert_series_equal(
        rows[upper], table_2[upper], check_names=False, check_dtype=False
    )


def test_the_record_adds_up(tmp_path) -> None:
    # R8.
    built = _build(tmp_path, "flag", bpe_dir=BPE, headcount_coverage=True)
    record = built["receipt"][KEY]
    table = built["table"]
    assert record["status"] == "assumed" and record["role"] == "draw"
    assert record["targets"] == "none"
    assert list(record["by_band"]) == list(UK_FIRM_HEADCOUNT_COVERAGE_BANDS)
    for key in ("businesses", "employment", "employees"):
        assert record["totals"][f"model_{key}"] == pytest.approx(
            sum(v[f"model_{key}"] for v in record["by_band"].values())
        )
    assert record["by_band"]["0-1"]["bpe_employees"] == pytest.approx(1_049_000.0)
    assert record["by_band"]["1000+"]["bpe_employees"] == pytest.approx(8_307_000.0)
    assert record["totals"]["bpe_employees"] == pytest.approx(23_999_000.0, abs=5e3)
    weight = table["firm_weight"].to_numpy(np.float64)
    groups = record["groups"].values()
    assert sum(g["weighted_employees"] for g in groups) == pytest.approx(
        float(np.dot(weight, table["firm_employees"]))
    )
    assert sum(g["weighted_paybill_gbp"] for g in groups) == pytest.approx(
        float(np.dot(weight, table["firm_paybill"]))
    )
    assert record["workbook_sha256"] == (
        "223790dfd61d41d5866b747f2ea24535cef0db754ee261ae9a2d88bba9f478d7"
    )
