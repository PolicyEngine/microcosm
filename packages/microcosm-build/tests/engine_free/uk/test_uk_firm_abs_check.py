"""UK firm ABS check (tier 2, step 4): a receipt record that changes nothing."""

from __future__ import annotations

import copy
import shutil

import numpy as np
import pandas as pd
import pytest

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime import firm_abs_check
from microcosm.build.uk_runtime.firm_abs_check import (
    UK_FIRM_ABS_CHECK_FILE,
    UK_FIRM_ABS_CHECK_SHA256,
    UK_FIRM_ABS_COMPARABLE_SECTIONS,
    UK_FIRM_ABS_PART_SECTIONS,
    UK_FIRM_ABS_TRADE_DIVISIONS,
    read_uk_firm_abs_check_source,
    uk_firm_abs_check_record,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
SUT = FIXTURES / "firm_sut_industry_2024"
ABS = FIXTURES / "firm_vat_composition_2024"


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


def _build(tmp_path, name, *, step_1=True, **kwargs):
    rules = _Paper()
    config = UKFirmGenerationConfig(
        seed=42,
        n_iterations=20,
        sample_window_fraction=0.02,
        sample_tail_fraction=0.005,
        firm_rules=rules,
    ).with_vintage("2024-25")
    sut = {"sut_industry_dir": SUT, "sut_input_ratio": True} if step_1 else {}
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / name,
        rules=rules,
        config=config,
        **sut,
        **kwargs,
    )


def test_the_default_build_never_enters_the_check(tmp_path, monkeypatch) -> None:
    # R1 and R3.
    import microcosm.build.uk_runtime.firm_build as firm_build

    def _refuse(*args, **kwargs):
        raise AssertionError("a step-4 helper ran on a default build")

    monkeypatch.setattr(firm_build, "read_uk_firm_abs_check_source", _refuse)
    monkeypatch.setattr(firm_build, "uk_firm_abs_check_record", _refuse)
    receipt = _build(tmp_path, "default", step_1=False)["receipt"]
    assert "uk_firm_abs_check" not in receipt
    assert "abs_check" not in receipt["inputs"]
    assert "ons_abs" not in receipt["data_years"]
    assert not any("abs" in key for key in receipt["config"])


def test_the_check_changes_no_weight_or_column(tmp_path) -> None:
    # R2: on against off, at test size.
    off = _build(tmp_path, "off")
    on = _build(tmp_path, "on", abs_check_dir=ABS)
    a, b = off["result"].firms, on["result"].firms
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(off["table"], on["table"])
    np.testing.assert_array_equal(a["firm_weight"], b["firm_weight"])
    stripped = copy.deepcopy(on["receipt"])
    del stripped["uk_firm_abs_check"]
    del stripped["inputs"]["abs_check"]
    assert stripped["data_years"].pop("ons_abs") == "2024"
    assert stripped == off["receipt"]
    assert on["receipt"]["inputs"]["abs_check"] == {
        UK_FIRM_ABS_CHECK_FILE: UK_FIRM_ABS_CHECK_SHA256
    }


def test_the_file_is_pinned(tmp_path, monkeypatch) -> None:
    # R4 and R6.
    assert sha256_file(ABS / UK_FIRM_ABS_CHECK_FILE) == UK_FIRM_ABS_CHECK_SHA256
    source = read_uk_firm_abs_check_source(ABS)
    assert source.sha256 == UK_FIRM_ABS_CHECK_SHA256
    changed = tmp_path / "changed"
    changed.mkdir()
    shutil.copy(ABS / UK_FIRM_ABS_CHECK_FILE, changed)
    table = pd.read_csv(changed / UK_FIRM_ABS_CHECK_FILE, dtype={"sic_section": str})
    table.loc[table["sic_section"] == "C", "turnover_gbp_million"] += 100
    table.to_csv(changed / UK_FIRM_ABS_CHECK_FILE, index=False)
    with pytest.raises(ValueError, match="pinned"):
        read_uk_firm_abs_check_source(changed)
    with pytest.raises(ValueError, match="pinned"):
        _build(tmp_path, "bad", abs_check_dir=changed)
    # With the pin moved to the changed file, the sums refuse it.
    monkeypatch.setattr(
        firm_abs_check,
        "UK_FIRM_ABS_CHECK_SHA256",
        sha256_file(changed / UK_FIRM_ABS_CHECK_FILE),
    )
    with pytest.raises(ValueError, match="do not add up"):
        read_uk_firm_abs_check_source(changed)


def test_the_record_adds_up(tmp_path) -> None:
    # R7, plus the gap split with step 1 on.
    built = _build(tmp_path, "on", abs_check_dir=ABS)
    record = built["receipt"]["uk_firm_abs_check"]
    assert record["status"] == "assumed" and record["role"] == "check"
    assert record["targets"] == "none" and record["step_1_on"] is True
    rows = record["by_section"]
    assert set(rows) == set(UK_FIRM_ABS_COMPARABLE_SECTIONS + UK_FIRM_ABS_PART_SECTIONS)
    totals = record["totals_comparable"]
    assert totals["sections"] == list(UK_FIRM_ABS_COMPARABLE_SECTIONS)
    assert not set(totals["sections"]) & set(UK_FIRM_ABS_PART_SECTIONS)
    comparable = [rows[s] for s in UK_FIRM_ABS_COMPARABLE_SECTIONS]
    assert totals["frame_turnover_gbp_million"] == pytest.approx(
        sum(r["frame_turnover_gbp_million"] for r in comparable)
    )
    assert totals["abs_turnover_gbp_million"] == pytest.approx(4_924_122.0)
    for row in comparable:
        if row["frame_input_ratio"] is None:
            continue
        assert row["gap_to_abs"] == pytest.approx(
            row["sut_target_minus_abs"] + row["solve_drift_from_target"]
        )
    assert set(record["frame_turnover_no_abs_row_gbp_million"]) >= {"K"}
    trade = record["trade_by_division"]
    assert set(trade) == set(UK_FIRM_ABS_TRADE_DIVISIONS)
    assert sum(v["frame_turnover_gbp_million"] for v in trade.values()) == (
        pytest.approx(rows["G"]["frame_turnover_gbp_million"])
    )
    solved = built["result"].firms
    turnover = solved["annual_turnover_k"] * solved["firm_weight"] / 1000.0
    assert turnover.sum() == pytest.approx(
        sum(r["frame_turnover_gbp_million"] for r in rows.values())
        + sum(record["frame_turnover_no_abs_row_gbp_million"].values())
    )


def test_the_record_without_step_1_has_no_split() -> None:
    source = read_uk_firm_abs_check_source(ABS)
    record = uk_firm_abs_check_record(
        turnover_k=np.array([1_000.0, 2_000.0]),
        inputs_k=np.array([600.0, 1_700.0]),
        final_weight=np.array([1.0, 2.0]),
        base_weight=np.array([1.0, 1.0]),
        sic_code=np.array(["00025", "00047"]),
        source=source,
    )
    assert record["step_1_on"] is False
    assert "sut_target_minus_abs" not in record["by_section"]["C"]
    assert record["by_section"]["C"]["frame_input_ratio"] == pytest.approx(0.6)
    assert record["trade_by_division"]["47"]["frame_input_ratio"] == pytest.approx(0.85)
    assert record["by_section"]["G"]["frame_turnover_gbp_million"] == pytest.approx(4.0)
    assert record["by_section"]["G"]["frame_turnover_base_weight_gbp_million"] == (
        pytest.approx(2.0)
    )
