"""UK firm VAT target specification (tier 2, step 3b)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_vat_target_spec import (
    uk_firm_bpe_block_turnover_rows,
    uk_firm_o_out_band_targets,
)
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
BPE = FIXTURES / "firm_bpe_2025"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
SUT = FIXTURES / "firm_sut_industry_2024"
TOP = "Greater_than_£10m"
#: HMRC 2024-25 calibrated net-VAT bands, £m.
BANDS = {
    "£Threshold_to_£150k": 2420.0,
    "£150k_to_£300k": 4830.0,
    "£300k_to_£500k": 3970.0,
    "£500k_to_£1m": 6840.0,
    "£1m_to_£10m": 29520.0,
    TOP: 132800.0,
}
O_M = -11600.0


def test_o_out_rules_follow_the_pre_registration() -> None:
    # R2: the primary rule puts all of O in the top band.
    top = uk_firm_o_out_band_targets(BANDS, O_M, "top_band")
    assert sum(top.values()) == pytest.approx(191_980.0)
    assert top[TOP] == pytest.approx(144_400.0)
    assert {k: v for k, v in top.items() if k != TOP} == {
        k: v for k, v in BANDS.items() if k != TOP
    }
    rata = uk_firm_o_out_band_targets(BANDS, O_M, "pro_rata")
    assert sum(rata.values()) == pytest.approx(191_980.0)
    for band, value in BANDS.items():
        assert rata[band] / value == pytest.approx(191_980.0 / 180_380.0)
    # A published O row: what it leaves unplaced goes to the top band.
    published = uk_firm_o_out_band_targets(
        BANDS, O_M, {"£1m_to_£10m": -1000.0, TOP: -9000.0}
    )
    assert published["£1m_to_£10m"] == pytest.approx(30_520.0)
    assert published[TOP] == pytest.approx(132_800.0 + 10_600.0)
    with pytest.raises(ValueError, match="uncalibrated"):
        uk_firm_o_out_band_targets(BANDS, O_M, {"£1_to_Threshold": -300.0})
    with pytest.raises(ValueError, match="one of"):
        uk_firm_o_out_band_targets(BANDS, O_M, "bottom")


def test_block_rows_cover_pinned_blocks_only() -> None:
    record = {
        "C": {"pinned": True, "target_gbp_million": 745_124.0},
        "A": {"pinned": False, "target_gbp_million": 58_200.0},
        "Q": {"pinned": False, "target_gbp_million": None},
        "_sut_recentring": {},
    }
    pinned, index, targets = uk_firm_bpe_block_turnover_rows(
        np.array(["C", "A", "", "C", "Q"], dtype=object), record
    )
    assert pinned == ("C",)
    np.testing.assert_array_equal(index, [0, -1, -1, 0, -1])
    np.testing.assert_allclose(targets, [745_124_000.0])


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


def _build(tmp_path, name, **kwargs):
    rules = _Paper()
    config = UKFirmGenerationConfig(
        seed=42,
        n_iterations=20,
        sample_window_fraction=0.02,
        sample_tail_fraction=0.005,
        firm_rules=rules,
    ).with_vintage("2024-25")
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / name,
        rules=rules,
        config=config,
        sut_industry_dir=SUT,
        sut_input_ratio=True,
        **kwargs,
    )


def test_the_default_build_never_touches_the_targets(tmp_path, monkeypatch) -> None:
    # R1: with both flags off neither helper runs and the receipt is unchanged.
    import microcosm.build.uk_runtime.firm_generation as generation

    def _refuse(*args, **kwargs):
        raise AssertionError("a step-3b helper ran on a default build")

    monkeypatch.setattr(generation, "uk_firm_o_out_band_targets", _refuse)
    monkeypatch.setattr(generation, "uk_firm_bpe_block_turnover_rows", _refuse)
    built = _build(tmp_path, "default")
    assert built["result"].vat_target_spec is None
    assert "uk_firm_vat_target_spec" not in built["receipt"]
    config = built["receipt"]["config"]
    for key in (
        "vat_bands_exclude_o",
        "bpe_block_turnover_targets",
        "bpe_block_turnover_importance",
    ):
        assert key not in config
    names = built["result"].target_diagnostics["target_name"]
    assert not names.str.startswith("dbt_bpe_turnover/").any()


def test_o_out_changes_one_target_and_no_matrix_entry(tmp_path) -> None:
    # P2 on a test-size frame: same rows, so the base-weighted estimates
    # (matrix @ base weights) agree; only the top band's target moves.
    off = _build(tmp_path, "off")["result"].target_diagnostics
    on = _build(tmp_path, "on", vat_bands_exclude_o="top_band")
    diagnostics = on["result"].target_diagnostics
    pd.testing.assert_series_equal(off["target_name"], diagnostics["target_name"])
    np.testing.assert_array_equal(
        off["initial_estimate"].to_numpy(), diagnostics["initial_estimate"].to_numpy()
    )
    moved = off["target"].to_numpy() != diagnostics["target"].to_numpy()
    assert list(off.loc[moved, "target_name"]) == [f"hmrc_vat_liability/{TOP}"]
    assert diagnostics.loc[moved, "target"].iloc[0] == pytest.approx(144_400_000.0)
    spec = on["receipt"]["uk_firm_vat_target_spec"]
    assert spec["vat_bands_exclude_o"] == "top_band"
    assert sum(spec["vat_band_targets_gbp_million"].values()) == pytest.approx(
        191_980.0
    )


def test_block_turnover_targets_join_the_solve(tmp_path) -> None:
    built = _build(
        tmp_path,
        "blocks",
        bpe_coverage_dir=BPE,
        bpe_section_tail=True,
        vat_bands_exclude_o="top_band",
        bpe_block_turnover_targets=True,
    )
    diagnostics = built["result"].target_diagnostics.set_index("target_name")
    blocks = built["receipt"]["uk_firm_bpe_coverage"]["blocks"]
    pinned = {k for k, v in blocks.items() if v["pinned"]}
    rows = {
        name.split("/", 1)[1]
        for name in diagnostics.index
        if name.startswith("dbt_bpe_turnover/")
    }
    assert rows == pinned and {"C", "G", "J"} <= pinned
    for block in pinned:
        row = diagnostics.loc[f"dbt_bpe_turnover/{block}"]
        # R2: targets equal the tail's; P1: the base-weighted value is on it.
        assert row["target"] == pytest.approx(
            blocks[block]["target_gbp_million"] * 1000.0
        )
        assert row["initial_estimate"] == pytest.approx(row["target"], rel=0.005)
    spec = built["receipt"]["uk_firm_vat_target_spec"]
    assert set(spec["block_post_solve_gbp_million"]) == pinned
    assert built["receipt"]["config"]["bpe_block_turnover_importance"] == 2.0


def test_block_targets_need_the_tail(tmp_path) -> None:
    # R3.
    with pytest.raises(ValueError, match="needs bpe_section_tail"):
        _build(tmp_path, "a", bpe_block_turnover_targets=True)
    with pytest.raises(ValueError, match="needs bpe_section_tail"):
        UKFirmGenerationConfig(bpe_block_turnover_targets=True)
