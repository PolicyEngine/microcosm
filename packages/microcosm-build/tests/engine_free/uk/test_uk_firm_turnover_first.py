"""UK firm turnover-first target design (tier 2, step 3c)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.firm_bpe_coverage import (
    read_uk_firm_bpe_coverage_source,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_turnover_first import (
    UK_FIRM_TURNOVER_FIRST_UNPINNED_SECTIONS,
)
from microcosm.build.uk_runtime.firm_vat_mix import uk_firm_vat_mix_liability
from microcosm.calibrate.solve import (
    FREE_MASS,
    default_target_loss_scales,
    solve_constraint_system,
)
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
BPE = FIXTURES / "firm_bpe_2025"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
SUT = FIXTURES / "firm_sut_industry_2024"
MIX = FIXTURES / "firm_vat_composition_2024"
CONSUMPTION = FIXTURES / "firm_supply_use_2024"
BAND = "hmrc_vat_liability/"
TOP = "Greater_than_£10m"


class _Paper:
    """Test rules: the mix double where the candidate table carries the mix,
    else the paper formula."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        if "firm_zero_rated_supplies" in firms:
            liability = uk_firm_vat_mix_liability(firms)
        else:
            liability = 0.20 * (
                firms["firm_turnover"].to_numpy(np.float64)
                - firms["firm_input_costs"].to_numpy(np.float64)
            )
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=liability,
            provenance={"rules": "paper or mix test double"},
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


def _build(tmp_path, name, **kwargs):
    rules = _Paper()
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / name,
        rules=rules,
        config=_config(rules),
        sut_industry_dir=SUT,
        sut_input_ratio=True,
        **kwargs,
    )


TAIL = {"bpe_coverage_dir": BPE, "bpe_section_tail": True}


def test_the_default_build_never_enters_turnover_first(tmp_path, monkeypatch) -> None:
    # R1: with the flag off neither helper runs and nothing new is recorded.
    import microcosm.build.uk_runtime.firm_generation as generation

    def _refuse(*args, **kwargs):
        raise AssertionError("a step-3c helper ran on a default build")

    monkeypatch.setattr(generation, "check_uk_firm_turnover_first", _refuse)
    monkeypatch.setattr(generation, "uk_firm_turnover_first_record", _refuse)
    built = _build(tmp_path, "default")
    assert built["result"].turnover_first is None
    assert "uk_firm_turnover_first" not in built["receipt"]
    assert "turnover_first" not in built["receipt"]["config"]
    weights = built["result"].calibration.target_loss_weights
    names = built["result"].target_diagnostics["target_name"]
    assert (weights[names.str.startswith(BAND).to_numpy()] == 2.0).all()


def test_turnover_first_refuses_what_it_cannot_take(tmp_path) -> None:
    # R2.
    rules = _Paper()
    tail = read_uk_firm_bpe_coverage_source(BPE, ATTRIBUTES)
    with pytest.raises(ValueError, match="needs bpe_section_tail"):
        _config(rules, turnover_first=True)
    with pytest.raises(ValueError, match="needs bpe_block_turnover_targets"):
        _config(rules, turnover_first=True, bpe_section_tail=tail)
    paired = {
        "turnover_first": True,
        "bpe_section_tail": tail,
        "bpe_block_turnover_targets": True,
    }
    with pytest.raises(ValueError, match="calibrate_vat_liability_sector"):
        _config(rules, calibrate_vat_liability_sector=True, **paired)
    with pytest.raises(ValueError, match="vat_bands_exclude_o"):
        _config(rules, vat_bands_exclude_o="top_band", **paired)
    with pytest.raises(ValueError, match="turnover_first needs bpe_section_tail"):
        _build(tmp_path, "a", turnover_first=True)
    with pytest.raises(ValueError, match="vat_bands_exclude_o"):
        _build(
            tmp_path, "b", turnover_first=True, vat_bands_exclude_o="top_band", **TAIL
        )


def test_band_rows_are_checks_and_nothing_else_moves(tmp_path) -> None:
    # R3: against 3b's cell C with O in, only the band rows' loss weight moves.
    cell_c = _build(tmp_path, "c", bpe_block_turnover_targets=True, **TAIL)
    first = _build(tmp_path, "t", turnover_first=True, **TAIL)
    c_diag = cell_c["result"].target_diagnostics
    t_diag = first["result"].target_diagnostics
    pd.testing.assert_series_equal(c_diag["target_name"], t_diag["target_name"])
    np.testing.assert_array_equal(c_diag["target"], t_diag["target"])
    np.testing.assert_array_equal(
        c_diag["initial_estimate"], t_diag["initial_estimate"]
    )
    bands = t_diag["target_name"].str.startswith(BAND).to_numpy()
    c_weights = cell_c["result"].calibration.target_loss_weights
    t_weights = first["result"].calibration.target_loss_weights
    assert bands.sum() == 6 and (t_weights[bands] == 0.0).all()
    np.testing.assert_array_equal(c_weights[~bands], t_weights[~bands])
    assert t_diag.loc[bands, "target"].sum() / 1000.0 == pytest.approx(180_380.0)

    record = first["receipt"]["uk_firm_turnover_first"]
    assert record["target_loss_weights"]["hmrc_vat_liability"] == 0.0
    assert record["target_loss_weights"]["dbt_bpe_turnover"] == 2.0
    checks = record["vat_check_rows"]
    assert checks[TOP]["target_o_in_gbp_million"] == pytest.approx(132_800.0)
    assert checks[TOP]["target_o_out_gbp_million"] == pytest.approx(144_400.0)
    blocks = first["receipt"]["uk_firm_bpe_coverage"]["blocks"]
    assert set(record["block_turnover"]) == {
        k for k, v in blocks.items() if v["pinned"]
    }
    assert set(record["unpinned_section_turnover"]) == set(
        UK_FIRM_TURNOVER_FIRST_UNPINNED_SECTIONS
    )
    assert first["receipt"]["config"]["turnover_first"] is True


def test_zero_weight_band_rows_match_dropped_rows(tmp_path, monkeypatch) -> None:
    # R4: the band rows at loss weight 0 against the same solve without them.
    import microcosm.build.uk_runtime.firm_generation as generation

    original = generation.solve_firm_weights
    seen = {}

    def _both(config, target_matrix, target_values, layout, *, initial_weights=None):
        result = original(
            config,
            target_matrix,
            target_values,
            layout,
            initial_weights=initial_weights,
        )
        keep = result.target_loss_weights > 0
        matrix = generation._as_float32_csr(target_matrix)[keep]
        targets = np.asarray(target_values, dtype=np.float64)[keep]
        dropped, _ = solve_constraint_system(
            matrix,
            targets,
            np.asarray(initial_weights, dtype=np.float64),
            target_loss_weights=result.target_loss_weights[keep],
            target_loss_scales=default_target_loss_scales(targets),
            target_loss_cap=config.target_loss_cap,
            mass=FREE_MASS,
            max_weight_ratio=config.max_weight_ratio,
            epochs=config.n_iterations,
            learning_rate=config.learning_rate,
            seed=config.seed,
        )
        seen["kept"], seen["dropped"] = int((~keep).sum()), dropped
        seen["zero"] = result.weights.detach().cpu().numpy().astype(np.float64)
        return result

    monkeypatch.setattr(generation, "solve_firm_weights", _both)
    _build(tmp_path, "t", turnover_first=True, **TAIL)
    assert seen["kept"] == 6
    zero, dropped = seen["zero"], np.asarray(seen["dropped"], dtype=np.float64)
    assert np.max(np.abs(zero - dropped) / np.maximum(np.abs(dropped), 1e-12)) <= 1e-5


def test_weights_do_not_depend_on_the_rule(tmp_path) -> None:
    # R5: under turnover_first the mix changes liability, not weights.
    common = {"consumption_dir": CONSUMPTION, "turnover_first": True, **TAIL}
    paper = _build(tmp_path, "paper", **common)
    mix = _build(tmp_path, "mix", vat_mix_dir=MIX, vat_mix=True, **common)
    a, b = paper["result"].firms, mix["result"].firms
    np.testing.assert_array_equal(a["firm_weight"], b["firm_weight"])
    assert not np.array_equal(a["vat_liability_k"], b["vat_liability_k"])


def test_the_flag_turns_the_block_targets_on(tmp_path) -> None:
    built = _build(tmp_path, "t", turnover_first=True, **TAIL)
    config = built["result"].config
    assert config.turnover_first and config.bpe_block_turnover_targets
    assert dataclasses.replace(config).turnover_first
