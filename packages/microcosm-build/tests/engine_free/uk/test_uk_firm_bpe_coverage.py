"""UK firm turnover coverage from DBT BPE 2025 Table 5 (tier 2, step 3)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.firm_bpe_coverage import (
    UK_FIRM_BPE_TAIL_CAP_K,
    UK_FIRM_BPE_TAIL_FLOOR_K,
    apply_uk_firm_bpe_section_tail,
    read_uk_firm_bpe_coverage_source,
    truncated_pareto_mean,
    truncated_pareto_slice_means,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
BPE = FIXTURES / "firm_bpe_2025"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
SUT = FIXTURES / "firm_sut_industry_2024"
LOW, HIGH = UK_FIRM_BPE_TAIL_FLOOR_K, UK_FIRM_BPE_TAIL_CAP_K


def _source():
    return read_uk_firm_bpe_coverage_source(BPE, ATTRIBUTES)


def test_section_bands_match_provenance_and_table_1() -> None:
    provenance = json.loads((BPE / "firm_bpe_2025.provenance.json").read_text())
    entry = provenance["files"]["bpe_section_bands.csv"]
    data = (BPE / "bpe_section_bands.csv").read_bytes()
    assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    bands = pd.read_csv(BPE / "bpe_section_bands.csv", dtype=str)
    size = pd.read_csv(BPE / "bpe_size_bands.csv", dtype=str)
    whole = bands[bands["block"] == "ALL"].set_index("size_band")
    table_1 = size[size["table"] == "Table 1"].set_index("size_band")
    # R1: Table 5's All Industries block is Table 1's private sector.
    for band in ("All businesses", "All employers", "1", "2 to 4", "250 to 499"):
        assert (
            whole.loc[band, "turnover_million"] == table_1.loc[band, "turnover_million"]
        )
    assert bands.loc[bands["block"] == "K", "flag"].eq("[x]").all()
    assert "O" not in set(bands["block"])


def test_targets_and_eligibility_follow_the_pre_registration() -> None:
    blocks = _source().blocks
    # Eligibility is tested before alpha: A is eligible here, and a build may
    # still leave it unpinned when its solved alpha falls outside [0.3, 3].
    pinnable = set(blocks.index[blocks["eligible"].astype(bool)])
    assert pinnable == {"A", "BDE", "C", "F", "G", "H", "I", "J", "L", "M", "N"}
    assert not blocks.loc["K", "published"]
    for block in ("P", "Q", "R", "S"):
        assert float(blocks.loc[block, "non_private_share"]) > 0.10
    # C: all businesses less unregistered no-employee businesses, in £k.
    assert float(blocks.loc["C", "target_k"]) == pytest.approx((750392 - 5268) * 1000)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.7])
def test_slice_means_reproduce_the_truncated_pareto_mean(alpha) -> None:
    shares = np.array([0.1, 0.25, 0.4, 0.25])
    means = truncated_pareto_slice_means(shares, alpha, LOW, HIGH)
    assert np.all(np.diff(means) > 0)
    assert np.dot(shares, means) == pytest.approx(
        truncated_pareto_mean(alpha, LOW, HIGH), rel=1e-9
    )
    assert LOW <= means[0] and means[-1] <= HIGH


def test_tail_pins_each_block_and_keeps_input_ratios() -> None:
    source = _source()
    rng = np.random.default_rng(0)
    sections = np.array(["C"] * 300 + ["Q"] * 50)
    turnover = np.where(
        rng.random(350) < 0.2,
        rng.uniform(LOW, 50_000.0, 350),
        rng.uniform(10, 4999, 350),
    )
    inputs = turnover * 0.6
    weights = rng.uniform(5.0, 40.0, 350)
    new_turnover, new_inputs, record = apply_uk_firm_bpe_section_tail(
        turnover, inputs, sections, weights, source
    )
    c = sections == "C"
    assert record["C"]["pinned"]
    assert np.dot(weights[c], new_turnover[c]) == pytest.approx(
        float(source.blocks.loc["C", "target_k"]), rel=1e-6
    )
    assert 0.3 <= record["C"]["alpha"] <= 3.0
    # Without step 1, rows below £5m and unpinned blocks keep their draws, and
    # ratios are kept.
    below = turnover < LOW
    np.testing.assert_array_equal(new_turnover[below], turnover[below])
    q = sections == "Q"
    np.testing.assert_array_equal(new_turnover[q], turnover[q])
    np.testing.assert_allclose(new_inputs / new_turnover, 0.6)


def test_a_block_already_above_its_target_is_not_pinned() -> None:
    # The alpha rule: open-band rows whose target mean is £6m (default £40m)
    # need alpha 6, above 3, so the block keeps its draw.
    source = _source()
    sections = np.array(["A"] * 100)
    turnover = np.full(100, 40_000.0)
    weights = np.full(100, float(source.blocks.loc["A", "target_k"]) / 100 / 6_000.0)
    new_turnover, _, record = apply_uk_firm_bpe_section_tail(
        turnover, turnover * 0.5, sections, weights, source
    )
    assert bool(source.blocks.loc["A", "eligible"])
    assert not record["A"]["pinned"]
    assert record["A"]["alpha"] == pytest.approx(6.0, rel=1e-3)
    np.testing.assert_array_equal(new_turnover, turnover)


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


def test_build_with_the_tail_keeps_rows_and_pins_blocks(tmp_path) -> None:
    off = _build(tmp_path, "off")
    on = _build(tmp_path, "on", bpe_coverage_dir=BPE, bpe_section_tail=True)
    a, b = off["result"].firms, on["result"].firms
    for column in ("firm_id", "source_firm_id", "sic_code", "base_weight"):
        pd.testing.assert_series_equal(a[column], b[column], check_exact=True)
    blocks = on["receipt"]["uk_firm_bpe_coverage"]["blocks"]
    pinned = {k for k, v in blocks.items() if v["pinned"]}
    assert {"C", "G", "J"} <= pinned
    for block in pinned:
        entry = blocks[block]
        assert entry["pre_solve_gbp_million"] == pytest.approx(
            entry["target_gbp_million"], rel=0.005
        ), block
    assert "post_solve_gbp_million" in blocks["C"]
    assert on["receipt"]["uk_firm_bpe_coverage"]["sut_recentring"] is not None
    assert on["receipt"]["inputs"]["bpe_coverage"]
    assert "uk_firm_bpe_coverage" not in off["receipt"]
    assert "bpe_coverage" not in off["receipt"]["inputs"]
    assert "bpe_section_tail" not in off["receipt"]["config"]


def test_the_default_build_never_draws_the_tail(tmp_path, monkeypatch) -> None:
    # R4: with the flag off the tail is never called, and the default call and
    # an explicit off agree bit for bit. That the default equals the code
    # before this step rests on the paper-parity and build tests.
    import microcosm.build.uk_runtime.firm_generation as generation

    def _refuse(*args, **kwargs):
        raise AssertionError("the BPE tail ran on a default build")

    monkeypatch.setattr(generation, "apply_uk_firm_bpe_section_tail", _refuse)
    default = _build(tmp_path, "default")
    explicit = _build(
        tmp_path, "explicit", bpe_coverage_dir=None, bpe_section_tail=False
    )
    a, b = default["result"].firms, explicit["result"].firms
    for column in ("firm_id", "annual_turnover_k", "annual_input_k", "firm_weight"):
        pd.testing.assert_series_equal(a[column], b[column], check_exact=True)
    assert default["result"].bpe_section_tail is None


def test_the_tail_needs_its_directory_and_refuses_bpe_turnover(tmp_path) -> None:
    with pytest.raises(ValueError, match="go together"):
        _build(tmp_path, "a", bpe_section_tail=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        _build(
            tmp_path,
            "b",
            bpe_coverage_dir=BPE,
            bpe_section_tail=True,
            bpe_turnover=True,
        )
