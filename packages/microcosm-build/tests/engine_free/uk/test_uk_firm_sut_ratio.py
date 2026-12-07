"""UK firm input ratios centred on the ONS Supply and Use Tables (tier 2, step 1)."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import (
    UKFirmGenerationConfig,
    generate_input_values,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_sut_ratio import (
    UK_FIRM_SUT_ASSUMED_SECTIONS,
    read_uk_firm_sut_source,
    sut_centred_input_ratios,
    uk_firm_sut_cost_checks,
    uk_firm_sut_input_ratio_fit,
)
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
SUT = FIXTURES / "firm_sut_industry_2024"
PROCESSED = FIXTURES / "firm_2024_25"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
TOOL = paths_for("microcosm-build").repository / "tools" / "build_uk_firms.py"


def test_provenance_hashes_match_the_fixture() -> None:
    provenance = json.loads((SUT / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["source"]["sha256"].startswith("716c9e02")
    for name, entry in provenance["files"].items():
        data = (SUT / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], name
        assert len(data) == entry["bytes"]


def test_industry_accounts_reproduce_the_published_totals() -> None:
    with (SUT / "sut_industry_accounts.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 103
    totals = {
        key: sum(int(row[key]) for row in rows)
        for key in (
            "output_basic_prices",
            "intermediate_consumption",
            "compensation_of_employees",
            "gross_operating_surplus_mixed_income",
        )
    }
    assert totals == {
        "output_basic_prices": 5_014_582,
        "intermediate_consumption": 2_392_003,
        "compensation_of_employees": 1_415_893,
        "gross_operating_surplus_mixed_income": 1_179_853,
    }
    assert [row["industry_code"] for row in rows if row["imputed_rent"] == "true"] == [
        "L68A"
    ]


def test_section_targets_exclude_imputed_rent_and_scale_trade() -> None:
    source = read_uk_firm_sut_source(SUT)
    targets = source.target_input_ratio
    # L without imputed rent: 65,127 / 163,767.
    assert targets["L"] == pytest.approx(65_127 / 163_767)
    assert "T" not in targets
    assert source.phi["G"] == pytest.approx(0.2236, abs=1e-4)
    assert targets["G"] == pytest.approx(0.878, abs=1e-3)
    assert all(source.phi[s] == 1.0 for s in targets if s != "G")
    assert source.margins["margin_rate"] == pytest.approx(423_691 / 1_993_949)


def test_centring_hits_each_section_target() -> None:
    source = read_uk_firm_sut_source(SUT)
    rng = np.random.default_rng(0)
    sections = np.array(["C"] * 500 + ["G"] * 500 + ["T"] * 10 + ["M"] * 40)
    raw = 0.2 + rng.beta(4, 2, len(sections)) * 0.6 + rng.normal(0, 0.15, len(sections))
    turnover = rng.lognormal(4, 1.5, len(sections))
    turnover[:5] = 0.0
    ratios, record = sut_centred_input_ratios(raw, turnover, sections, source)
    for section in ("C", "G", "M"):
        rows = (sections == section) & (turnover > 0)
        achieved = np.dot(turnover[rows], ratios[rows]) / turnover[rows].sum()
        assert achieved == pytest.approx(source.target_input_ratio[section], abs=1e-6)
        assert record[section]["achieved_input_ratio"] == pytest.approx(
            source.target_input_ratio[section], abs=1e-6
        )
    # No centre for T: the paper's clamped ratio.
    t = sections == "T"
    np.testing.assert_array_equal(ratios[t], np.clip(raw[t], 0.1, 0.95))
    assert "T" not in record
    assert record["G"]["phi"] == pytest.approx(source.phi["G"], abs=1e-6)


def test_flag_off_draw_is_bit_identical_and_flag_on_reuses_the_draws() -> None:
    """The default call and an explicit ``None`` agree, and the flag draws the
    same random numbers. That the flag-off path equals the code before this
    change rests on the parity and build tests, which pin the default build."""
    sic = torch.tensor([47] * 200 + [10] * 200, dtype=torch.int64)
    turnover = torch.linspace(1.0, 900.0, 400, dtype=torch.float32)
    torch.manual_seed(5)
    base = generate_input_values(turnover, sic)
    torch.manual_seed(5)
    again = generate_input_values(turnover, sic, sut_input_ratio=None)
    assert torch.equal(base, again)
    record: dict = {}
    torch.manual_seed(5)
    centred = generate_input_values(
        turnover, sic, sut_input_ratio=read_uk_firm_sut_source(SUT), record=record
    )
    after = torch.rand(1)
    torch.manual_seed(5)
    generate_input_values(turnover, sic)
    # Same random stream consumed either way.
    assert torch.equal(after, torch.rand(1))
    assert not torch.equal(base, centred)
    assert set(record["sections"]) == {"C", "G"}


def test_fit_and_cost_checks_report_by_section() -> None:
    source = read_uk_firm_sut_source(SUT)
    sections = np.array(["C", "C", "Q"])
    turnover = np.array([100.0, 300.0, 50.0])
    inputs = turnover * np.array([0.6, 0.7, 0.4])
    weights = np.array([1.0, 1.0, 2.0])
    fit = uk_firm_sut_input_ratio_fit(turnover, inputs, weights, sections, source)
    c = fit.set_index("section").loc["C"]
    assert c["model_input_ratio"] == pytest.approx((60 + 210) / 400)
    assert fit.set_index("section").loc["Q", "assumed"]
    assert "Q" in UK_FIRM_SUT_ASSUMED_SECTIONS
    checks = uk_firm_sut_cost_checks(
        turnover,
        inputs,
        np.array([20.0, 60.0, 30.0]),
        weights,
        sections,
        source,
        wages_to_compensation=0.8,
    )
    row = checks.set_index("section").loc["C"]
    assert row["model_compensation_share"] == pytest.approx(100 / 400)
    assert row["model_surplus_share"] == pytest.approx((400 - 270 - 100) / 400)


class _StandardRateDouble:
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


def _config(rules) -> UKFirmGenerationConfig:
    return UKFirmGenerationConfig(
        seed=42,
        n_iterations=20,
        sample_window_fraction=0.02,
        sample_tail_fraction=0.005,
        firm_rules=rules,
    ).with_vintage("2024-25")


def test_build_with_the_flag_records_the_fit(tmp_path) -> None:
    rules = _StandardRateDouble()
    built = build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path,
        rules=rules,
        config=_config(rules),
        sut_industry_dir=SUT,
        sut_input_ratio=True,
    )
    receipt = built["receipt"]
    record = receipt["uk_firm_sut_input_ratio"]
    assert receipt["inputs"]["sut_industry"]
    assert receipt["config"]["sut_input_ratio"] == receipt["inputs"]["sut_industry"]
    for section, entry in record["sections"].items():
        # Pre-thinning, unit weights: the bisection hits the target.
        assert entry["achieved_input_ratio"] == pytest.approx(
            entry["target_input_ratio"], abs=1e-5
        ), section
    assert {row["section"] for row in record["solved_fit"]} <= set(
        record["target_input_ratio"]
    )


def test_flag_and_directory_go_together(tmp_path) -> None:
    rules = _StandardRateDouble()
    for kwargs in ({"sut_input_ratio": True}, {"sut_industry_dir": SUT}):
        with pytest.raises(ValueError, match="go together"):
            build_uk_firm_dataset(
                processed_dir=PROCESSED,
                attributes_dir=ATTRIBUTES,
                output_dir=tmp_path,
                rules=rules,
                config=_config(rules),
                **kwargs,
            )


def _load_tool():
    name = "build_uk_firms"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_tool_passes_the_sut_flags_to_the_build(tmp_path, monkeypatch) -> None:
    tool = _load_tool()
    seen: dict = {}

    def fake_build(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop after argument parsing")

    monkeypatch.setattr(tool, "build_uk_firm_dataset", fake_build)
    common = [
        "--processed-dir",
        str(PROCESSED),
        "--attributes-dir",
        str(ATTRIBUTES),
        "--out-dir",
        str(tmp_path),
        "--rules",
        "policyengine-uk",
    ]
    with pytest.raises(RuntimeError, match="stop after"):
        tool.main([*common, "--sut-industry-dir", str(SUT), "--sut-input-ratio"])
    assert seen["sut_input_ratio"] is True
    assert seen["sut_industry_dir"] == SUT
    seen.clear()
    with pytest.raises(RuntimeError, match="stop after"):
        tool.main(common)
    assert seen["sut_input_ratio"] is False
    assert seen["sut_industry_dir"] is None


def test_an_unreachable_target_is_refused() -> None:
    source = read_uk_firm_sut_source(SUT)
    sections = np.array(["G"] * 50)
    turnover = np.ones(50)
    # Trade's reachable range is about [0.80, 0.99]; a raw draw cannot move
    # past the clamp, so a target outside it must fail loudly.
    unreachable = dataclasses.replace(
        source, target_input_ratio={**source.target_input_ratio, "G": 0.5}
    )
    with pytest.raises(ValueError, match="out of the draw's reach"):
        sut_centred_input_ratios(np.full(50, 0.6), turnover, sections, unreachable)


def test_flag_on_and_off_keep_the_same_rows_and_employment(tmp_path) -> None:
    rules = _StandardRateDouble()
    off = build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / "off",
        rules=rules,
        config=_config(rules),
    )
    on = build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / "on",
        rules=rules,
        config=_config(rules),
        sut_industry_dir=SUT,
        sut_input_ratio=True,
    )
    a, b = off["result"].firms, on["result"].firms
    for column in ("source_firm_id", "sic_code", "annual_turnover_k", "employment"):
        pd.testing.assert_series_equal(a[column], b[column], check_exact=True)
    pd.testing.assert_series_equal(a["base_weight"], b["base_weight"], check_exact=True)
    assert not np.array_equal(a["annual_input_k"], b["annual_input_k"])
    receipt = off["receipt"]
    assert "uk_firm_sut_input_ratio" not in receipt
    assert "sut_industry" not in receipt["inputs"]
    assert "sut_input_ratio" not in receipt["config"]
