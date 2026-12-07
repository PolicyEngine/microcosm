"""UK firm VAT purchase and sales mix from the Supply and Use Tables (tier 2, step 2)."""

from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_sut_ratio import read_uk_firm_sut_source
from microcosm.build.uk_runtime.firm_vat_composition import UK_FIRM_VAT_ABS_FILE
from microcosm.build.uk_runtime.firm_vat_mix import (
    UK_FIRM_VAT_MIX_SUPPLY_COLUMNS,
    compose_uk_firm_vat_mix,
    read_uk_firm_vat_mix_source,
    uk_firm_vat_mix_liability,
    uk_firm_vat_recovery_share,
)
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
MIX = FIXTURES / "firm_vat_composition_2024"
CONSUMPTION = FIXTURES / "firm_supply_use_2024"
SUT = FIXTURES / "firm_sut_industry_2024"
PROCESSED = FIXTURES / "firm_2024_25"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"


def _source():
    return read_uk_firm_vat_mix_source(MIX, CONSUMPTION, SUT)


def test_the_mix_reads_no_abs_file(tmp_path) -> None:
    # R2: a copy of the fixture without its ABS table builds the same mix.
    copy = tmp_path / "mix"
    shutil.copytree(MIX, copy)
    (copy / UK_FIRM_VAT_ABS_FILE).unlink()
    pd.testing.assert_frame_equal(
        read_uk_firm_vat_mix_source(copy, CONSUMPTION, SUT).shares, _source().shares
    )


def test_the_treatment_table_is_pinned(tmp_path) -> None:
    # R3: any change to the treatment table refuses to build.
    copy = tmp_path / "mix"
    shutil.copytree(MIX, copy)
    path = copy / "vat_product_treatment.csv"
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    # Keep provenance consistent, so only the pin can refuse it.
    provenance_path = copy / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["files"]["vat_product_treatment.csv"]["sha256"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    with pytest.raises(ValueError, match="pre-registered"):
        read_uk_firm_vat_mix_source(copy, CONSUMPTION, SUT)


def test_shares_sum_to_one_and_cover_every_section() -> None:
    shares = _source().shares
    np.testing.assert_allclose(
        shares[["standard", "reduced", "zero", "exempt"]].sum(axis=1), 1.0, atol=1e-9
    )
    assert set("ABCDEFGHIJKLMNOPQRST") <= set(shares.index)
    assert (shares["input_vat_rate"].between(0.0, 0.2)).all()


def test_trade_is_built_on_the_sut_with_a_small_positive_net_rate() -> None:
    source = _source()
    g = source.shares.loc["G"]
    # Domestic demand only: motor standard, wholesale and retail goods mixes.
    assert g["exempt"] == 0.0
    assert g["standard"] == pytest.approx(0.8345, abs=1e-3)
    assert g["zero"] == pytest.approx(0.1655, abs=1e-3)
    weights = [source.trade[f"weight_CPA_G4{d}"] for d in (5, 6, 7)]
    assert weights == pytest.approx([0.153, 0.445, 0.402], abs=1e-3)
    assert source.trade["sale_rate"] == pytest.approx(0.1669, abs=1e-4)
    assert g["input_vat_rate"] == pytest.approx(0.1674, abs=1e-4)
    # R1: at step 1's trade input ratio the net rate lies in (0, 0.0244].
    ratio = read_uk_firm_sut_source(SUT).target_input_ratio["G"]
    net = 0.20 * g["standard"] + 0.05 * g["reduced"] - g["input_vat_rate"] * ratio
    assert 0.0 < net <= 0.0244
    assert net == pytest.approx(0.0200, abs=5e-4)


def test_compose_splits_turnover_and_prices_inputs() -> None:
    source = _source()
    candidates = pd.DataFrame(
        {
            "firm_id": [1, 2],
            "firm_turnover": [1000.0, 500.0],
            "firm_input_costs": [600.0, 100.0],
            "firm_sic_section": ["Q", "G"],
        }
    )
    composed = compose_uk_firm_vat_mix(candidates, source)
    supplies = composed[list(UK_FIRM_VAT_MIX_SUPPLY_COLUMNS.values())].sum(axis=1)
    np.testing.assert_allclose(supplies, candidates["firm_turnover"])
    assert composed.loc[0, "firm_input_vat"] == pytest.approx(
        600.0 * source.shares.loc["Q", "input_vat_rate"]
    )
    with pytest.raises(ValueError, match="No VAT mix"):
        compose_uk_firm_vat_mix(candidates.assign(firm_sic_section="UNKNOWN"), source)


def test_recovery_share_rounds_as_policyengine_uk_does() -> None:
    share = uk_firm_vat_recovery_share(
        np.array([80.0, 0.0, 0.0, 1.0, 12_341.0, 1_234.1]),
        np.array([20.0, 0.0, 50.0, 0.0, 87_659.0, 8_765.9]),
        np.array([10.0, 10.0, 10.0, 10.0, 6_000_000.0, 10.0]),
    )
    # Whole percent, rounded up (0.12341 -> 0.13, not 0.12); 1 with no
    # supplies; 0 when wholly exempt; four decimals above £400k of monthly
    # input VAT (0.12341 -> 0.1235).
    np.testing.assert_allclose(share, [0.80, 1.0, 0.0, 1.0, 0.1235, 0.13])


def test_liability_double_applies_rates_and_recovery() -> None:
    table = pd.DataFrame(
        {
            "firm_standard_rated_supplies": [100.0],
            "firm_reduced_rated_supplies": [40.0],
            "firm_zero_rated_supplies": [10.0],
            "firm_exempt_supplies": [50.0],
            "firm_input_vat": [20.0],
        }
    )
    # Recovery 150 / 200 = 0.75.
    assert uk_firm_vat_mix_liability(table)[0] == pytest.approx(
        20.0 + 2.0 - 20.0 * 0.75
    )


class _MixDouble:
    """Test rules: the mix double where the candidate table carries the mix."""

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
            provenance={"rules": "mix test double"},
        )


def _config(rules) -> UKFirmGenerationConfig:
    return UKFirmGenerationConfig(
        seed=42,
        n_iterations=20,
        sample_window_fraction=0.02,
        sample_tail_fraction=0.005,
        firm_rules=rules,
    ).with_vintage("2024-25")


def _build(tmp_path, name, **kwargs):
    rules = _MixDouble()
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / name,
        rules=rules,
        config=_config(rules),
        **kwargs,
    )


def test_build_with_the_mix_records_it_and_keeps_the_rows(tmp_path) -> None:
    common = {
        "consumption_dir": CONSUMPTION,
        "sut_industry_dir": SUT,
        "sut_input_ratio": True,
    }
    off = _build(tmp_path, "off", **common)
    on = _build(tmp_path, "on", **common, vat_mix_dir=MIX, vat_mix=True)
    a, b = off["result"].firms, on["result"].firms
    for column in ("source_firm_id", "annual_turnover_k", "annual_input_k"):
        pd.testing.assert_series_equal(a[column], b[column], check_exact=True)
    assert not np.array_equal(a["vat_liability_k"], b["vat_liability_k"])
    record = on["receipt"]["uk_firm_vat_mix"]
    assert set(record["sections"]) >= {"C", "G", "Q"}
    assert on["receipt"]["inputs"]["vat_mix"]
    assert "uk_firm_vat_mix" not in off["receipt"]
    assert "vat_mix" not in off["receipt"]["inputs"]
    assert "vat_mix" not in off["receipt"]["config"]


def test_the_mix_needs_its_prerequisites(tmp_path) -> None:
    with pytest.raises(ValueError, match="go together"):
        _build(tmp_path, "a", vat_mix=True)
    with pytest.raises(ValueError, match="needs consumption_dir"):
        _build(tmp_path, "b", vat_mix_dir=MIX, vat_mix=True)
