"""UK firm PAYE RTI check, national (tier 2, step 6a): a report after the solve."""

from __future__ import annotations

import copy
import dataclasses
import shutil

import numpy as np
import pandas as pd
import pytest

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_attributes import (
    UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import (
    EMPLOYMENT_BANDS,
    UKFirmGenerationConfig,
)
from microcosm.build.uk_runtime.firm_paye_rti_check import (
    UK_FIRM_PAYE_RTI_COUNT_GROUPS,
    UK_FIRM_PAYE_RTI_GROUPS,
    uk_firm_paye_rti_reference_counts,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
PAYBILL = FIXTURES / "firm_paybill_2024"
ANCHORS = FIXTURES / "firm_paybill_anchor_2024"
BPE = FIXTURES / "firm_bpe_2025"
KEY = "uk_firm_paye_rti_check"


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


def _build(tmp_path, name, attributes=ATTRIBUTES, **kwargs):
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
        attributes_dir=attributes,
        output_dir=tmp_path / name,
        rules=rules,
        config=config,
        paybill_dir=PAYBILL,
        **kwargs,
    )


def _close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(abs(a), abs(b), 1.0)


def test_the_default_build_never_enters_the_check(tmp_path, monkeypatch) -> None:
    # R1.
    import microcosm.build.uk_runtime.firm_build as firm_build

    def _refuse(*args, **kwargs):
        raise AssertionError("a step-6a helper ran without the flag")

    monkeypatch.setattr(firm_build, "check_uk_firm_paye_rti_check", _refuse)
    monkeypatch.setattr(firm_build, "uk_firm_paye_rti_check_record", _refuse)
    for receipt in (
        _build(tmp_path, "default")["receipt"],
        _build(tmp_path, "anchors", paybill_anchor_dir=ANCHORS)["receipt"],
    ):
        assert KEY not in receipt
        assert "paye_rti_check" not in receipt["inputs"]
        assert not any("rti" in key for key in receipt["config"])
    assert not any(
        field.name == "paye_rti_check"
        for field in dataclasses.fields(UKFirmGenerationConfig)
    )


def test_the_flag_refuses_what_it_cannot_take(tmp_path) -> None:
    # R2.
    with pytest.raises(ValueError, match="paye_rti_check needs paybill_anchor_dir"):
        _build(tmp_path, "a", paye_rti_check=True)
    without_table_12 = tmp_path / "attributes"
    shutil.copytree(ATTRIBUTES, without_table_12)
    (without_table_12 / UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE).unlink()
    with pytest.raises(ValueError, match=UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE):
        _build(
            tmp_path,
            "b",
            attributes=without_table_12,
            paybill_anchor_dir=ANCHORS,
            paye_rti_check=True,
        )


def test_nothing_else_moves(tmp_path) -> None:
    # R3.
    plain = _build(tmp_path, "plain", paybill_anchor_dir=ANCHORS)
    flag = _build(tmp_path, "flag", paybill_anchor_dir=ANCHORS, paye_rti_check=True)
    pd.testing.assert_frame_equal(plain["table"], flag["table"])
    stripped = copy.deepcopy(flag["receipt"])
    del stripped[KEY]
    del stripped["inputs"]["paye_rti_check"]
    assert stripped == plain["receipt"]
    assert flag["receipt"]["inputs"]["paye_rti_check"] == {
        "paybill_anchors.csv": sha256_file(ANCHORS / "paybill_anchors.csv"),
        UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE: sha256_file(
            ATTRIBUTES / UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE
        ),
    }


def test_the_record_adds_up(tmp_path) -> None:
    # R4 and R6 (without bpe_dir).
    built = _build(tmp_path, "flag", paybill_anchor_dir=ANCHORS, paye_rti_check=True)
    receipt, table = built["receipt"], built["table"]
    record = receipt[KEY]
    assert record["status"] == "assumed" and record["role"] == "check"
    assert record["targets"] == "none"
    assert record["band_column"] == "firm_employees"
    national = record["national"]
    totals, anchor = national["totals"], receipt["uk_firm_paybill_anchor"]
    for key in (
        "weighted_paybill_gbp",
        "weighted_employees",
        "paybill_over_ons_d11",
        "paybill_over_paye_rti",
        "employees_over_paye_rti",
    ):
        assert _close(totals[key], anchor[key]), key
    groups = national["groups"]
    assert list(groups) == list(UK_FIRM_PAYE_RTI_GROUPS)
    for key, total in (
        ("weighted_employees", totals["weighted_employees"]),
        ("weighted_paybill_gbp", totals["weighted_paybill_gbp"]),
        ("employees_share_of_paye_rti", totals["employees_over_paye_rti"]),
        ("paybill_share_of_paye_rti", totals["paybill_over_paye_rti"]),
        ("paybill_share_of_ons_d11", totals["paybill_over_ons_d11"]),
    ):
        assert _close(sum(g[key] for g in groups.values()), total), key
    in_frame_row = next(r for r in receipt["uk_firm_paybill_in_frame"] if r["in_frame"])
    framed = [groups[g] for g in UK_FIRM_PAYE_RTI_GROUPS[:3]]
    assert _close(
        sum(g["weighted_employees"] for g in framed), in_frame_row["weighted_employees"]
    )
    assert _close(
        sum(g["weighted_paybill_gbp"] for g in framed),
        in_frame_row["weighted_paybill_gbp"],
    )
    five_six = national["statuses_5_and_6"]
    for key in ("weighted_firms", "weighted_employees", "weighted_paybill_gbp"):
        assert _close(
            five_six["5"][key] + five_six["6"][key],
            groups["in_frame_statuses_5_6"][key],
        )
    counts = record["firm_counts"]
    assert list(counts) == list(UK_FIRM_PAYE_RTI_COUNT_GROUPS)
    for band in (*EMPLOYMENT_BANDS, "total"):
        assert counts["unknown"][band]["model_firms"] == 0.0
        assert _close(
            sum(counts[g][band]["model_firms"] for g in ("1-4", "5-6", "7", "unknown")),
            counts["all"][band]["model_firms"],
        )
    weight = table["firm_weight"].to_numpy(np.float64)
    in_frame = table["in_frame"].to_numpy(bool)
    assert _close(counts["all"]["total"]["model_firms"], float(weight[in_frame].sum()))


def test_with_bpe_the_bands_use_ons_employment(tmp_path) -> None:
    # R6 (with bpe_dir).
    built = _build(
        tmp_path, "bpe", bpe_dir=BPE, paybill_anchor_dir=ANCHORS, paye_rti_check=True
    )
    assert built["receipt"][KEY]["band_column"] == "ons_employment"


def test_the_files_are_pinned() -> None:
    # R5.
    assert sha256_file(ANCHORS / "paybill_anchors.csv") == (
        "f98bc92ae7babc0ada9473f313debc62b1296a8a1e982c7ff8f5eb5dd96539a7"
    )
    assert sha256_file(ATTRIBUTES / UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE) == (
        "26b7e18afa1965eb92a5907d4c119da0de9aa2d4d800bdf329842933cbddb816"
    )
    reference = uk_firm_paye_rti_reference_counts(ATTRIBUTES)
    assert reference.sum(axis=1).to_dict() == {
        "1-4": 2_638_145.0,
        "5-6": 12_470.0,
        "7": 84_000.0,
        "unknown": 0.0,
        "all": 2_734_615.0,
    }
    assert reference["250+"].to_dict() == {
        "1-4": 8_365.0,
        "5-6": 1_940.0,
        "7": 1_105.0,
        "unknown": 0.0,
        "all": 11_410.0,
    }
