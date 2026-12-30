"""Rescore two synthetic releases with the installed US model."""

import json

from test_support.microcosm_build.us_post_export_scoring import _write_engine_h5
from tools import build_us_fiscal_refresh_release as builder
from tools import validate_us_ira_participation as ira


def test_workplace_and_self_employed_participation(tmp_path):
    households = (
        (38, "38105", ((32, 110_000, 40),)),
        (24, "24043", ((40, 0, 40),)),
    )
    inputs = {
        "traditional_ira_contributions_desired": [1000, 1000],
        "self_employment_income_before_lsr": [0, 120_000],
    }
    before = _write_engine_h5(
        builder,
        tmp_path / "before",
        households,
        person_inputs={**inputs, "traditional_401k_contributions_desired": [500, 0]},
    )
    after = _write_engine_h5(
        builder,
        tmp_path / "after",
        households,
        person_inputs={
            **inputs,
            "self_employed_pension_contributions_desired": [0, 500],
        },
    )
    report = ira.validate_ira_participation(
        before_h5=before, after_h5=after, year=2024, maximum_microsim_batch_size=1
    )
    json.dumps(report, allow_nan=False)
    for label in ("before", "after"):
        side = report[label]
        assert side["batches"] == 2
        assert side["traditional_ira_contributions"]["amount_dollars"] == 3_000_000
        assert len(side["benchmark_comparisons"]) == 6
    assert report["before"]["active_share"] == 1 / 3
    assert report["after"]["active_share"] == 2 / 3
    assert report["before"]["traditional_ira_deduction"]["amount_dollars"] == 2_000_000
    assert report["after"]["traditional_ira_deduction"]["amount_dollars"] == 1_000_000
    assert report["after_minus_before"]["traditional_ira_deduction"] == -1_000_000
