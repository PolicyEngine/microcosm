"""Synthetic return wages, shared limits and base replay."""

import json
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest
from policyengine_us import Simulation

from microcosm.build.us_runtime import retirement_contributions as retirement
from microcosm.build.us_runtime.puf_wages import (
    GROSS_WAGE,
    RETURN_WAGE,
    restore_puf_wages,
)
from test_support.microcosm_build.us_puf_support import _minimal_us_frame
from tools import build_us_puf_support_base as builder


def _returns():
    return _minimal_us_frame().with_columns(
        "person",
        person_support_clone_index=[1, 1, 1],
        person_support_channel=["puf_tax_detail"] * 3,
        employment_income_before_lsr=[55_000, 160_000, 100],
        age=[49, 40, 50],
        traditional_401k_contributions_desired=[5_000, 0, 40_000],
        roth_401k_contributions_desired=[0, 11_500, 0],
        traditional_403b_contributions_desired=[0, 23_000, 0],
        roth_403b_contributions_desired=[0, 11_500, 0],
    )


def test_joint_return_and_catch_up_match_engine():
    frame, receipt = restore_puf_wages(_returns(), 2024)
    person = frame.table("person")
    np.testing.assert_array_equal(person[GROSS_WAGE], [60_000, 171_500, 30_600])
    assert receipt["amount_added"] == 47_000
    assert receipt["people"] == 3
    assert set(receipt["input_sha256"]) == {
        RETURN_WAGE,
        "person_id",
        "person_support_clone_index",
        "person_support_channel",
        "tax_unit_role_input",
        "age",
        "traditional_401k_contributions_desired",
        "traditional_403b_contributions_desired",
        "roth_401k_contributions_desired",
        "roth_403b_contributions_desired",
    }
    again, replay = restore_puf_wages(frame, 2024)
    pd.testing.assert_frame_equal(again.table("person"), person)
    assert replay == receipt
    people = {
        str(i): {
            key: {"2024": int(value)}
            for key, value in row.items()
            if key in ("age", GROSS_WAGE) or key.endswith("_desired")
        }
        for i, row in person.iterrows()
    }
    sim = Simulation(
        situation={
            "people": people,
            "tax_units": {
                "joint": {"members": ["0", "1"]},
                "single": {"members": ["2"]},
            },
            "households": {"household": {"members": list(people)}},
        }
    )
    np.testing.assert_allclose(
        sim.calculate("irs_employment_income", 2024),
        person[RETURN_WAGE],
        atol=0.005,
        rtol=0,
    )
    np.testing.assert_array_equal(
        sim.calculate("payroll_tax_gross_wages", 2024), person[GROSS_WAGE]
    )
    np.testing.assert_array_equal(
        sim.calculate("taxable_earnings_for_social_security", 2024),
        [60_000, 168_600, 30_600],
    )


def test_survey_dependent_zero_and_roth_only():
    frame = _returns().with_columns(
        "person",
        person_support_clone_index=[0, 1, 1],
        person_support_channel=["asec", "puf_tax_detail", "puf_tax_detail"],
        tax_unit_role_input=["HEAD", "DEPENDENT", "HEAD"],
        employment_income_before_lsr=[55_000, 160_000, 0],
    )
    result, receipt = restore_puf_wages(frame, 2024)
    assert receipt["people"] == receipt["amount_added"] == 0
    np.testing.assert_array_equal(
        result.table("person")[GROSS_WAGE], [55_000, 160_000, 0]
    )
    roth = _returns().with_columns(
        "person", traditional_403b_contributions_desired=[0] * 3
    )
    result, changed = restore_puf_wages(roth, 2024)
    assert result.table("person")[GROSS_WAGE].iloc[1] == 160_000
    assert changed["people"] == 2


def test_redraw_predicts_from_return_and_replaces_addition(monkeypatch):
    zeros = [0.0] * 3
    frame = _returns().with_columns(
        "person",
        has_esi=[False] * 3,
        is_male=[True] * 3,
        SEMP_VAL=zeros,
        SS_VAL=zeros,
        **{key: zeros for key in retirement.US_LATE_RETIREMENT_PUF_TARGETS},
    )
    base, original = restore_puf_wages(frame, 2024)

    def draw(spec, *, tables, **kwargs):
        source = tables["person"]
        predictor = retirement._PUF_PREDICTOR_PREFIX + "employment_income"
        np.testing.assert_array_equal(source[predictor], source[RETURN_WAGE])
        output = source.copy()
        for key in retirement.US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS:
            output[key] = zeros
        output["traditional_401k_contributions_desired"] = [200, 0, 0]
        return output

    monkeypatch.setattr(retirement, "run_source_stage", draw)
    updated = retirement.with_us_retirement_contribution_inputs(
        base, seed=4, time_period=2024
    ).table("person")
    np.testing.assert_array_equal(
        updated[GROSS_WAGE], [55_200, 175_333.33333333334, 100]
    )
    assert (
        updated.attrs["puf_wage_add_back"]["input_sha256"] != original["input_sha256"]
    )


def test_default_export_matches_original_writer_and_opt_in_persists(tmp_path):
    args = Namespace(target_year=2024, equivalence_deterministic_h5_metadata=True)
    frame = _returns()
    original = tmp_path / "original.h5"
    default = tmp_path / "default.h5"
    enabled = tmp_path / "enabled.h5"
    with builder._without_pytables_leaf_timestamps(True):
        builder.PolicyEngineUSEngine().write_dataset(frame, original, period=2024)
    assert builder._write_policyengine_dataset(args, frame, default) is None
    assert default.read_bytes() == original.read_bytes()
    args.puf_wage_add_back = True
    receipt = builder._write_policyengine_dataset(args, frame, enabled)
    assert receipt["amount_added"] == 47_000
    person = pd.read_hdf(enabled, "person")
    np.testing.assert_array_equal(person[RETURN_WAGE], [55_000, 160_000, 100])
    np.testing.assert_array_equal(person[GROSS_WAGE], [60_000, 171_500, 30_600])


def test_refresh_requires_receipt_and_removes_base_column(tmp_path):
    from tools.build_us_fiscal_refresh_release import _finish_puf_wage_refresh

    original = _returns()
    assert _finish_puf_wage_refresh(original, tmp_path) is original
    base, receipt = restore_puf_wages(original, 2024)
    missing = base.table("person")
    missing.attrs.clear()
    with pytest.raises(ValueError, match="Missing PUF wage receipt"):
        _finish_puf_wage_refresh(base.replace_tables(person=missing), tmp_path)
    release = _finish_puf_wage_refresh(base, tmp_path)
    assert RETURN_WAGE not in release.table("person")
    assert json.loads((tmp_path / "puf_wage_add_back.json").read_text()) == receipt


def test_staged_switch_is_opt_in_and_survives_child_process(monkeypatch):
    setting = "MICROCOSM_US_PUF_WAGE_ADD_BACK"
    monkeypatch.delenv(setting, raising=False)
    argv = [
        "--base-h5",
        "base.h5",
        "--puf-h5",
        "puf.h5",
        "--out",
        "out",
        "--without-block-ladder",
        "--checkpoint-dir",
        "checkpoints",
    ]
    default = builder._parse_args(argv)
    assert not default.puf_wage_add_back
    assert "puf_wage_add_back" not in builder._stage_run_config(default)
    monkeypatch.setenv(setting, "1")
    enabled = builder._parse_args(argv)
    assert builder.child_stage_environment({setting: "1"})[setting] == "1"
    child = builder._parse_args(builder._stage_cli_args(enabled, "qrf_finalization"))
    assert builder._stage_run_config(child)["puf_wage_add_back"] is True
