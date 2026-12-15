"""The SNAP fill's historical measurement sample and reform invariance."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from microcosm.build.us_runtime import snap_state_take_up as stage
from microcosm.build.us_runtime.population_structure_holdout import (
    SOCIAL_SECURITY_COMPONENTS,
)
from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SIPP_2023_REFERENCE_DECEMBER,
    SNAP_FILL_INCOME_COLUMNS,
    measure_snap_fill_asset_propensity,
    snap_bbce_measurement_state_fips,
    us_snap_unit_fill_propensity,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
    _variable,
)

_CALIFORNIA, _IDAHO, _MICHIGAN = 6, 16, 26


def test_engine_asset_limits_give_the_reference_year_states() -> None:
    builder = _load_builder_module()
    limits = builder._engine_bbce_asset_limits(SIPP_2023_REFERENCE_DECEMBER)
    gross = builder._engine_bbce_gross_limits(SIPP_2023_REFERENCE_DECEMBER)
    states = snap_bbce_measurement_state_fips(limits, gross)

    assert limits["CA"] == math.inf and gross["CA"] == 2
    assert _CALIFORNIA in states
    assert limits["AL"] == math.inf and gross["AL"] == 1.3
    assert 1 not in states
    assert _IDAHO not in states
    # Michigan drops its asset test only in 2023.
    assert _MICHIGAN not in states
    assert _MICHIGAN in snap_bbce_measurement_state_fips(
        builder._engine_bbce_asset_limits("2023-12-01"),
        builder._engine_bbce_gross_limits("2023-12-01"),
    )


def _singles() -> Frame:
    # Low-asset controls plus singles who lose BBCE on the resource test.
    wages = np.r_[0, 5000, 9000, np.arange(10_000, 25_001, 500)]
    ids = np.arange(1, len(wages) + 1)
    entities = ("tax_unit", "family", "marital_unit", "spm_unit", "household")
    tables = {name: pd.DataFrame({f"{name}_id": ids}) for name in entities}
    tables["household"]["state_fips"] = _CALIFORNIA
    tables["spm_unit"]["takes_up_snap_if_eligible"] = True
    tables["person"] = pd.DataFrame(
        {
            "person_id": ids,
            **{f"person_{name}_id": ids for name in entities},
            "age": 42,
            "employment_income_before_lsr": wages,
            "bank_account_assets": np.where(ids <= 3, 0, 8_000),
            "stock_assets": 0,
            "bond_assets": 0,
        }
    )
    return Frame(
        tables, US_SCHEMA, {"household": Weights(np.ones(len(ids)), WeightKind.DESIGN)}
    )


def _joint_table():
    # Distinct factors for all three measured income bands at both asset levels.
    rows = [
        {
            "SSUID": str((bank, income, i)),
            "PNUM": 1,
            "MONTHCODE": 12,
            "ERESIDENCEID": 1,
            "WPFINWGT": 1,
            "TEHC_ST": _CALIFORNIA,
            "THTOTINC": income,
            "TPTRNINC": 0,
            "RHPOV": 1000,
            "RSNAP_YRYN": 1 if i < recipients else 2,
            "TVAL_BANK": bank,
            "TVAL_STMF": 0,
            "TVAL_BOND": 0,
        }
        for bank in (0, 8_000)
        for income, recipients in ((500, 30), (1100, 15), (1500, 5))
        for i in range(30)
    ]
    return measure_snap_fill_asset_propensity(
        pd.DataFrame(rows), measurement_state_fips=[_CALIFORNIA]
    )


def test_snap_fill_draw_and_fixed_mask_flags_are_invariant_to_bbce_reform(monkeypatch):
    from policyengine_core.reforms import Reform
    from policyengine_us import Microsimulation

    builder = _load_builder_module()
    monkeypatch.setattr(builder, "PERIOD", 2026)
    frame = _singles()
    propensity = _joint_table()
    targets = (
        _variable(
            "ca",
            ledger_geography_level="state",
            state_fips="06",
            target_role="snap_households",
        ),
    )
    reform = Reform.from_dict(
        {
            "gov.usda.snap.categorical_eligibility": {
                "2026-01-01.2100-12-31": ["ssi", "tanf"]
            }
        },
        country_id="us",
    )

    # Capture the table that actually goes into the manifest operations.
    source_table = stage.us_snap_source_spm_unit_table
    draws = []

    def capture(*args, **kwargs):
        table = source_table(*args, **kwargs)
        draws.append(table["snap_fill_draw"].to_numpy(copy=True))
        return table

    monkeypatch.setattr(stage, "us_snap_source_spm_unit_table", capture)
    common = None
    shares, flags, negative_controls = [], [], []
    for policy in (None, reform):
        sim = Microsimulation(
            dataset=builder._dataset_from_frame(frame, period_only=True),
            reform=policy,
        )
        reported = tuple(f"{name}_reported" for name in SOCIAL_SECURITY_COMPONENTS)
        for column in (*SNAP_FILL_INCOME_COLUMNS, *reported):
            assert sim.tax_benefit_system.variables[column].is_input_variable(), column
        assert (
            sim.tax_benefit_system.parameters(
                "2022-12-01"
            ).gov.usda.snap.min_allotment.maximum_household_size
            == 2
        )
        share = builder._snap_spm_unit_eligibility(
            frame, simulation=sim, benefit_month_share=True
        )
        shares.append(share)
        net = np.asarray(sim.calculate("spm_unit_net_income", 2026, map_to="spm_unit"))
        # Supply the real computed column as a decoy after constructing the
        # simulation. Neither side may use this income to order recipients.
        inputs = frame.with_columns("spm_unit", spm_unit_net_income=net).with_columns(
            "person", SPM_SNAPSUB=np.zeros(len(net))
        )
        builder._with_snap_state_take_up_outputs(
            inputs,
            targets,
            seed=42,
            simulation=sim,
            fill_propensity=propensity,
        )
        if common is None:
            common = dict(
                state_fips=builder._spm_unit_state_fips(inputs),
                seed=42,
                benefit_month_share=share,
                is_snap_eligible=share > 0,
            )
        # Re-run the actual stage with the baseline domain and month weights.
        result, diagnostics = stage.with_us_snap_state_take_up(
            inputs,
            state_targets=builder._snap_state_target_table(targets),
            fill_propensity=us_snap_unit_fill_propensity(inputs, propensity),
            **common,
        )
        assert stage.us_snap_state_take_up_gate(diagnostics).passed
        flags.append(result.table("spm_unit")["takes_up_snap_if_eligible"].to_numpy())
        # Negative control on singles. Substituting engine net income for the
        # only reported input must change a band and therefore a real draw.
        wrong = inputs.with_columns("person", employment_income_before_lsr=net)
        negative_controls.append(
            source_table(
                wrong,
                fill_propensity=us_snap_unit_fill_propensity(wrong, propensity),
                **common,
            )["snap_fill_draw"].to_numpy()
        )
        del sim

    assert (shares[0] > shares[1]).any()
    assert (negative_controls[0] != negative_controls[1]).any()
    assert len(draws) == 4
    for draw in draws[1:]:
        np.testing.assert_array_equal(draws[0], draw)
    np.testing.assert_array_equal(flags[0], flags[1])
    assert flags[0].any() and not flags[0].all()
