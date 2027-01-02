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
    SNAP_FILL_INCOME_BAND_EDGES,
    SNAP_FILL_INCOME_COLUMNS,
    measure_snap_fill_asset_propensity,
    snap_bbce_measurement_state_fips,
    us_snap_unit_fill_propensity,
    us_snap_unit_income_ratio,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
    _variable,
)

_CALIFORNIA, _IDAHO, _MICHIGAN = 6, 16, 26
_REPORTED_INCOME = (
    *SNAP_FILL_INCOME_COLUMNS,
    *(f"{name}_reported" for name in SOCIAL_SECURITY_COMPONENTS),
)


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


def _households() -> Frame:
    # Low-asset controls plus singles who lose BBCE on the resource test.
    units = [
        *(([42], wage, 0) for wage in (0, 5_000, 9_000)),
        *(([42], wage, 8_000) for wage in range(10_000, 25_001, 500)),
        ([70, 68], 20_000, 0),  # Above poverty only with the older head.
        ([35, 8], 21_300, 0),  # Below poverty with one child.
        ([40, 9, 7], 52_000, 8_000),  # Above 200% with two children.
    ]
    ids = np.arange(1, len(units) + 1)
    entities = ("tax_unit", "family", "spm_unit", "household")
    tables = {name: pd.DataFrame({f"{name}_id": ids}) for name in entities}
    tables["household"]["state_fips"] = _CALIFORNIA
    tables["spm_unit"]["takes_up_snap_if_eligible"] = True
    people = []
    for unit_id, (ages, wages, bank) in enumerate(units, start=1):
        head_id = len(people) + 1
        for age in ages:
            person_id = len(people) + 1
            head = person_id == head_id
            people.append(
                {
                    "person_id": person_id,
                    **{f"person_{name}_id": unit_id for name in entities},
                    "person_marital_unit_id": head_id if age >= 18 else person_id,
                    "age": age,
                    "is_household_head": head,
                    "is_household_spouse": not head and age >= 18,
                    **dict.fromkeys(_REPORTED_INCOME, 0.0),
                    "employment_income_before_lsr": wages if head else 0,
                    "bank_account_assets": bank if head else 0,
                    "stock_assets": 0,
                    "bond_assets": 0,
                }
            )
    tables["person"] = pd.DataFrame(people)
    tables["marital_unit"] = pd.DataFrame(
        {"marital_unit_id": tables["person"]["person_marital_unit_id"].unique()}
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
    frame = _households()
    counts, _ = np.histogram(
        us_snap_unit_income_ratio(frame), SNAP_FILL_INCOME_BAND_EDGES
    )
    assert (counts > 0).all()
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
    shares, flags, negative_controls, computed = [], [], [], []
    for policy in (None, reform):
        sim = Microsimulation(
            dataset=builder._dataset_from_frame(frame, through_year=builder.PERIOD),
            reform=policy,
        )
        for column in _REPORTED_INCOME:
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
        # Supply the real computed income, eligibility and benefit as decoys
        # after constructing the simulation. Neither side may use them to
        # order recipients.
        decoys = {
            column: np.asarray(sim.calculate(column, 2026, map_to="spm_unit"))
            for column in (
                "spm_unit_net_income",
                "is_snap_eligible",
                "snap_if_takes_up",
                "snap",
            )
        }
        computed.append(decoys)
        inputs = frame.with_columns("spm_unit", **decoys).with_columns(
            "person", SPM_SNAPSUB=0.0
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
        # Negative control: replace reported wages with engine net income
        # exactly once per unit. A change of band must change a real draw.
        wrong = inputs.with_columns(
            "person",
            employment_income_before_lsr=inputs.broadcast("spm_unit_net_income").where(
                inputs.person["is_household_head"], 0.0
            ),
        )
        negative_controls.append(
            source_table(
                wrong,
                fill_propensity=us_snap_unit_fill_propensity(wrong, propensity),
                **common,
            )["snap_fill_draw"].to_numpy()
        )
        del sim

    # The reform ends eligibility for some units and moves every decoy.
    assert ((shares[0] > 0) & (shares[1] == 0)).any()
    for column in computed[0]:
        assert (computed[0][column] != computed[1][column]).any(), column
    assert (negative_controls[0] != negative_controls[1]).any()
    assert len(draws) == 4
    for draw in draws[1:]:
        np.testing.assert_array_equal(draws[0], draw)
    np.testing.assert_array_equal(flags[0], flags[1])
    assert flags[0].any() and not flags[0].all()
