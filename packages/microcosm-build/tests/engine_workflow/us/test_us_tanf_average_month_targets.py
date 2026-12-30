"""State TANF benefits and SNAP's view of the assigned units in 2024."""

import numpy as np
import pytest

from test_support.microcosm_build.us_acs_local_release_tool import (
    no_formula_outputs_or_reviewed_nulls,
    write_staging_file,
)
from test_support.microcosm_build.us_acs_local_reviewed_nulls import load_tool_module
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
    _medicaid_frame,
    _variable,
)


def _four_families():
    frame = _medicaid_frame()
    return frame.replace_tables(
        household=frame.table("household").assign(state_fips=[6, 36, 24, 48]),
        person=frame.table("person").assign(employment_income_before_lsr=0.0),
        spm_unit=frame.table("spm_unit").assign(takes_up_tanf_if_eligible=False),
    )


def test_tanf_month_counts_use_state_periods_and_take_up(monkeypatch):
    builder = _load_builder_module()
    frame = _four_families()
    frame = frame.replace_tables(
        spm_unit=frame.table("spm_unit").assign(
            takes_up_tanf_if_eligible=[True, True, False, True]
        )
    )
    sim = builder._input_batch_engine(frame)
    # A three-month NY spell. Leave CA, MD and TX to the state formulas.
    for month in range(1, 13):
        sim.set_input(
            "ny_tanf",
            f"2024-{month:02d}",
            np.array([0.0, 200.0 if month <= 3 else 0.0, 0.0, 0.0]),
        )
    np.testing.assert_array_equal(
        builder._tanf_benefit_month_share_values(frame, sim), [1, 0.25, 1, 1]
    )
    target = _variable(
        "tanf_families",
        base_variable="tanf",
        measure_mode="indicator_sum",
        indicator_months="mean",
        indicator_filter_variable="takes_up_tanf_if_eligible",
    )
    system = sim.tax_benefit_system
    columns = builder._base_simulation_household_columns(
        frame, (target,), simulation=sim, system=system
    )
    np.testing.assert_array_equal(columns["tanf_families"], [1, 0.25, 0, 1])

    # Validate even programs absent from this batch.
    with monkeypatch.context() as patch:
        patch.delitem(system.variables, "co_tanf")
        with pytest.raises(ValueError, match="Missing state TANF program"):
            builder._tanf_benefit_month_share_values(frame, sim)
    monkeypatch.setattr(system.variables["co_tanf"], "definition_period", "week")
    with pytest.raises(ValueError, match="Unsupported TANF period"):
        builder._tanf_benefit_month_share_values(frame, sim)


def test_snap_prepass_reads_tanf_assignment_over_cached_batches(monkeypatch, tmp_path):
    tool = load_tool_module()
    import build_us_fiscal_refresh_release as release

    no_formula_outputs_or_reviewed_nulls(tool, monkeypatch)
    frame = _four_families()
    everyone = np.ones(frame.n("person"), dtype=bool)
    staging = tmp_path / "staging.h5"
    snap = release._snap_benefit_month_share_values
    seen = []

    def observe(sim):
        shares = snap(sim)
        seen.extend(np.asarray(sim.calculate("tanf", 2024)) > 0)
        return shares

    monkeypatch.setattr(release, "_snap_benefit_month_share_values", observe)
    with tool._TakeUpEngineRuns(
        staging_h5=staging,
        staging_sha256=write_staging_file(staging, frame),
        summary_path=tmp_path / "summary.json",
        hh_chunk=4,
        batch_parent=tmp_path / "batches",
    ) as engine:
        with engine.with_frame(frame) as runs:
            domain = runs.values(tool.TANF_ELIGIBILITY_RUN)(everyone, {})
        np.testing.assert_array_equal(domain, np.ones(4))
        flags = [True, False, True, False]
        assigned = frame.replace_tables(
            spm_unit=frame.table("spm_unit").assign(takes_up_tanf_if_eligible=flags)
        )
        with engine.with_frame(assigned) as runs:
            runs.values(tool.SNAP_ELIGIBILITY_RUN)(everyone, {})
        assert runs.records[0]["batch_files"] == "reused"
        assert seen == flags


def test_fixed_seed_tanf_and_snap_on_existing_medicaid_families():
    """Keep the regression fixture's original earnings, ages and weights."""
    import pandas as pd

    from microcosm.build.us_runtime.acs_local_take_up import _tanf_program
    from microcosm.build.us_runtime.acs_local_tanf_take_up import (
        with_acs_local_tanf_take_up,
    )
    from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.build.us_runtime.take_up import _seed_program

    builder = _load_builder_module()
    frame = _medicaid_frame()
    seed = 2024
    program = _tanf_program()
    old, _ = _seed_program(frame, program, seed=seed)
    person = frame.table("person")
    tables = {
        "person": person.assign(
            PAP=0,
            AGEP=person.age,
            SPORDER=np.tile([1, 2], 4),
            self_employment_income_before_lsr=0.0,
        ),
        "household": frame.table("household").assign(SERIALNO=list("abcd")),
        "spm_unit": frame.table("spm_unit").assign(**old),
    }
    for entity, table in tables.items():
        table[spine_column(entity)] = ACS_2024_1YR_SPINE
    pool = frame.replace_tables(**tables)

    def simulate(flags):
        units = frame.table("spm_unit").assign(**{program.variable: flags})
        return builder._input_batch_engine(frame.replace_tables(spm_unit=units))

    before = simulate(old[program.variable])
    shares = builder._tanf_benefit_month_share_values(frame, before)
    assigned, _ = with_acs_local_tanf_take_up(
        pool,
        seed=seed,
        state_targets=pd.DataFrame({"state_fips": [6], "target": [10.0]}),
        benefit_month_share=lambda mask, overrides: pd.Series(
            shares, index=old["spm_unit_id"]
        ),
    )
    after = simulate(assigned.table("spm_unit")[program.variable].to_numpy())

    def change(name):
        return np.asarray(after.calculate(name, 2024)) - np.asarray(
            before.calculate(name, 2024)
        )

    tanf = change("tanf")
    snap = change("snap")
    assert np.any(tanf > 0)
    assert np.any(snap < 0)
    np.testing.assert_array_equal(tanf > 0, (shares > 0) & ~old[program.variable])
    np.testing.assert_array_equal(snap[tanf == 0], 0)
