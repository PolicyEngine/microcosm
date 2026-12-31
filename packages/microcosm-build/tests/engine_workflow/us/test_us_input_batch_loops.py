"""The release's input-stage household-batch loops (tracker task 1.6 · 2).

Five loops run policyengine-us over household batches before target
compilation: ACA source inputs, Medicaid eligibility, December SSI candidate
amounts, SNAP eligibility and the other-health-insurance modeled premiums.
Each must write exactly what main wrote, refuse a batch engine that computed a
population-aggregate variable (as target compilation does), refuse a frame
that household batches would split, and release every batch engine before the
next one is built, also when a batch fails. Run in the shared worker pool
(tracker task 2.3 · 2), each must still write exactly what main wrote.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.medicaid_take_up import (
    split_us_medicaid_eligibility_codes,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_input_batch_loops import (
    INPUT_LOOPS,
    POPULATION_AGGREGATE_PROBE_VARIABLE,
    PROBE_FAILURE_MESSAGE,
    BatchEngineRecorder,
    aca_target_tables,
    assert_same_bytes,
    engine_released,
    input_loop_identity_frame,
    load_builder_module,
    medicaid_claim_outside_household_frame,
    pooled_run_options,
    real_engine_frame,
    spm_unit_spanning_households_frame,
)

LOOP_PARAMETERS = [pytest.param(loop, id=loop.name) for loop in INPUT_LOOPS]


@pytest.fixture(scope="module")
def builder():
    return load_builder_module()


def _options(batch_size, refuse_population_aggregates):
    options = {"maximum_microsim_batch_size": batch_size}
    if refuse_population_aggregates is not None:
        options["refuse_population_aggregates"] = refuse_population_aggregates
    return options


@pytest.mark.parametrize("loop", LOOP_PARAMETERS)
def test_input_loop_writes_mains_bytes_and_releases_each_batch_engine(
    builder, loop, monkeypatch
) -> None:
    """One batch, and batches of two households over rows out of household
    order: the same arrays, dtypes and column order as main's loop, and each
    engine released before the next is built."""

    frame = input_loop_identity_frame()
    outputs_by_batch_size: dict[int | None, object] = {}
    for batch_size, expected_engines in ((None, 1), (2, 3)):
        expected = loop.run_main(builder, frame, maximum_microsim_batch_size=batch_size)
        recorder = BatchEngineRecorder(monkeypatch, period=builder.PERIOD)
        actual = loop.run(builder, frame, maximum_microsim_batch_size=batch_size)
        monkeypatch.undo()
        outputs_by_batch_size[batch_size] = actual

        for name, values in loop.engine_value_arrays(expected).items():
            assert len(set(np.asarray(values).tolist())) > 1, (loop.name, name)
        if loop.name == "aca_source_inputs":
            # PR #1905 (d3800) adds ``aca_magi_fraction`` and PR MC1 adds the
            # unsubsidized ACA & Option E1 reference inputs to the ACA batch
            # pass; the frozen main baseline omits them. Verify exact byte
            # equality on every original baseline column, then verify
            # full-table byte equality across 1-batch vs 3-batch execution.
            extra_columns = [
                col for col in actual.columns if col not in expected.columns
            ]
            assert extra_columns == [
                "aca_unsubsidized_person_weight",
                "is_aca_unsubsidized_eligible",
                "aca_ptc_slcsp",
                "aca_magi",
                "aca_fpg",
                "aca_magi_fraction",
            ]
            assert_same_bytes(
                actual[list(expected.columns)],
                expected,
                label=f"{loop.name} baseline columns, batch size {batch_size}",
            )
            magi = actual["aca_magi_fraction"].to_numpy()
            assert np.isfinite(magi).all()
            assert len(set(magi.tolist())) > 1
        elif loop.name == "medicaid_eligibility":
            # The run now returns codes, which also say whether a workers'
            # buy-in is the only way in; the eligibility in them is main's.
            eligible, _ = split_us_medicaid_eligibility_codes(actual)
            assert_same_bytes(
                eligible, expected, label=f"{loop.name}, batch size {batch_size}"
            )
        else:
            assert_same_bytes(
                actual, expected, label=f"{loop.name}, batch size {batch_size}"
            )
        assert len(recorder.engines) == expected_engines
        assert all(recorder.earlier_engines_released_at_build)
        assert all(engine_released(engine) for engine in recorder.engines)

    if loop.name == "aca_source_inputs":
        assert_same_bytes(
            outputs_by_batch_size[2],
            outputs_by_batch_size[None],
            label="aca_source_inputs full table (incl. aca_magi_fraction), batch 2 vs 1",
        )
        # Independently verify live ACA helper outputs directly against
        # PolicyEngine-US without relying solely on the frozen loop baseline
        # (which calls the live helper in-process).
        from policyengine_us import Microsimulation

        direct_sim = Microsimulation(
            dataset=builder._dataset_from_frame(
                frame,
                assert_no_formula_owned_columns=False,
                through_year=builder.PERIOD,
            )
        )
        direct_ptc = np.asarray(
            direct_sim.calculate(
                "aca_ptc_before_filing_gate", builder.PERIOD, map_to="tax_unit"
            ),
            dtype=np.float64,
        )
        direct_magi = np.asarray(
            direct_sim.calculate(
                "aca_magi_fraction", builder.PERIOD, map_to="tax_unit"
            ),
            dtype=np.float64,
        )
        direct_slcsp = np.asarray(
            direct_sim.calculate("slcsp", builder.PERIOD, map_to="tax_unit"),
            dtype=np.float64,
        )
        direct_elig = np.asarray(
            direct_sim.calculate(
                "is_aca_ptc_eligible", builder.PERIOD, map_to="tax_unit"
            ),
            dtype=bool,
        )
        full_actual = outputs_by_batch_size[None]
        # The one-engine table, column by column: a column the batches drop
        # (one missing from _ACA_SOURCE_FILL_COLUMNS) keeps its starting value
        # in every batched run and fails here (microcosm#1985).
        one_engine = builder._aca_source_tax_unit_table(
            frame, aca_target_tables(builder), simulation=direct_sim
        )
        assert sorted(one_engine.columns) == sorted(full_actual.columns)
        for batch_size, batched in outputs_by_batch_size.items():
            # The batched table starts each column as float64 or bool and keeps
            # that dtype; the engine's float32 values widen to it exactly.
            pd.testing.assert_frame_equal(
                batched,
                one_engine[list(batched.columns)].astype(batched.dtypes.to_dict()),
                check_exact=True,
                obj=f"aca_source_inputs vs one engine, batch size {batch_size}",
            )
        # Each batch-filled column moves off the value the batched table starts
        # from, so a dropped column cannot match by chance.
        starting_values = {
            "tax_unit_weight": 0.0,
            "is_aca_ptc_eligible": False,
            "aca_unsubsidized_person_weight": 0.0,
            "is_aca_unsubsidized_eligible": False,
            "health_insurance_premiums_without_medicare_part_b": 0.0,
            "assigned_aca_ptc": 0.0,
            "weighted_assigned_aca_ptc": 0.0,
            "slcsp": 0.0,
            "aca_ptc_slcsp": 0.0,
            "aca_magi": 0.0,
            "aca_fpg": 0.0,
        }
        for column, start in starting_values.items():
            assert (one_engine[column].to_numpy() != start).any(), column
        assert np.isfinite(one_engine["aca_magi_fraction"].to_numpy()).any()
        np.testing.assert_allclose(
            full_actual["assigned_aca_ptc"].to_numpy(dtype=np.float64),
            np.where(np.isfinite(direct_ptc) & (direct_ptc > 0), direct_ptc, 0.0),
        )
        np.testing.assert_allclose(
            full_actual["aca_magi_fraction"].to_numpy(dtype=np.float64), direct_magi
        )
        np.testing.assert_allclose(
            full_actual["slcsp"].to_numpy(dtype=np.float64), direct_slcsp
        )
        np.testing.assert_array_equal(
            full_actual["is_aca_ptc_eligible"].to_numpy(dtype=bool),
            direct_elig & (np.isfinite(direct_ptc) & (direct_ptc > 0)),
        )


def test_medicaid_codes_mark_a_workers_buy_in_on_the_installed_engine(builder) -> None:
    """Three single Californians aged 45, on the installed policyengine-us.

    Wages of $30,000 are above the adult group's limit (138% of the poverty
    line, $20,783 in 2024) and inside the 250% Working Disabled Program's, so
    that program is the disabled worker's only way in. At $10,000 another
    group comes first. Without a disability, $30,000 gives no way in, in the
    build year or in the later year the run reads."""
    ids = np.arange(1, 4, dtype="int64")
    person = pd.DataFrame(
        {
            "person_id": ids,
            "age": 45.0,
            "employment_income_before_lsr": [30_000.0, 10_000.0, 30_000.0],
            "is_disabled": [True, True, False],
        }
    )
    tables = {"person": person}
    for entity in US_SCHEMA.entities:
        if entity != "person":
            person[f"person_{entity}_id"] = ids
            tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    tables["household"]["state_fips"] = 6
    frame = Frame(
        tables, US_SCHEMA, {"household": Weights(np.ones(3), WeightKind.DESIGN)}
    )

    codes = builder._medicaid_person_eligibility(frame, maximum_microsim_batch_size=2)

    eligible, buy_in_only = split_us_medicaid_eligibility_codes(codes)
    assert eligible.tolist() == [True, True, False]
    assert buy_in_only.tolist() == [True, False, False]


def test_aca_source_candidate_support_is_invariant_to_prior_take_up_for_nonfilers(
    builder,
) -> None:
    """P1-4 regression: a nonfiling subsidized Marketplace reporter (NOW_MRKS == 1)
    with positive ``aca_ptc_before_filing_gate`` must remain in candidate support
    and stay anchored regardless of pre-refresh ``takes_up_aca_if_eligible``."""
    import pandas as pd

    from microcosm.calibrate.registry import TargetSpec
    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    def _make_frame(prior_take_up: bool) -> Frame:
        # Single-adult CA tax unit (age 40, $18,000 income — above 100% FPL for
        # PTC eligibility, below the 2024 single standard deduction / filing
        # threshold if nonfiling, or with self-employment=0 & wages=$14,000).
        # Wait: 2024 single standard deduction is $14,600 and 100% FPL is
        # $15,060; wait — for married filing jointly (2 adults, ages 40 & 38),
        # 2024 standard deduction is $29,200 while 100% FPL is $20,440! So
        # $25,000 wages is >120% FPL (ACA PTC eligible!) and <$29,200 standard
        # deduction (nonfiler unless takes_up_aca_if_eligible == True!).
        person = pd.DataFrame(
            {
                "person_id": np.asarray([1, 2], dtype="int64"),
                "person_household_id": np.asarray([1, 1], dtype="int64"),
                "person_tax_unit_id": np.asarray([10, 10], dtype="int64"),
                "person_spm_unit_id": np.asarray([100, 100], dtype="int64"),
                "person_family_id": np.asarray([1000, 1000], dtype="int64"),
                "person_marital_unit_id": np.asarray([10000, 10000], dtype="int64"),
                "age": np.asarray([40.0, 38.0]),
                "employment_income_before_lsr": np.asarray([25_000.0, 0.0]),
                "has_marketplace_health_coverage_at_interview": np.asarray(
                    [True, True]
                ),
                "NOW_MRKS": np.asarray([1, 1], dtype="int64"),
            }
        )
        return Frame(
            {
                "person": person,
                "household": pd.DataFrame(
                    {
                        "household_id": np.asarray([1], dtype="int64"),
                        "state_fips": np.asarray([48], dtype="int64"),
                    }
                ),
                "tax_unit": pd.DataFrame(
                    {
                        "tax_unit_id": np.asarray([10], dtype="int64"),
                        "takes_up_aca_if_eligible": np.asarray([prior_take_up]),
                        "selected_marketplace_plan_benchmark_ratio": np.asarray([1.0]),
                        "would_file_taxes_voluntarily": np.asarray([False]),
                        "would_file_if_eligible_for_refundable_credit": np.asarray(
                            [False]
                        ),
                    }
                ),
                "spm_unit": pd.DataFrame(
                    {"spm_unit_id": np.asarray([100], dtype="int64")}
                ),
                "family": pd.DataFrame(
                    {"family_id": np.asarray([1000], dtype="int64")}
                ),
                "marital_unit": pd.DataFrame(
                    {"marital_unit_id": np.asarray([10000], dtype="int64")}
                ),
            },
            US_SCHEMA,
            {"household": Weights(np.asarray([1.0]), WeightKind.DESIGN)},
        )

    specs = (
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.tx.aptc_recipients",
            entity="household",
            measure="takes_up_aca_if_eligible",
            value=2.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "48",
                "ledger_geography_level": "state",
            },
        ),
    )

    from policyengine_us import Microsimulation

    target_tables = builder._aca_source_target_tables(specs)
    frame_false = _make_frame(False)
    frame_true = _make_frame(True)
    # Confirm the fixture truly exercises the filing-gate trap in PolicyEngine-US:
    # under prior_take_up=False, tax_unit_is_filer is False and aca_ptc is $0,
    # while aca_ptc_before_filing_gate is strictly positive.
    sim_false = Microsimulation(
        dataset=builder._dataset_from_frame(
            frame_false,
            assert_no_formula_owned_columns=False,
            through_year=builder.PERIOD,
        )
    )
    assert float(sim_false.calculate("tax_unit_is_filer", builder.PERIOD)[0]) == 0.0
    assert float(sim_false.calculate("aca_ptc", builder.PERIOD)[0]) == 0.0
    assert (
        float(sim_false.calculate("aca_ptc_before_filing_gate", builder.PERIOD)[0])
        > 0.0
    )

    table_false = builder._aca_source_tax_unit_table_batched(
        frame_false,
        target_tables,
        microsimulation_cls=Microsimulation,
        maximum_microsim_batch_size=None,
    )
    table_true = builder._aca_source_tax_unit_table_batched(
        frame_true,
        target_tables,
        microsimulation_cls=Microsimulation,
        maximum_microsim_batch_size=None,
    )
    assert bool(table_false["is_aca_ptc_eligible"].iloc[0]) is True
    assert float(table_false["assigned_aca_ptc"].iloc[0]) > 0.0
    assert float(table_false["assigned_aca_ptc"].iloc[0]) == pytest.approx(
        float(table_true["assigned_aca_ptc"].iloc[0])
    )
    refreshed_false = builder._with_aca_marketplace_source_outputs(
        frame_false, specs, seed=42, maximum_microsim_batch_size=None
    )
    refreshed_true = builder._with_aca_marketplace_source_outputs(
        frame_true, specs, seed=42, maximum_microsim_batch_size=None
    )
    assert bool(refreshed_false.table("tax_unit")["takes_up_aca_if_eligible"].iloc[0])
    assert bool(refreshed_true.table("tax_unit")["takes_up_aca_if_eligible"].iloc[0])


@pytest.mark.parametrize("loop", LOOP_PARAMETERS)
def test_input_loop_in_the_pool_writes_the_build_process_bytes(
    builder, loop, tmp_path
) -> None:
    """Batches of two households on two pool workers, each of which loads the
    release tool and policyengine-us itself: the same arrays, dtypes and
    column order as the run in the build process, and no batch file left
    behind. The run in the build process gives main's loop's bytes
    (``test_input_loop_writes_mains_bytes_and_releases_each_batch_engine``;
    for the ACA run on main's loop's columns, since the ACA run now also
    fills ``aca_magi_fraction``)."""

    frame = input_loop_identity_frame()
    expected = loop.run(builder, frame, maximum_microsim_batch_size=2)
    batch_parent = tmp_path / "input_run_batches"
    pooling = builder._InputRunPooling(
        batch_parent, environment={"MICROCOSM_BUILD_ENGINE_WORKERS": "2"}
    )
    actual = loop.run(
        builder,
        frame,
        maximum_microsim_batch_size=2,
        **pooled_run_options(builder, loop, pooling),
    )

    assert_same_bytes(actual, expected, label=f"{loop.name} on two pool workers")
    record = pooling.records[loop.name]
    assert record["plan"]["mode"] == "pooled"
    assert record["plan"]["workers"] == 2
    assert record["pool"]["units_completed"] == 3
    assert record["pool"]["failed_attempts"] == []
    assert list(batch_parent.glob("*")) == []


@pytest.mark.parametrize("loop", LOOP_PARAMETERS)
@pytest.mark.parametrize(
    ("probe", "batch_size", "refuse_population_aggregates", "batch_label"),
    [
        pytest.param("engine", 2, None, "1/2", id="aggregate-on-batch-engine"),
        pytest.param(
            "detached_branch", 2, None, "1/2", id="aggregate-on-dropped-branch"
        ),
        pytest.param("engine", None, True, "1/1", id="one-batch-refusal-switched-on"),
    ],
)
def test_input_loop_refuses_a_batch_engine_that_computed_a_population_aggregate(
    builder,
    loop,
    probe,
    batch_size,
    refuse_population_aggregates,
    batch_label,
    monkeypatch,
) -> None:
    recorder = BatchEngineRecorder(
        monkeypatch,
        period=builder.PERIOD,
        first_requested_variable=loop.first_requested_variable,
        probe=probe,
    )
    with pytest.raises(ValueError) as refusal:
        loop.run(
            builder,
            real_engine_frame(),
            **_options(batch_size, refuse_population_aggregates),
        )

    message = str(refusal.value)
    assert message.startswith(f"{loop.pass_label} is not batch-invariant"), message
    assert f"household batch {batch_label} computed " in message
    # The probe's variable reads the state average cost index too, so the
    # refusal lists both.
    assert f"{POPULATION_AGGREGATE_PROBE_VARIABLE}@{builder.PERIOD}" in message
    # The refusal stops the first batch, after its check and its release.
    assert len(recorder.engines) == 1
    assert engine_released(recorder.engines[0])


@pytest.mark.parametrize("loop", LOOP_PARAMETERS)
@pytest.mark.parametrize(
    ("batch_size", "refuse_population_aggregates"),
    [
        pytest.param(None, None, id="one-batch-by-default"),
        pytest.param(2, False, id="refusal-switched-off"),
    ],
)
def test_input_loop_keeps_an_aggregate_when_its_refusal_is_off(
    builder, loop, batch_size, refuse_population_aggregates, monkeypatch
) -> None:
    """One batch holds the whole pool, so the refusal is off by default; a
    caller may also switch it off. Engines are released either way."""

    recorder = BatchEngineRecorder(
        monkeypatch,
        period=builder.PERIOD,
        first_requested_variable=loop.first_requested_variable,
        probe="engine",
    )
    loop.run(
        builder,
        real_engine_frame(),
        **_options(batch_size, refuse_population_aggregates),
    )

    assert len(recorder.engines) == (1 if batch_size is None else 2)
    assert all(recorder.earlier_engines_released_at_build)
    assert all(engine_released(engine) for engine in recorder.engines)


@pytest.mark.parametrize("loop", LOOP_PARAMETERS)
def test_a_failing_input_batch_still_releases_its_engine(
    builder, loop, monkeypatch
) -> None:
    recorder = BatchEngineRecorder(
        monkeypatch,
        period=builder.PERIOD,
        first_requested_variable=loop.first_requested_variable,
        probe="failure",
    )
    with pytest.raises(RuntimeError, match=PROBE_FAILURE_MESSAGE):
        loop.run(builder, real_engine_frame(), maximum_microsim_batch_size=2)

    assert len(recorder.engines) == 1
    assert engine_released(recorder.engines[0])


@pytest.mark.parametrize("loop", LOOP_PARAMETERS)
@pytest.mark.parametrize(
    ("make_frame", "batch_size", "refuse_population_aggregates", "message"),
    [
        pytest.param(
            spm_unit_spanning_households_frame,
            2,
            None,
            "spm_unit units must be nested in households",
            id="spm-unit-spans-households",
        ),
        pytest.param(
            medicaid_claim_outside_household_frame,
            2,
            None,
            "medicaid_claiming_tax_unit_id does not resolve within the "
            "person's own household",
            id="medicaid-claim-outside-household",
        ),
        pytest.param(
            medicaid_claim_outside_household_frame,
            None,
            True,
            "medicaid_claiming_tax_unit_id does not resolve within the "
            "person's own household",
            id="medicaid-claim-outside-household-one-batch-refusal-on",
        ),
    ],
)
def test_input_loop_refuses_a_frame_that_household_batches_would_split(
    builder,
    loop,
    make_frame,
    batch_size,
    refuse_population_aggregates,
    message,
    monkeypatch,
) -> None:
    """Refused before any engine is built, as in target compilation."""

    recorder = BatchEngineRecorder(monkeypatch, period=builder.PERIOD)
    with pytest.raises(ValueError, match=message):
        loop.run(
            builder,
            make_frame(),
            **_options(batch_size, refuse_population_aggregates),
        )

    assert recorder.engines == []


def test_other_health_insurance_stage_writes_mains_tables(builder, monkeypatch) -> None:
    """The whole stage, in two batches of five households, writes the same
    tables as with main's premium loop: the modeled premiums on each tax
    unit's first person, the ASEC residual and the PUF-support imputation."""

    import microcosm.build.us_runtime.other_health_insurance as other_health_insurance
    from test_support.microcosm_build import (
        us_input_batch_loops_main_baseline as main_baseline,
    )
    from test_support.microcosm_build.us_other_health_insurance import (
        _frame as other_health_insurance_frame,
    )

    frame = other_health_insurance_frame()

    def run_stage():
        return other_health_insurance.with_us_other_health_insurance_inputs(
            frame,
            seed=0,
            time_period=builder.PERIOD,
            maximum_microsim_batch_size=5,
        )

    def main_premium_loop(
        frame, *, refuse_population_aggregates, run_batches, **options
    ):
        # Main's loop has no refusal and no batch runner; the stage passes its
        # defaults through.
        assert refuse_population_aggregates is None
        assert run_batches is None
        return main_baseline.main_materialize_modeled_premiums(frame, **options)

    actual = run_stage()
    monkeypatch.setattr(
        other_health_insurance, "_materialize_modeled_premiums", main_premium_loop
    )
    expected = run_stage()

    # A modeled premium reaches the stage's output: the residual of a person
    # with a marketplace premium is below their reported premium.
    reported, residual = other_health_insurance.US_OTHER_HEALTH_INSURANCE_OUTPUT_COLUMNS
    person = expected.table("person")
    assert (person[residual] < person[reported]).any()
    assert list(actual.entities) == list(expected.entities)
    for entity in expected.entities:
        assert_same_bytes(actual.table(entity), expected.table(entity), label=entity)
