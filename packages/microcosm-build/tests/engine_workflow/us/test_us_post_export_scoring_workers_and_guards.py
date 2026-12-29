"""Post-export scoring on policyengine-us: scoring in spawned worker
processes against the serial scorer, and the additivity guards on the
installed engine.

Split from ``test_us_post_export_scoring.py`` so the US engine job can run it
beside that file.
"""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_post_export_scoring import *


@pytest.mark.slow
def test_pooled_scoring_gives_the_serial_scorers_bytes_on_policyengine_us(
    builder, tmp_path
) -> None:
    """On a written H5 of the guard households in three batches, the smoke
    (a neutralization probe and a parameter-change probe) and demographics,
    scored in spawned policyengine-us workers, give byte-identical outputs and
    consumer records to the serial scorer at one and two workers. Each worker
    rebuilds the probes' reforms from their descriptions."""
    from microcosm.build.worker_pool import WorkerPoolSettings
    from test_support.microcosm_build.worker_pool_identity import (
        assert_identical_across_worker_counts,
        canonical_result_bytes,
    )

    path = _write_engine_h5(builder, tmp_path / "h5", _GUARD_HOUSEHOLDS)
    probes = (
        _engine_probe(
            "wages_income_tax_2024",
            "income_tax",
            2024,
            neutralized_variable="employment_income_before_lsr",
        ),
        _engine_probe(
            "zero_single_standard_deduction_2026",
            "income_tax",
            2026,
            parameter_changes={
                "gov.irs.deductions.standard.amount.SINGLE": {"2026-01-01": 0}
            },
        ),
    )

    def smoke(simulate):
        return builder.us_reform_coverage_smoke_gate(
            simulate=simulate, probes=probes, period=builder.PERIOD
        )

    consumers = {
        "reform_coverage_smoke": smoke,
        "demographics": builder._demographics_consumer,
    }
    plan = builder._post_export_scoring_plan(
        n_households=len(_GUARD_HOUSEHOLDS),
        maximum_microsim_batch_size=3,
        consumers=consumers,
    )

    def score(scorer):
        try:
            outputs = {}
            for name, consumer in consumers.items():
                scoring = scorer.open_consumer(
                    name,
                    plan.baseline_plan(name),
                    planned_reform_passes=plan.planned_reform_passes(name),
                )
                output = consumer(scoring.simulate)
                record = scorer.finish_consumer(scoring)
                outputs[name] = (
                    (output.passed, list(output.failures), output.details)
                    if name == "reform_coverage_smoke"
                    else tuple(np.asarray(item) for item in output),
                    record,
                )
            block = scorer.manifest_record()
        finally:
            scorer.close()
        block.pop("execution")
        return outputs, block

    serial = score(
        builder._HouseholdBatchedPostExportScorer(
            path,
            maximum_microsim_batch_size=3,
            baseline_plans=plan.baseline_plans,
        )
    )
    assert serial[1]["n_batches"] == 3

    def pooled(workers):
        return score(
            builder._PooledPostExportScorer(
                path,
                maximum_microsim_batch_size=3,
                consumer_requests=plan.consumer_requests,
                pooling=builder._PostExportPooling(
                    WorkerPoolSettings(workers=workers), chosen_by="test"
                ),
            )
        )

    result = assert_identical_across_worker_counts(pooled, worker_counts=(1, 2))
    assert canonical_result_bytes(result) == canonical_result_bytes(serial)
    gate = result[0]["reform_coverage_smoke"][0]
    assert all(row["effect"] != 0.0 for row in gate[2]["results"].values())


@pytest.mark.slow
def test_additivity_guards_fire_on_the_installed_engine(builder, tmp_path) -> None:
    """The three additivity guards refuse on policyengine-us itself.

    The fake-engine tests above pin the guards' logic; these read what a real
    engine computed (its holders' known periods) and what a real reform
    system sets (its parameter leaves), covering API behavior that the fake
    engine does not establish.
    ``medicaid_cost`` reaches ``medicaid_slcsp_relative_cost_index`` (through
    ``medicaid_cost_if_enrolled`` from policyengine-us 2.180.7), whose cell means
    sum over the whole population: two batches refuse it, one batch scores the
    whole-file total, and a reform engine refuses it even in one batch,
    because the index reads the baseline branch. A reform that moves the
    behavioral-response elasticities is refused by name before a batch engine
    for that reform is built."""
    from policyengine_core.reforms import Reform
    from policyengine_us import Microsimulation

    path = _write_engine_h5(builder, tmp_path, _GUARD_HOUSEHOLDS)
    key = ("medicaid_cost", 2024, None)
    whole = reform_validation_module.default_simulate_factory(path)(None)
    expected = float(whole.calculate("medicaid_cost", 2024).sum())
    enrolled = int(np.asarray(whole.calculate("medicaid_enrolled", 2024)).sum())
    builder.release_engine_simulation(whole)
    del whole
    assert expected > 0.0 and enrolled > 0

    batched = builder._HouseholdBatchedPostExportScorer(
        path, maximum_microsim_batch_size=4
    )
    assert batched.n_batches == 2
    with pytest.raises(
        RuntimeError,
        match=(
            r"not batch-invariant: a batch engine computed .*"
            r"medicaid_slcsp_relative_cost_index@2024 \(aggregates over"
        ),
    ):
        batched.open_consumer("guard", (key,))
    batched.close()

    scorer = builder._HouseholdBatchedPostExportScorer(
        path, maximum_microsim_batch_size=None
    )
    assert scorer.n_batches == 1
    consumer = scorer.open_consumer("guard", (key,))
    scored = consumer.simulate(None).calculate("medicaid_cost", 2024).sum()
    assert scored == pytest.approx(expected, rel=1e-12)

    # A reform that leaves the behavioral parameters alone passes that check
    # and reaches an engine, which refuses the relative cost index.
    static = Reform.from_dict(
        {"gov.irs.deductions.standard.amount.SINGLE": {"2024-01-01": 0}},
        country_id="us",
    )
    with pytest.raises(
        RuntimeError,
        match=(
            r"computed medicaid_slcsp_relative_cost_index@2024 \(reads the "
            r"engine's baseline branch, which a batch reform engine does not "
            r"carry\)"
        ),
    ):
        consumer.simulate(static).calculate("medicaid_cost", 2024)
    income_elasticity = "gov.simulation.labor_supply_responses.elasticities.income"
    dynamic = Reform.from_dict(
        {income_elasticity: {"2024-01-01": -0.05}},
        country_id="us",
    )
    assert builder._moved_behavioral_response_parameters(
        Microsimulation.default_tax_benefit_system(reform=dynamic),
        Microsimulation.default_tax_benefit_system_instance,
        2024,
    ) == [income_elasticity]
    with pytest.raises(
        RuntimeError,
        match=(
            r"off baseline at 2024: "
            r"gov\.simulation\.labor_supply_responses\.elasticities\.income\. "
        ),
    ):
        consumer.simulate(dynamic).calculate("income_tax", 2024)
    record = consumer.record()
    assert (record["reform_systems"], record["reform_passes"]) == (2, 1)
    scorer.close()
