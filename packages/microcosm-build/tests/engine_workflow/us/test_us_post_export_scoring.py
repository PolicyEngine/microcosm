"""Post-export scoring on policyengine-us: batched scoring against a
whole-file engine, the shipped baseline plans, the batches read back from their
files, and the watched formula lists.

``test_us_post_export_scoring_reform_passes.py`` and
``test_us_post_export_scoring_workers_and_guards.py`` hold the other
real-engine tests of the scorer; each file runs in its own pytest process, so
the US engine job can run them side by side.
"""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_post_export_scoring import *


def test_watched_formula_lists_match_the_installed_engine(builder) -> None:
    """Pin the watched lists to the installed engine's known source patterns.

    The scan matches weight reads, selected population-aggregate operations
    and baseline-branch references in ``variables`` and contrib ``reforms``.
    It follows matching helper names too. Changes detected by these patterns
    require the lists to be revisited; this is not a general additivity proof.
    """
    modules = _engine_formula_modules()
    aggregates = _variables_reaching(
        modules, _POPULATION_AGGREGATE_MARKER, weight_reads=True
    )
    assert sorted(aggregates) == sorted(builder.US_POPULATION_AGGREGATE_VARIABLES), (
        aggregates
    )
    readers = _variables_reaching(modules, _BASELINE_BRANCH_MARKER)
    assert sorted(readers) == sorted(
        {
            *builder.POST_EXPORT_BASELINE_BRANCH_READERS,
            *builder.POST_EXPORT_BEHAVIORAL_RESPONSE_PARAMETERS,
        }
    ), readers
    # The responses left to the parameter check read their own subtree.
    sources = {
        node.name: ast.unparse(node)
        for _source, tree in modules
        for node in ast.walk(tree)
        if _is_variable_class(node)
    }
    for response, subtree in builder.POST_EXPORT_BEHAVIORAL_RESPONSE_PARAMETERS.items():
        assert f"parameters(period).{subtree}" in sources[response], response


@pytest.mark.slow
def test_batched_scoring_matches_whole_pool_policyengine_us(builder, tmp_path) -> None:
    """(l) On a small written H5 with Maryland households, three probes and
    two validation reforms score the same totals on batch engines (each given
    the reform's system alone) as on a whole-file engine given ``reform=``, a
    whole-file reform engine scores no behavioral response at the engine's
    defaults, and the 75-key reform-validation baseline plan runs in ascending
    period order. The request-order MD CCS premise is observed, with a warning
    if the engine no longer raises the expected error."""
    from policyengine_us import Microsimulation

    path = _write_engine_h5(builder, tmp_path, _ENGINE_HOUSEHOLDS)

    probes = (
        _engine_probe(
            "wages_income_tax_2024",
            "income_tax",
            2024,
            neutralized_variable="employment_income_before_lsr",
        ),
        _engine_probe(
            "wages_state_income_tax_2025",
            "state_income_tax",
            2025,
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
    whole = builder.us_reform_coverage_smoke_gate(
        simulate=reform_validation_module.default_simulate_factory(path),
        probes=probes,
        period=builder.PERIOD,
    )
    scorer = builder._HouseholdBatchedPostExportScorer(
        path, maximum_microsim_batch_size=2
    )
    assert scorer.n_batches == 2

    def smoke(simulate):
        return builder.us_reform_coverage_smoke_gate(
            simulate=simulate, probes=probes, period=builder.PERIOD
        )

    plan = builder._record_post_export_baseline_plan(smoke)
    assert [key[1] for key in plan] == [2024, 2025, 2026]
    scoring = scorer.open_consumer("reform_coverage_smoke", plan)
    batched = smoke(scoring.simulate)
    for probe in probes:
        expected = whole.details["results"][probe.id]
        observed = batched.details["results"][probe.id]
        for field in ("baseline_total", "reform_total", "effect"):
            assert observed[field] == pytest.approx(
                expected[field], rel=1e-12, abs=1e-6
            ), (probe.id, field)
        assert expected["effect"] != 0.0, probe.id
    assert scoring.record()["reform_systems"] == len(probes)

    # Validation reforms, a credit repeal and a structural contrib reform: the
    # batch engines (the reform's system alone, no baseline branch) score what
    # a whole-file engine given ``reform=`` scores.
    specs = {
        spec.id: spec
        for spec in reform_validation_module.load_default_reform_specs(
            period=builder.PERIOD
        )
    }
    for spec_id in ("state_repeal_md_eitc", "federal.ubi_mechanical"):
        spec = specs[spec_id]
        reform = spec.build_reform()
        whole_engine = reform_validation_module.default_simulate_factory(path)(reform)
        expected = float(whole_engine.calculate(spec.budget_measure, spec.period).sum())
        builder.release_engine_simulation(whole_engine)
        del whole_engine
        observed = (
            scoring.simulate(reform).calculate(spec.budget_measure, spec.period).sum()
        )
        assert expected != 0.0, spec_id
        assert observed == pytest.approx(expected, rel=1e-12, abs=1e-6), spec_id

    # The premise of dropping the baseline branch: at the installed engine's
    # defaults, a whole-file reform engine (baseline branch present) scores no
    # labor-supply or capital-gains response, as the batch engines do.
    dynamic_probe = probes[2]
    whole_engine = reform_validation_module.default_simulate_factory(path)(
        smoke_module._build_reform(dynamic_probe)
    )
    assert whole_engine.baseline is not None
    for response in builder.POST_EXPORT_BEHAVIORAL_RESPONSE_PARAMETERS:
        values = whole_engine.calculate(response, dynamic_probe.period)
        assert float(np.abs(np.asarray(values)).sum()) == 0.0, response
    builder.release_engine_simulation(whole_engine)
    del whole_engine

    validation_plan = builder._record_post_export_baseline_plan(
        builder._reform_validation_consumer(
            result=_empty_calibration_result(), release_id="fixture"
        )
    )
    periods = [key[1] for key in validation_plan]
    assert len(validation_plan) == 75
    assert periods == sorted(periods) and max(periods) > 2025
    # Probe the ascending-order premise on the first batch by requesting a
    # 2025 key after 2024 and 2027 keys. The warning permits an upstream fix
    # without requiring an unrelated lock bump to preserve the error.
    (first_batch, _) = scorer._batches()
    engine = Microsimulation(
        dataset=builder._dataset_from_frame(
            first_batch,
            assert_no_formula_owned_columns=False,
            through_year=2027,
        ),
        spm=dict(US_RELEASE_SPM_SELECTION),
    )
    engine.calculate("income_tax", 2024)
    engine.calculate("md_income_tax", 2027)
    try:
        engine.calculate("nd_income_tax", 2025)
    except Exception as error:  # noqa: BLE001 - the engine's own error type
        assert "md.msde.ccs.payment.informal.rates" in str(error), error
    else:
        warnings.warn(
            "policyengine-us no longer raises the MD CCS ParameterNotFoundError "
            "for request-order periods; revisit the ascending-period guard "
            "(microcosm#956).",
            stacklevel=1,
        )
    finally:
        builder.release_engine_simulation(engine)
        del engine
    # The same batch scores every reform-validation baseline key in ascending
    # period order without error.
    validation = scorer.open_consumer("reform_validation", validation_plan)
    income_tax = validation.simulate(None).calculate("income_tax", builder.PERIOD)
    assert income_tax.sum() == pytest.approx(
        whole.details["results"]["wages_income_tax_2024"]["baseline_total"],
        rel=1e-12,
    )
    scorer.close()


@pytest.mark.slow
def test_shipped_baseline_plans_match_whole_file_policyengine_us(
    builder, tmp_path
) -> None:
    """The smoke, validation and demographics baseline values, served from
    one merged pass in 3 batches, match a whole-file engine.

    The complete reform sweep runs separately through
    ``tools/sweep_us_post_export_scoring.py`` in bounded worker processes.
    """
    sweep = _load_sweep_module()
    path = _write_engine_h5(builder, tmp_path, _GUARD_HOUSEHOLDS)
    plans, _, counts = sweep._record_requests(builder)
    # microcosm#1251's passive partnership/S-corp probe adds one smoke baseline
    # key. The SALT refund probe now scores income_tax (policyengine-us
    # 2.145.3), so no probe needs the state_income_tax baseline.
    # The four H.R.1 probes add aca_ptc for 2026 and 2027 and
    # medicaid_enrolled for 2027. They share snap 2026 with the Texas probe.
    # Medicaid dollars use a file-wide state denominator, so the batched
    # scorer measures enrollees (#956).
    assert counts["baseline_keys"] == {
        "reform_coverage_smoke": 19 + 3,
        "reform_validation": 75,
        "demographics": 1,
    }
    scorer = builder._HouseholdBatchedPostExportScorer(
        path, maximum_microsim_batch_size=3, baseline_plans=plans
    )
    assert scorer.n_batches == 3
    passes = _record_pass_labels(scorer)
    try:
        sweep._score_baselines(builder, scorer, path, plans)
        # One merged pass, not a fallback to one pass per plan.
        assert passes == ["merged baseline plan"]
    finally:
        scorer.close()


@pytest.mark.slow
def test_datasets_through_the_pass_year_score_every_recorded_key_as_the_projection_does(
    builder, monkeypatch, tmp_path
) -> None:
    """Each pass's batch datasets hold the release year through the last year
    its keys read (6.2 · 2), and score the same bytes as datasets that
    policyengine-us projects itself to its last CPI-U year (2036 in
    policyengine-us 2.180.7), as every pass got them before, on a two-batch
    fixture. The passes are those of the build's own post-export plan (with a
    calibration fit of every in-sample reform, as a release has): the merged
    baseline pass, with every key of the six consumers' baseline plans, and,
    for the reform-coverage check and reform validation each, one pass for
    each year in which that consumer's passes read their last key, the one
    with the most keys (reform validation's shared pre-OBBBA pass for its
    year): 7 of the 100 recorded reform passes.

    A local run compares every recorded reform pass instead when
    ``MICROCOSM_COMPARE_EVERY_REFORM_PASS`` is set: ``1`` for all of them, or
    ``k/n`` for the k-th of n shares (the merged baseline pass in the first),
    so n processes can share the run; any other value is refused. CI doesn't
    set it; tracker task 6.2 · 2's pull request records its run."""
    import os

    from policyengine_us import Microsimulation
    from policyengine_us.data import USSingleYearDataset, extend_single_year_dataset

    from microcosm.build.us_runtime.post_export_requests import (
        build_post_export_reform,
    )

    plan = builder._record_post_export_scoring_plan(
        _plan_args(),
        n_households=len(_GUARD_HOUSEHOLDS),
        result=_full_in_sample_fit(builder.PERIOD),
        release_id="fixture-release",
    )
    assert plan.error is None and len(plan.baseline_plans) == 6
    baseline = builder._ascending_period_plan(
        key for keys in plan.baseline_plans.values() for key in keys
    )
    latest = max(key[1] for key in baseline)
    assert latest > builder.PERIOD

    recorded: list[tuple[str, int, tuple, object]] = []
    reform_passes: dict[tuple[str, int], tuple[int, tuple, object]] = {}
    for consumer in ("reform_coverage_smoke", "reform_validation"):
        requests = plan.consumer_requests[consumer]
        for simulation, keys in requests.reform_passes:
            recorded.append((consumer, simulation, keys, requests.reforms[simulation]))
            pass_year = (consumer, max(key[1] for key in keys))
            if pass_year not in reform_passes or len(keys) > len(
                reform_passes[pass_year][1]
            ):
                reform_passes[pass_year] = (
                    simulation,
                    keys,
                    requests.reforms[simulation],
                )
    assert ("reform_coverage_smoke", builder.PERIOD) in reform_passes
    assert ("reform_validation", latest) in reform_passes
    assert max(len(keys) for _, keys, _ in reform_passes.values()) > 1
    passes = [("merged baseline plan", baseline, None)] + [
        (f"{consumer} reform {simulation} through {year}", keys, reform)
        for (consumer, year), (simulation, keys, reform) in sorted(
            reform_passes.items()
        )
    ]
    every = os.environ.get("MICROCOSM_COMPARE_EVERY_REFORM_PASS")
    if every:
        shares_asked = re.fullmatch(r"1|([1-9][0-9]*)/([1-9][0-9]*)", every)
        assert shares_asked is not None, every
        share, shares = (
            (int(shares_asked[1]), int(shares_asked[2])) if shares_asked[1] else (1, 1)
        )
        assert share <= shares <= len(recorded), every
        passes = passes[:1] if share == 1 else []
        passes += [
            (f"{consumer} reform {simulation}", keys, reform)
            for consumer, simulation, keys, reform in recorded[share - 1 :: shares]
        ]

    held: list[tuple[int, list[int]]] = []
    through = builder.us_dataset_through

    def recording_through(dataset, end_year):
        extended = through(dataset, end_year)
        held.append((int(end_year), [int(year) for year in extended.years]))
        return extended

    single_years: list[object] = []

    def engine_projection(dataset, end_year):
        # The dataset's year alone: Microsimulation projects it to its last
        # CPI-U year, as every pass's batch dataset was before.
        assert isinstance(dataset, USSingleYearDataset)
        single_years.append(dataset)
        return dataset

    path = _write_engine_h5(builder, tmp_path, _GUARD_HOUSEHOLDS)
    scorer = builder._HouseholdBatchedPostExportScorer(
        path, maximum_microsim_batch_size=-(-len(_GUARD_HOUSEHOLDS) // 2)
    )
    assert scorer.n_batches == 2
    # Each reform's system is built as the scorer builds it. One scope holds
    # the rule modules every build registers, and removes them all when the
    # test ends.
    rule_modules = builder.EngineVariableModuleScope().open()
    compared = 0
    try:
        for label, keys, reform in passes:
            system = (
                None
                if reform is None
                else Microsimulation.default_tax_benefit_system(
                    reform=build_post_export_reform(reform)
                )
            )
            held.clear()
            monkeypatch.setattr(builder, "us_dataset_through", recording_through)
            through_pass_year = scorer._score(keys, label=label, reform_system=system)
            last_year = max(builder.PERIOD, *(key[1] for key in keys))
            years = list(range(builder.PERIOD, last_year + 1))
            assert held == [(last_year, years)] * scorer.n_batches, label

            single_years.clear()
            monkeypatch.setattr(builder, "us_dataset_through", engine_projection)
            projected = scorer._score(keys, label=label, reform_system=system)
            assert len(single_years) == scorer.n_batches, label
            assert extend_single_year_dataset(single_years[0]).years[-1] > latest

            assert set(through_pass_year) == set(projected) == set(keys), label
            for key in keys:
                assert _same_bytes(through_pass_year[key], projected[key]), (
                    label,
                    key,
                )
                compared += 1
            del system, through_pass_year, projected
    finally:
        scorer.close()
        rule_modules.close()

    assert compared == sum(len(keys) for _, keys, _ in passes)


def test_batches_read_from_their_files_equal_the_written_h5s_batches(
    builder, tmp_path
) -> None:
    """Each batch the scorer reads back from its file holds exactly
    the rows, columns, dtypes, values and weights of that household batch of a
    fixture H5 written by the engine's own writer, as the scorer selected it
    in memory before it kept batches in files."""
    from test_support.microcosm_build.us_post_export_batch_files import (
        assert_same_batch,
    )

    path = _write_engine_h5(builder, tmp_path, _GUARD_HOUSEHOLDS)
    written = builder._load_frame(path, expected_sha256=builder._sha256(path))
    expected = [
        builder.select_households_by_position(written, positions)
        for positions in builder.household_position_batches(written.n("household"), 3)
    ]
    scorer = builder._HouseholdBatchedPostExportScorer(
        path, maximum_microsim_batch_size=3
    )
    try:
        batches = scorer._batches()
        assert len(batches) == len(expected) == scorer.n_batches >= 2
        for number, selected in enumerate(expected):
            assert_same_batch(batches[number], selected)
    finally:
        scorer.close()
