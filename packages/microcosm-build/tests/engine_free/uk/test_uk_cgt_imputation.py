"""Tests split from packages/microcosm-build/tests/test_uk_cgt_imputation.py."""

# ruff: noqa: F403, F405
from microcosm.build.stochastic_assignment import (
    binomial_share_tolerance,
    keyed_tie_order,
    keyed_tie_uniforms,
    stable_identity_uniform,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime.cgt_imputation import UK_CGT_IMPUTATION_SEED
from test_support.microcosm_build.frame_contents import (
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.step_table_sharing import (
    SharingStep,
    check_input_unchanged_and_receipts_carried,
    check_no_fragmentation_warning,
    check_recorded_contents,
    check_result_shares_unchanged_columns,
)
from test_support.microcosm_build.uk_cgt_imputation import *


class TestTaxableIncomeProxy:
    def test_subtracts_the_personal_allowance(self) -> None:
        person = pd.DataFrame(
            {column: [0.0] for column in UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS}
        )
        person["employment_income"] = [30_000.0]

        proxy = uk_cgt_taxable_income_proxy(person, PARAMETERS)

        assert proxy[0] == pytest.approx(30_000.0 - 12_570.0)

    def test_tapers_the_allowance_above_the_threshold(self) -> None:
        person = pd.DataFrame(
            {column: [0.0, 0.0] for column in UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS}
        )
        # £120,000 tapers the allowance to £2,570; £130,000 removes it.
        person["employment_income"] = [120_000.0, 130_000.0]

        proxy = uk_cgt_taxable_income_proxy(person, PARAMETERS)

        assert proxy[0] == pytest.approx(120_000.0 - 2_570.0)
        assert proxy[1] == pytest.approx(130_000.0)

    def test_rejects_a_missing_component(self) -> None:
        person = pd.DataFrame({"employment_income": [1.0]})

        with pytest.raises(ValueError, match="components missing"):
            uk_cgt_taxable_income_proxy(person, PARAMETERS)


class TestWithinBandDraws:
    def test_truncated_exponential_matches_the_target_mean(self) -> None:
        rng = np.random.default_rng(0)
        quantiles = rng.random(200_000)

        for target in (30_000.0, 50_000.0, 70_000.0):
            draws = _truncated_exponential_quantile(
                quantiles, 25_000.0, 100_000.0, target
            )
            assert draws.min() >= 25_000.0
            assert draws.max() <= 100_000.0
            assert draws.mean() == pytest.approx(target, rel=5e-3)

    def test_midpoint_mean_degenerates_to_uniform(self) -> None:
        quantiles = np.asarray([0.0, 0.25, 0.5, 1.0])

        draws = _truncated_exponential_quantile(quantiles, 0.0, 100.0, 50.0)

        assert draws == pytest.approx([0.0, 25.0, 50.0, 100.0])

    def test_pareto_matches_the_published_mean(self) -> None:
        rng = np.random.default_rng(0)
        quantiles = rng.random(500_000)

        draws = _pareto_quantile(quantiles, 5_000_000.0, 11_357_000.0)

        assert draws.min() >= 5_000_000.0
        # alpha ~ 1.79 has a heavy tail; the sample mean converges slowly,
        # so hold it loosely and the median (analytic) tightly.
        assert draws.mean() == pytest.approx(11_357_000.0, rel=0.15)
        alpha = 11_357_000.0 / (11_357_000.0 - 5_000_000.0)
        assert np.median(draws) == pytest.approx(
            5_000_000.0 * 2.0 ** (1.0 / alpha), rel=5e-3
        )

    def test_pareto_stratum_means_average_to_the_published_mean(self) -> None:
        """A few dozen carriers still carry the open band's mean exactly."""
        for n in (1, 7, 30, 300):
            strata = np.arange(n, dtype=float)
            means = _pareto_stratum_means(
                strata / n, (strata + 1.0) / n, 5_000_000.0, 16_158_000.0
            )
            assert means.mean() == pytest.approx(16_158_000.0, rel=1e-9)
            assert (np.diff(means) > 0).all() if n > 1 else True
            assert means.min() >= 5_000_000.0
        iid = _pareto_quantile(
            np.random.default_rng(3).random(30), 5_000_000.0, 16_158_000.0
        )
        assert iid.mean() < 16_158_000.0

    def test_plan_amounts_carry_the_published_mean_under_unequal_weights(
        self,
    ) -> None:
        """Strata are proportional to weight, so the weighted mean is the plan's."""
        rng = np.random.default_rng(5)
        n = 40
        # Light rows hold the largest priors (the donors) and heavy rows the
        # smallest: equal strata would hand the tail to the light rows and
        # the weighted mean would fall far short of the published one.
        existing = np.linspace(1.0, 2.0, n)
        weights = np.where(existing > 1.5, 100.0, 900.0)
        person_id = np.arange(n)
        for plan, tolerance in (
            (
                _CellPlan(
                    5_000_000, np.inf, 5_000_000.0, 3_000.0, 16_158_000.0, False, False
                ),
                1e-9,
            ),
            (
                _CellPlan(
                    1_000_000,
                    2_000_000.0,
                    1_000_000.0,
                    9_000.0,
                    1_420_000.0,
                    False,
                    False,
                ),
                0.02,
            ),
        ):
            gains = np.zeros(n)
            _draw_plan_amounts(
                plan,
                person_id,
                person_id=person_id,
                existing=existing,
                weights=weights,
                rng=rng,
                new_gains=gains,
            )
            weighted_mean = float((gains * weights).sum() / weights.sum())
            assert weighted_mean == pytest.approx(plan.mean, rel=tolerance)
            # Rank order is preserved: a larger prior never draws less.
            order = np.argsort(existing)
            assert (np.diff(gains[order]) >= 0).all()
            assert gains.min() >= plan.effective_lower_bound

    def test_rejects_a_mean_outside_the_band(self) -> None:
        with pytest.raises(ValueError, match="does not sit inside"):
            _truncated_exponential_quantile(np.asarray([0.5]), 0.0, 10.0, 20.0)
        with pytest.raises(ValueError, match="must exceed"):
            _pareto_quantile(np.asarray([0.5]), 5_000_000.0, 4_000_000.0)


class TestImputation:
    def test_reaches_the_top_band_and_is_deterministic(self) -> None:
        distribution = _distribution()
        rows = 2_000
        rng = np.random.default_rng(1)
        gains = np.where(rng.random(rows) < 0.5, rng.lognormal(10, 1, rows), 0.0)
        incomes = rng.lognormal(10.5, 0.8, rows)
        frame = _frame(rows, gains=gains, incomes=incomes)

        first = impute_uk_capital_gains(frame, distribution, PARAMETERS)
        second = impute_uk_capital_gains(frame, distribution, PARAMETERS)

        drawn = first.table("person")["capital_gains"].to_numpy()
        assert (drawn == second.table("person")["capital_gains"].to_numpy()).all()
        assert drawn.max() >= 5_000_000.0, "no draw reached the open top band"

    def test_non_gainers_stay_at_zero_and_weights_pass_through(self) -> None:
        distribution = _distribution()
        frame = _frame(
            6,
            gains=[0.0, 0.0, 50_000.0, 20_000.0, 10_000.0, 5_000.0],
            incomes=[10_000.0] * 6,
        )

        result = impute_uk_capital_gains(frame, distribution, PARAMETERS)

        drawn = result.table("person")["capital_gains"].to_numpy()
        assert (drawn[:2] == 0.0).all()
        assert (drawn[2:] > 0.0).all()
        pd.testing.assert_frame_equal(
            result.table("household"), frame.table("household")
        )
        # The appended record is a conservation receipt for the terminal
        # family gate, not a mass change.
        assert result.mass_log[:-1] == frame.mass_log
        receipt = result.mass_log[-1]
        assert receipt.entity == "household"
        assert receipt.reason == UK_CGT_SPINE_MASS_CONSERVATION_REASON
        assert receipt.old_total == receipt.new_total
        assert receipt.declared_factor == 1.0

    def test_loss_makers_pass_through_byte_identical(self) -> None:
        # The certified candidate carries net losses: 49,640 of 1,157,100
        # person rows hold negative capital_gains (min -£72,374). The first
        # gated build failed on a blanket non-negativity guard over the whole
        # column; losses are legitimate pass-through content the published
        # surface says nothing about.
        distribution = _distribution()
        losses = [-72_374.0, -1_000.0, -0.5]
        frame = _frame(
            6,
            gains=[*losses, 0.0, 50_000.0, 20_000.0],
            incomes=[10_000.0] * 6,
        )

        result = impute_uk_capital_gains(frame, distribution, PARAMETERS)

        drawn = result.table("person")["capital_gains"].to_numpy()
        assert drawn[:3] == pytest.approx(losses)
        assert drawn[3] == 0.0
        assert (drawn[4:] > 0.0).all()
        receipt = result.mass_log[-1]
        assert receipt.reason == UK_CGT_SPINE_MASS_CONSERVATION_REASON

    def test_remainder_takes_advani_summers_amounts_inside_the_exempt_range(
        self,
    ) -> None:
        # One income band holds far more gainer mass than the published
        # taxpayers, so the ranking's tail lands in the sub-AEA remainder,
        # which the mapping places on the A&S surface (microcosm#970).
        distribution = _distribution(cell_people=10.0)
        rows = 3_000
        rng = np.random.default_rng(2)
        gains = rng.lognormal(9, 1.5, rows)
        frame = _frame(rows, gains=gains, incomes=np.full(rows, 20_000.0))

        result, report = impute_uk_capital_gains_with_report(
            frame,
            distribution,
            PARAMETERS,
            conditioning=load_hmrc_cgt_conditioning_facts(),
        )

        drawn = result.table("person")["capital_gains"].to_numpy()
        exempt = PARAMETERS.annual_exempt_amount
        remainder = drawn <= exempt
        assert remainder.any()
        assert (drawn[remainder] > 0.0).all()
        # The cap is gone: the remainder no longer sits at min(existing, AEA).
        capped = np.minimum(gains, exempt)
        assert not np.allclose(drawn[remainder], capped[remainder])
        # Rank-preserving within the (single) A&S band: a larger existing
        # gain never maps lower.
        order = np.argsort(gains[remainder], kind="stable")
        assert (np.diff(drawn[remainder][order]) >= 0.0).all()
        # Every amount's inverse quantile lies strictly inside (q0, q_aea).
        surface = advani_summers_rows(load_advani_summers_distribution())
        band = int(advani_summers_band_index(surface, np.asarray([20_000.0]))[0])
        knots = advani_summers_knots(surface[band])
        lower, upper = exempt_range_quantiles(knots, exempt)
        for amount in drawn[remainder]:
            assert lower < quantile_for_amount(knots, float(amount)) < upper
        # The receipt describes exactly the mapped population.
        receipt = report.remainder
        assert receipt["policy"] == UK_CGT_REMAINDER_POLICY
        assert receipt["resource"] == ADVANI_SUMMERS_RESOURCE
        assert receipt["resource_vintage"] == ADVANI_SUMMERS_VINTAGE
        assert receipt["income_measure"] == "component_sum_without_allowance"
        assert receipt["persons"] == int(remainder.sum())
        assert receipt["mass"] == pytest.approx(100.0 * remainder.sum())
        assert 0.0 < receipt["min_amount"] <= receipt["max_amount"] <= exempt
        assert receipt["bands_with_remainder"] == 1
        assert receipt["band_rows"][0]["zero_quantile"] == pytest.approx(lower)
        assert receipt["band_rows"][0]["exempt_quantile"] == pytest.approx(upper)
        assert len(receipt["resource_sha256"]) == 64
        assert report.evidence()["remainder"] == receipt

    def test_remainder_mapping_leaves_the_liable_set_and_amounts_untouched(
        self,
    ) -> None:
        # Review of PR #979: the remainder mapping must never reach the
        # published cells. Two different within-band surfaces change the
        # remainder amounts and nothing else.
        distribution = _distribution(cell_people=10.0)
        rows = 3_000
        rng = np.random.default_rng(2)
        gains = rng.lognormal(9, 1.5, rows)
        frame = _frame(rows, gains=gains, incomes=np.full(rows, 20_000.0))
        published = load_advani_summers_distribution()
        halved = {
            "rows": [
                {
                    **row,
                    **{
                        column: 0.5 * float(row[column])
                        for column in CGT_PRIOR_PERCENTILE_COLUMNS
                    },
                }
                for row in published["rows"]
            ]
        }

        first, _ = impute_uk_capital_gains_with_report(
            frame,
            distribution,
            PARAMETERS,
            conditioning=load_hmrc_cgt_conditioning_facts(),
        )
        second, _ = impute_uk_capital_gains_with_report(
            frame,
            distribution,
            PARAMETERS,
            conditioning=load_hmrc_cgt_conditioning_facts(),
            remainder_distribution=halved,
        )

        one = first.table("person")["capital_gains"].to_numpy()
        two = second.table("person")["capital_gains"].to_numpy()
        exempt = PARAMETERS.annual_exempt_amount
        liable = one > exempt
        np.testing.assert_array_equal(liable, two > exempt)
        np.testing.assert_array_equal(one[liable], two[liable])
        np.testing.assert_array_equal(one <= 0.0, two <= 0.0)
        np.testing.assert_array_equal(one[one <= 0.0], two[two <= 0.0])
        remainder = (one > 0.0) & (one <= exempt)
        assert remainder.any()
        assert not np.array_equal(one[remainder], two[remainder])
        assert (two[remainder] > 0.0).all() and (two[remainder] <= exempt).all()

    def test_remainder_mapping_is_stable_under_row_permutation(self) -> None:
        surface = advani_summers_rows(load_advani_summers_distribution())
        rng = np.random.default_rng(11)
        rows = 40
        existing = rng.lognormal(8, 1.0, rows)
        person_id = np.arange(100, 100 + rows)
        weight = rng.uniform(10.0, 500.0, rows)
        weight[:3] = 0.0  # zero-weight rows keep a nominal stratum
        income = rng.choice([5_000.0, 30_000.0, 150_000.0], rows)
        band_index = advani_summers_band_index(surface, income)

        def mapped(order: np.ndarray) -> np.ndarray:
            gains = existing[order].copy()
            _map_remainder_amounts(
                remainder=np.arange(rows),
                existing=existing[order],
                person_id=person_id[order],
                person_weight=weight[order],
                band_index=band_index[order],
                rows=surface,
                annual_exempt_amount=3_000.0,
                new_gains=gains,
            )
            result = np.empty(rows)
            result[order] = gains
            return result

        forward = mapped(np.arange(rows))
        shuffled = mapped(rng.permutation(rows))
        assert forward == pytest.approx(shuffled)
        assert (forward > 0.0).all() and (forward <= 3_000.0).all()
        # Within a band the map is monotone in the existing gain.
        for band in np.unique(band_index):
            members = np.flatnonzero(band_index == band)
            order = members[np.argsort(existing[members], kind="stable")]
            assert (np.diff(forward[order]) >= 0.0).all()

    def test_component_sum_income_is_the_pre_allowance_proxy(self) -> None:
        person = pd.DataFrame(
            {
                column: [1_000.0, 2_000.0]
                for column in UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS
            }
        )
        total = uk_cgt_component_sum_income(person)
        components = len(UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS)
        assert total == pytest.approx([1_000.0 * components, 2_000.0 * components])
        with pytest.raises(ValueError, match="missing"):
            uk_cgt_component_sum_income(person.drop(columns=["dividend_income"]))
        # Total income holds the profit after losses brought forward, which
        # the spine keeps apart in loss_relief (microcosm#1095).
        relieved = person.assign(loss_relief=[500.0, 5_000.0])
        assert uk_cgt_component_sum_income(relieved) == pytest.approx(
            [1_000.0 * components - 500.0, 2_000.0 * components - 2_000.0]
        )

    def test_allocation_preserves_the_existing_ranking(self) -> None:
        # Everyone sits in one income band, whose cells hold 100 people each
        # against person weights of 100 — so the £5m+ band holds exactly one
        # person of mass, and it must be the largest existing gainer.
        distribution = _distribution(cell_people=100.0)
        rows = 4_000
        rng = np.random.default_rng(3)
        gains = rng.lognormal(9, 2, rows)
        frame = _frame(rows, gains=gains, incomes=np.full(rows, 20_000.0))

        result = impute_uk_capital_gains(frame, distribution, PARAMETERS)
        drawn = result.table("person")["capital_gains"].to_numpy()

        ranked = np.argsort(-gains)
        assert drawn[ranked[0]] >= 5_000_000.0
        # Walking down the existing ranking, assigned gain bands never rise.
        taxpayer_mass = int(
            sum(100.0 for _ in HMRC_CGT_GAIN_BAND_LOWER_BOUNDS)
        )  # people of mass in the band, at weight 100 each -> 10 persons
        assigned = drawn[ranked[: taxpayer_mass // 100]]
        bands = np.digitize(assigned, HMRC_CGT_GAIN_BAND_LOWER_BOUNDS)
        assert (np.diff(bands) <= 0).all()

    def test_suppressed_cell_falls_back_to_the_band_mean(self) -> None:
        distribution = _distribution(suppress_top_low_income=True)
        rows = 4_000
        rng = np.random.default_rng(4)
        gains = rng.lognormal(9, 2, rows)
        frame = _frame(rows, gains=gains, incomes=np.full(rows, 20_000.0))

        result = impute_uk_capital_gains(frame, distribution, PARAMETERS)

        drawn = result.table("person")["capital_gains"].to_numpy()
        assert drawn.max() >= 5_000_000.0

    def test_summary_reports_achieved_against_published(self) -> None:
        distribution = _distribution()
        rows = 2_000
        rng = np.random.default_rng(5)
        gains = np.where(rng.random(rows) < 0.5, rng.lognormal(10, 1, rows), 0.0)
        frame = _frame(rows, gains=gains, incomes=np.full(rows, 20_000.0))

        result = impute_uk_capital_gains(frame, distribution, PARAMETERS)
        summary = summarize_uk_cgt_imputation(frame, result, distribution, PARAMETERS)

        conditioning = load_hmrc_cgt_conditioning_facts()
        assert len(summary.rows) == len(HMRC_CGT_GAIN_BAND_LOWER_BOUNDS)
        # Levels are the 2024-25 individual observations, not the joint's
        # own 2023-24 total.
        assert summary.published_taxpayer_mass == (
            conditioning.table1.individuals_taxpayers
        )
        assert summary.taxpayer_mass > 0
        assert (summary.rows["published_gains"] > 0).all()
        assert summary.rows["published_people"].sum() == pytest.approx(
            conditioning.table1.individuals_taxpayers
        )
        assert len(summary.age_rows) == len(conditioning.age_bands)
        assert len(summary.region_rows) == len(conditioning.regions)
        assert len(summary.age_by_band_rows) == len(conditioning.age_bands) * len(
            HMRC_CGT_GAIN_BAND_LOWER_BOUNDS
        )
        evidence = summary.evidence()
        assert {"rows", "age_rows", "region_rows", "age_by_band_rows"} <= set(evidence)

    def test_a_person_in_a_household_with_no_weight_is_refused_by_count(
        self, monkeypatch
    ) -> None:
        frame = _frame(2, gains=[1_000.0, 2_000.0], incomes=[20_000.0, 30_000.0])
        # A frame cannot be built with a person naming no household, so the
        # stored table is edited in place and the seam's revalidation skipped.
        frame._tables["person"].loc[1, "person_household_id"] = 434_343
        monkeypatch.setattr(
            cgt_imputation, "validate_uk_national_frame", lambda frame: None
        )
        with pytest.raises(ValueError) as caught:
            impute_uk_capital_gains_with_report(
                frame,
                _distribution(cell_people=10.0),
                PARAMETERS,
                conditioning=load_hmrc_cgt_conditioning_facts(),
            )
        # The refusal names no household and gives no count (microcosm#931).
        assert str(caught.value) == "Person rows reference households with no weight."


class TestWealthRanking:
    """Gainers take amounts in the order of a prior and wealth rank blend (#1014)."""

    def test_the_wealthiest_gainer_takes_the_top_band(self) -> None:
        # One income band whose cells hold 100 people against weights of 100,
        # so the GBP 5m+ band holds exactly one person of mass. The largest
        # prior gainer holds no wealth; a smaller one holds the most.
        distribution = _distribution(cell_people=100.0)
        rows = 4_000
        rng = np.random.default_rng(3)
        gains = rng.lognormal(9, 2, rows)
        order = np.argsort(-gains)
        largest, runner_up = order[0], order[1]
        wealth = rng.uniform(0.0, 1_000.0, rows)
        wealth[largest] = 0.0
        wealth[runner_up] = 1.0e9
        frame = _frame(
            rows, gains=gains, incomes=np.full(rows, 20_000.0), wealth=wealth
        )

        drawn = impute_uk_capital_gains(frame, distribution, PARAMETERS)
        drawn = drawn.table("person")["capital_gains"].to_numpy()

        assert drawn[runner_up] >= 5_000_000.0
        assert drawn[largest] < 5_000_000.0

    def test_the_blend_moves_who_carries_amounts_not_the_amounts(self) -> None:
        # Equal weights: the walks and plan strata are fixed by mass, so the
        # multiset of drawn amounts is the same whatever the wealth ordering.
        distribution = _distribution(cell_people=100.0)
        rows = 3_000
        rng = np.random.default_rng(11)
        gains = rng.lognormal(9, 2, rows)
        incomes = rng.choice([20_000.0, 60_000.0, 150_000.0], rows)
        prior_only = impute_uk_capital_gains(
            _frame(rows, gains=gains, incomes=incomes), distribution, PARAMETERS
        )
        blended = impute_uk_capital_gains(
            _frame(
                rows,
                gains=gains,
                incomes=incomes,
                wealth=rng.lognormal(11, 2, rows),
            ),
            distribution,
            PARAMETERS,
        )
        a = prior_only.table("person")["capital_gains"].to_numpy()
        b = blended.table("person")["capital_gains"].to_numpy()
        np.testing.assert_allclose(np.sort(a), np.sort(b))
        assert not np.array_equal(a, b)

    def test_the_receipt_declares_the_blend_and_reports_coherence(self) -> None:
        distribution = _distribution(cell_people=100.0)
        rows = 2_000
        rng = np.random.default_rng(5)
        gains = rng.lognormal(9, 2, rows)
        wealth = gains * rng.lognormal(0, 0.5, rows)
        _, report = impute_uk_capital_gains_with_report(
            _frame(rows, gains=gains, incomes=np.full(rows, 20_000.0), wealth=wealth),
            distribution,
            PARAMETERS,
            conditioning=load_hmrc_cgt_conditioning_facts(),
        )
        rank_key = report.evidence()["rank_key"]
        assert rank_key["wealth_rank_weight"] == UK_CGT_WEALTH_RANK_WEIGHT
        assert rank_key["investable_wealth_columns"] == list(
            UK_CGT_INVESTABLE_WEALTH_COLUMNS
        )
        coherence = rank_key["gains_wealth_spearman_within_income_band"]
        assert coherence["mass_weighted"] > 0.5

    def test_refuses_a_household_table_without_the_wealth_columns(self) -> None:
        rows = 50
        frame = _frame(
            rows, gains=np.full(rows, 10_000.0), incomes=np.full(rows, 20_000.0)
        )
        household = frame.table("household").drop(
            columns=[UK_CGT_INVESTABLE_WEALTH_COLUMNS[1]]
        )
        stripped = uk_national_frame(
            person=frame.table("person"),
            benunit=frame.table("benunit"),
            household=household,
            time_period="2023",
            household_weights=frame.weights_for("household").values,
        )
        with pytest.raises(ValueError, match="investable wealth"):
            impute_uk_capital_gains(stripped, _distribution(), PARAMETERS)


class TestStage:
    """The spine stage is the only CGT gains stage; the June wrapper is retired."""

    def test_stage_runs_end_to_end_on_the_vendored_surface(self) -> None:
        """The spine transform's own path, on the committed resource."""
        transform = uk_cgt_spine_stage_transform(_spine_stage(), parameters=PARAMETERS)
        incomes = [20_000.0, 55_000.0, 80_000.0, 120_000.0, 180_000.0, 400_000.0]
        frame = _frame(
            60,
            gains=[float(5_000 * (i + 1)) for i in range(60)],
            incomes=[incomes[i % 6] for i in range(60)],
        )

        result = transform(frame)

        drawn = result.table("person")["capital_gains"].to_numpy()
        assert (drawn >= 0).all()
        assert drawn.max() > 0
        assert result.mass_log[-1].reason == UK_CGT_SPINE_MASS_CONSERVATION_REASON

    def test_the_spine_declares_the_reviewed_stage(self) -> None:
        assert UK_CGT_SPINE_STAGE_NAME == "hmrc_cgt_gains_spine"
        assert _spine_stage().stage == UK_CGT_SPINE_STAGE_NAME

    def test_stage_checks_the_feed_pin_before_reading(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import copy

        from microcosm.build.uk_runtime import hmrc_capital_gains
        from microcosm.build.uk_runtime.ledger_fact_vendoring import (
            load_vendored_resource,
        )

        stale = copy.deepcopy(
            load_vendored_resource("hmrc_cgt_conditioning_facts.json")
        )
        stale["source_fact_feed"]["facts_sha256"] = "0" * 64
        monkeypatch.setattr(
            hmrc_capital_gains, "load_vendored_resource", lambda _name: stale
        )
        transform = uk_cgt_spine_stage_transform(_spine_stage(), parameters=PARAMETERS)
        frame = _frame(1, gains=[10_000.0], incomes=[20_000.0])

        with pytest.raises(ValueError, match="differs from the committed UK pin"):
            transform(frame)


def test_cgt_spine_parsed_inputs_match_the_resource_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = load_country_spec("uk")
    assert spec.sources is not None
    stage = spec.sources.stage_map()["hmrc_cgt_gains_spine"]
    distribution = _distribution(cell_people=10.0)
    frame = _frame(
        6,
        gains=[5_000.0, 20_000.0, 75_000.0, 300_000.0, 2_500_000.0, 0.0],
        incomes=[20_000.0, 40_000.0, 60_000.0, 120_000.0, 250_000.0, 20_000.0],
    )
    resolved: list[str] = []

    def load_distribution():
        resolved.append("distribution")
        return distribution

    def load_parameters(period):
        assert period == "2023"
        resolved.append("parameters")
        return PARAMETERS

    monkeypatch.setattr(
        cgt_imputation, "load_hmrc_cgt_joint_distribution", load_distribution
    )
    monkeypatch.setattr(cgt_imputation, "uk_cgt_policy_parameters", load_parameters)
    resource_transform = uk_cgt_spine_stage_transform(stage)
    from_resource = resource_transform(frame)
    assert resolved == ["distribution", "parameters"]

    def unexpected_loader(*_args, **_kwargs):
        raise AssertionError("parsed inputs must bypass source resolution")

    monkeypatch.setattr(
        cgt_imputation, "load_hmrc_cgt_joint_distribution", unexpected_loader
    )
    monkeypatch.setattr(
        cgt_imputation,
        "uk_cgt_policy_parameters",
        unexpected_loader,
    )
    seam_transform = uk_cgt_spine_stage_transform(
        stage,
        distribution=distribution,
        parameters=PARAMETERS,
    )
    from_seam = seam_transform(frame)

    assert uk_frame_content_identity(from_resource) == uk_frame_content_identity(
        from_seam
    )
    assert (
        resource_transform.checkpoint_metadata() == seam_transform.checkpoint_metadata()
    )


def test_spine_checkpoint_carries_the_remainder_receipt() -> None:
    """The spine receipt names the surface the sub-AEA remainder maps onto."""
    spec = load_country_spec("uk")
    assert spec.sources is not None
    stage = spec.sources.stage_map()["hmrc_cgt_gains_spine"]
    rows = 3_000
    rng = np.random.default_rng(12)
    frame = _frame(
        rows, gains=rng.lognormal(9, 1.5, rows), incomes=np.full(rows, 20_000.0)
    )
    transform = uk_cgt_spine_stage_transform(
        stage, distribution=_distribution(cell_people=10.0), parameters=PARAMETERS
    )

    result = transform(frame)

    drawn = result.table("person")["capital_gains"].to_numpy()
    remainder = (drawn > 0.0) & (drawn <= PARAMETERS.annual_exempt_amount)
    evidence = transform.checkpoint_metadata()["evidence"]
    receipt = evidence["allocation"]["remainder"]
    assert receipt["persons"] == int(remainder.sum()) > 0
    assert receipt["resource"] == ADVANI_SUMMERS_RESOURCE
    assert receipt["resource_vintage"] == ADVANI_SUMMERS_VINTAGE
    assert receipt["annual_exempt_amount"] == PARAMETERS.annual_exempt_amount
    assert evidence["remainder_mass"] == pytest.approx(receipt["mass"])
    assert evidence["stage"] == "hmrc_cgt_gains_spine"


class TestRealPublishedSurface:
    """The published 2024-25 values, vendored so CI cannot mask them.

    A synthetic distribution with feasible means hid that real cells imply
    a mean outside their band through rounding, crashing the stage on any
    population reaching those income bands.
    """

    def test_every_income_band_plans_without_raising(self) -> None:
        distribution = _real_distribution()

        for income in HMRC_CGT_INCOME_BAND_LOWER_BOUNDS:
            plans = _band_plans(
                distribution,
                income,
                annual_exempt_amount=PARAMETERS.annual_exempt_amount,
            )
            for plan in plans:
                if np.isinf(plan.gain_upper_bound):
                    assert plan.mean > plan.effective_lower_bound
                else:
                    assert (
                        plan.effective_lower_bound < plan.mean < plan.gain_upper_bound
                    )

    def test_infeasible_rounded_means_are_repaired_toward_the_boundary(self) -> None:
        distribution = _real_distribution()

        plans = _band_plans(
            distribution, 37700, annual_exempt_amount=PARAMETERS.annual_exempt_amount
        )
        by_band = {plan.gain_lower_bound: plan for plan in plans}

        # 1,000 people (rounded) holding £980m in the £1m-£2m band imply a
        # mean of £980,000, below the band; it clamps just inside.
        repaired = by_band[1_000_000]
        assert repaired.mean_repaired
        assert 1_000_000 < repaired.mean <= 1_020_000
        by_band_100k = {
            plan.gain_lower_bound: plan
            for plan in _band_plans(
                distribution,
                100_000,
                annual_exempt_amount=PARAMETERS.annual_exempt_amount,
            )
        }
        assert by_band_100k[1_000_000].mean_repaired
        assert not by_band[500_000].mean_repaired

    def test_imputation_runs_across_every_income_band(self) -> None:
        distribution = _real_distribution()
        rows = 3_000
        rng = np.random.default_rng(7)
        gains = np.where(rng.random(rows) < 0.6, rng.lognormal(10, 1.5, rows), 0.0)
        incomes = rng.choice(
            [20_000.0, 55_000.0, 80_000.0, 120_000.0, 180_000.0, 400_000.0], rows
        )
        frame = _frame(rows, gains=gains, incomes=incomes)

        proxy = uk_cgt_taxable_income_proxy(frame.table("person"), PARAMETERS)
        visited = set(
            np.asarray(HMRC_CGT_INCOME_BAND_LOWER_BOUNDS)[
                np.digitize(proxy, HMRC_CGT_INCOME_BAND_LOWER_BOUNDS[1:])
            ]
        )
        assert visited == set(HMRC_CGT_INCOME_BAND_LOWER_BOUNDS), (
            "fixture incomes must reach every published income band after "
            f"the Personal Allowance; missing {set(HMRC_CGT_INCOME_BAND_LOWER_BOUNDS) - visited}"
        )

        result = impute_uk_capital_gains(frame, distribution, PARAMETERS)

        drawn = result.table("person")["capital_gains"].to_numpy()
        assert np.isfinite(drawn).all()
        assert (drawn >= 0).all()
        redrawn = drawn[gains > 0]
        liable = redrawn[redrawn > PARAMETERS.annual_exempt_amount]
        # Every draw allocated to the liability distribution clears the AEA.
        assert liable.size > 0
        below = redrawn[(redrawn > 0) & (redrawn <= PARAMETERS.annual_exempt_amount)]
        # The remainder takes A&S within-band amounts in (0, AEA], never
        # band draws (microcosm#970).
        assert below.size == 0 or below.max() <= PARAMETERS.annual_exempt_amount
        assert below.size == 0 or below.min() > 0.0
        assert drawn.max() >= 5_000_000.0


class TestConditionedAllocation:
    """Age and region conditioning on the 2024-25 band vintage (microcosm#725)."""

    def test_joint_reconciles_with_the_table_2_1a_bands(self) -> None:
        conditioning = load_hmrc_cgt_conditioning_facts()
        distribution = _real_distribution()
        joint, band_rows = _joint_plans(
            distribution,
            conditioning,
            annual_exempt_amount=3_000.0,
        )
        folded = conditioning.size_bands_aggregated(HMRC_CGT_GAIN_BAND_LOWER_BOUNDS)
        for row in band_rows:
            lower = row["gain_lower_bound"]
            assert row["published_people"] == distribution.band_total(lower).individuals
            assert row["table2_1a_people"] == folded[lower][0]
            assert row["people_difference"] == 0.0
            assert abs(row["gains_difference"]) <= 1_000_000.0
            # Column reconciliation keeps each band near its published row.
            assert row["target_people"] == pytest.approx(
                row["published_people"], rel=0.15
            )
            for income_lower in HMRC_CGT_INCOME_BAND_LOWER_BOUNDS:
                plan = joint[(lower, income_lower)]
                assert plan.effective_lower_bound < plan.mean
                assert plan.mean < plan.gain_upper_bound
        assert sum(row["means_repaired"] for row in band_rows) == 2
        # The joint's mass is the published taxpayer count, column by column.
        assert sum(row["target_people"] for row in band_rows) == pytest.approx(
            conditioning.table1.individuals_taxpayers, rel=1e-9
        )

    def test_rake_meets_feasible_margins(self) -> None:
        conditioning = load_hmrc_cgt_conditioning_facts()
        joint, _ = _joint_plans(
            _real_distribution(), conditioning, annual_exempt_amount=3_000.0
        )
        rows = 6 * len(UK_CGT_AGE_GROUP_LOWER_BOUNDS) * len(UK_CGT_REGION_GROUP_LABELS)
        rng = np.random.default_rng(7)
        # Every (income band, age group, region group) cell has gainers, so
        # the seed is strictly positive and every margin is attainable.
        income_band = np.repeat(
            np.asarray(HMRC_CGT_INCOME_BAND_LOWER_BOUNDS), rows // 6
        )
        age_group = np.tile(
            np.repeat(
                np.arange(len(UK_CGT_AGE_GROUP_LOWER_BOUNDS)),
                len(UK_CGT_REGION_GROUP_LABELS),
            ),
            6,
        )
        region_group = np.tile(
            np.arange(len(UK_CGT_REGION_GROUP_LABELS)),
            rows // len(UK_CGT_REGION_GROUP_LABELS),
        )
        targets, report = _rake_allocation_targets(
            joint,
            conditioning,
            is_gainer=np.ones(rows, dtype=bool),
            person_weight=rng.uniform(50.0, 150.0, rows),
            income_band=income_band,
            age_group=age_group,
            region_group=region_group,
        )
        assert report["ipf_max_abs_margin_error"] < 1e-6
        assert report["gains_margin_max_abs_error"] < 1e-6
        assert report["ipf_zero_seed_cells"] == 0
        assert report["rake_rounds_used"] < report["rake_rounds"]
        assert targets.sum() == pytest.approx(report["joint_total_people"])
        raked_by_age = targets.sum(axis=(0, 1, 3))
        for index, lower in enumerate(UK_CGT_AGE_GROUP_LOWER_BOUNDS):
            assert raked_by_age[index] == pytest.approx(
                report["age_margin"][str(lower)]["normalised"], rel=1e-6
            )
            gains = report["gains_margin"][str(lower)]
            assert gains["attainable"] is True
            assert gains["raked"] == pytest.approx(gains["normalised"], rel=1e-6)
            assert gains["raked_mean"] == pytest.approx(gains["target_mean"], rel=1e-6)
        # The tilt is what carries the gains margin: 65+ hold 38 % of the
        # taxpayers but 32 % of the gains, so the older groups tilt down the
        # bands and the 45-64 groups, which hold over half the gains on a
        # third of the taxpayers, tilt up.
        assert report["gains_margin"]["75"]["tilt_lambda"] < 0.0
        assert report["gains_margin"]["55"]["tilt_lambda"] > 0.0
        # The 16-24 group's published mean (about GBP 80k) sits well below
        # the table's, so on a seed that spreads every group over the whole
        # band profile it tilts down too.
        assert report["gains_margin"]["16"]["tilt_lambda"] < 0.0

    def test_tilt_group_solves_an_attainable_mean_and_bounds_the_rest(self) -> None:
        group = np.full((3, 1, 2), 10.0)
        scaled_means = np.asarray([[0.1], [0.5], [1.0]])
        tilted, lam, attainable = _tilt_group(group, scaled_means, 0.8)
        assert attainable is True
        assert tilted.sum() == pytest.approx(group.sum())
        achieved = float((tilted * scaled_means[:, :, None]).sum() / tilted.sum())
        assert achieved == pytest.approx(0.8, abs=1e-9)
        assert lam > 0.0
        # A target outside the seeded cell means saturates at the bound and
        # keeps the count; the caller reports it rather than raising.
        tilted, lam, attainable = _tilt_group(group, scaled_means, 1.5)
        assert attainable is False
        assert tilted.sum() == pytest.approx(group.sum())
        assert tilted[2].sum() > 0.99 * tilted.sum()
        tilted, lam, attainable = _tilt_group(group, scaled_means, 0.05)
        assert attainable is False
        assert tilted[0].sum() > 0.99 * tilted.sum()

    def test_rake_reports_an_income_band_without_gainers(self) -> None:
        conditioning = load_hmrc_cgt_conditioning_facts()
        joint, _ = _joint_plans(
            _real_distribution(), conditioning, annual_exempt_amount=3_000.0
        )
        rows = 40
        targets, report = _rake_allocation_targets(
            joint,
            conditioning,
            is_gainer=np.ones(rows, dtype=bool),
            person_weight=np.full(rows, 100.0),
            income_band=np.full(rows, 0),
            age_group=np.arange(rows) % len(UK_CGT_AGE_GROUP_LOWER_BOUNDS),
            region_group=np.arange(rows) % len(UK_CGT_REGION_GROUP_LABELS),
        )
        assert report["income_bands_without_gainers"] == list(
            HMRC_CGT_INCOME_BAND_LOWER_BOUNDS[1:]
        )
        assert report["ipf_zero_seed_cells"] > 0
        # Nothing is invented for the empty bands.
        assert targets[:, 1:, :, :].sum() == 0.0

    def test_age_conditioning_moves_taxpayer_mass_toward_table_6(self) -> None:
        # Seven ages x twelve regions x six income bands, every combination
        # present with the same prior, so the margins are attainable and any
        # age shape in the result comes from the rake, not from the priors.
        # 24 persons per (age, region, income) combination at weight 500:
        # every cell holds more support than its raked target, and one
        # person is small next to every age group but 16-24 (4,000).
        rows = 7 * 12 * 6 * 24
        rng = np.random.default_rng(11)
        gains = rng.lognormal(10, 1, rows)
        incomes = np.asarray(
            # After the personal allowance these land in the six Table 3
            # taxable-income bands (45,000 would share band 0 with 20,000).
            [20_000.0, 55_000.0, 75_000.0, 120_000.0, 180_000.0, 300_000.0]
        )
        index = np.arange(rows)
        ages = np.asarray([20, 30, 40, 50, 60, 70, 80])[index % 7]
        regions = np.asarray(sorted(UK_CGT_REGION_GROUPS))[(index // 7) % 12]
        frame = _frame(
            rows,
            gains=gains,
            incomes=incomes[(index // 84) % 6],
            ages=ages,
            regions=regions,
            # Enough support in every cell that no cell scales down and
            # the pooled walk is never needed: the achieved shape is the rake's.
            weights=np.full(rows, 500.0),
        )
        conditioning = load_hmrc_cgt_conditioning_facts()

        result, report = impute_uk_capital_gains_with_report(
            frame, _real_distribution(), PARAMETERS, conditioning=conditioning
        )

        assert report.rake["ipf_max_abs_margin_error"] < 1e-3
        assert report.rake["gains_margin_max_abs_error"] < 1e-3
        assert report.rake["ipf_zero_seed_cells"] == 0
        drawn = result.table("person")["capital_gains"].to_numpy()
        liable = drawn > PARAMETERS.annual_exempt_amount
        weight = 500.0
        share = {
            lower: float(liable[ages_group == index].sum() * weight)
            for index, lower in enumerate(UK_CGT_AGE_GROUP_LOWER_BOUNDS)
            for ages_group in [np.digitize(ages, UK_CGT_AGE_GROUP_LOWER_BOUNDS[1:])]
        }
        total = sum(share.values())
        published = {
            band.lower_bound: band.taxpayers for band in conditioning.age_bands
        }
        # Uniform support would give each group a seventh; Table 6 gives
        # 16-24 under 1 % of taxpayers and 55-64 over a quarter.
        assert share[16] / total < 0.03
        assert share[55] / total > 0.20
        older = (share[65] + share[75]) / total
        published_older = (
            published[65] + published[75] + published[85]
        ) / conditioning.table1.individuals_taxpayers
        assert abs(older - published_older) < 0.10
        # The tail follows the same shape: no longer a working-age monopoly
        # (the #725 finding was 2 % at 65+ above GBP 2m). Read at GBP 500k
        # and above so the check rests on dozens of persons, not a handful.
        tail = drawn >= 500_000.0
        assert tail.sum() >= 30
        assert float((tail & (ages >= 65)).sum() / tail.sum()) > 0.2
        # The gains tilt: 65+ hold 32 % of published gains against 38 % of
        # taxpayers, and 45-64 hold 56 % of gains on 44 % of taxpayers. The
        # realised shares carry systematic-rounding and stratified-draw
        # noise, so read them against wide bands around the published ones.
        gains_by_age = {
            lower: float((drawn * liable)[ages_group == index].sum() * weight)
            for index, lower in enumerate(UK_CGT_AGE_GROUP_LOWER_BOUNDS)
            for ages_group in [np.digitize(ages, UK_CGT_AGE_GROUP_LOWER_BOUNDS[1:])]
        }
        gains_total = sum(gains_by_age.values())
        older_gains = (gains_by_age[65] + gains_by_age[75]) / gains_total
        assert 0.20 < older_gains < 0.45
        middle_gains = (gains_by_age[45] + gains_by_age[55]) / gains_total
        assert 0.40 < middle_gains < 0.70

    def test_fallback_meets_the_joint_where_a_cell_has_no_support(self) -> None:
        rows = 3_000
        rng = np.random.default_rng(13)
        gains = rng.lognormal(10, 1, rows)
        # Two thousand 45-year-old and a thousand 70-year-old Londoners: five
        # age groups and three region groups have no support, so the margins
        # conflict and the joint (applied last) splits each band between the
        # two supported cells by their age margins, 98,000 against 125,000.
        # The 65-74 cell then wants more than its 100,000 of support, scales
        # down, and the pooled walk over the unassigned 45-54 rows must carry
        # the shortfall. Weights of 100 keep one person smaller than the top
        # band's low-income target (a suppressed cell of roughly 130 people).
        frame = _frame(
            rows,
            gains=gains,
            incomes=np.full(rows, 20_000.0),
            ages=np.where(np.arange(rows) < 2_000, 45, 70),
            weights=np.full(rows, 100.0),
        )

        result, report = impute_uk_capital_gains_with_report(
            frame,
            _real_distribution(),
            PARAMETERS,
            conditioning=load_hmrc_cgt_conditioning_facts(),
        )

        assert report.rake["ipf_zero_seed_cells"] > 0
        assert report.fallback_released_mass > 0.0
        joint_rows = pd.DataFrame(report.joint_rows)
        low_income = joint_rows[joint_rows["income_lower_bound"] == 0]
        achieved = low_income["achieved_pass1"] + low_income["achieved_fallback"]
        # The band's pooled support (300,000 people) exceeds the low-income
        # column's 2024-25 target (292,000), so the joint is met in full
        # despite the empty conditioning cells; a person never splits, so
        # allow one weight of slack per band.
        assert (achieved + 100.0 >= low_income["target_people"]).all()
        assert abs(achieved.sum() - low_income["target_people"].sum()) < 100.0 * len(
            low_income
        )
        drawn = result.table("person")["capital_gains"].to_numpy()
        assert drawn.max() >= 5_000_000.0

    def test_rounding_errors_are_carried_across_cells_not_accumulated(self) -> None:
        # Heavy rows spread thinly over many cells: every cell's allotment
        # for most bands is below one person's weight, so each walk rounds
        # by up to a whole person. Without the carry the overshoots of
        # dozens of walks compound (the pooled walk can only add), and the
        # income band lands thousands of people over its raked total; with
        # it the walked total stays within one weight per band.
        rows = 7 * 12 * 6 * 3
        rng = np.random.default_rng(17)
        index = np.arange(rows)
        ages = np.asarray([20, 30, 40, 50, 60, 70, 80])[index % 7]
        regions = np.asarray(sorted(UK_CGT_REGION_GROUPS))[(index // 7) % 12]
        incomes = np.asarray(
            [20_000.0, 55_000.0, 75_000.0, 120_000.0, 180_000.0, 300_000.0]
        )[(index // 84) % 6]
        frame = _frame(
            rows,
            gains=rng.lognormal(10, 1, rows),
            incomes=incomes,
            ages=ages,
            regions=regions,
            weights=np.full(rows, 4_000.0),
        )
        result, report = impute_uk_capital_gains_with_report(
            frame,
            _real_distribution(),
            PARAMETERS,
            conditioning=load_hmrc_cgt_conditioning_facts(),
        )
        joint_rows = pd.DataFrame(report.joint_rows)
        achieved = joint_rows["achieved_pass1"] + joint_rows["achieved_fallback"]
        # Every income band has more support (84 rows x 4,000) than target,
        # so each (gain band, income band) walked total must sit within one
        # weight of its raked total: the carry bounds the error per band,
        # where dozens of independent cell roundings would not.
        assert (abs(achieved - joint_rows["target_people"]) <= 4_000.0 + 1e-6).all()
        carry = report.rounding_carry_out
        assert set(carry) == {str(b) for b in HMRC_CGT_INCOME_BAND_LOWER_BOUNDS}
        for income_lower, by_band in carry.items():
            for gain_lower, value in by_band.items():
                assert abs(value) <= 4_000.0 + 1e-6, (income_lower, gain_lower, value)
        drawn = result.table("person")["capital_gains"].to_numpy()
        assert (drawn > PARAMETERS.annual_exempt_amount).sum() > 0

    def test_unknown_region_and_missing_age_refuse(self) -> None:
        frame = _frame(
            4,
            gains=[1_000.0, 2_000.0, 3_000.0, 4_000.0],
            incomes=[20_000.0] * 4,
            regions=["LONDON", "LONDON", "MARS", "LONDON"],
        )
        with pytest.raises(ValueError, match="Unknown region name"):
            impute_uk_capital_gains(frame, _distribution(), PARAMETERS)

        person = frame.table("person").drop(columns=["age"])
        stripped = uk_national_frame(
            person=person,
            benunit=frame.table("benunit"),
            household=frame.table("household"),
            time_period="2023",
            household_weights=frame.weights_for("household").values,
        )
        with pytest.raises(ValueError, match="no age column"):
            impute_uk_capital_gains(stripped, _distribution(), PARAMETERS)

    def test_region_groups_cover_the_tier_once(self) -> None:
        assert set(UK_CGT_REGION_GROUPS.values()) == set(UK_CGT_REGION_GROUP_LABELS)
        assert UK_CGT_REGION_GROUPS["LONDON"] == "london"
        assert (
            UK_CGT_REGION_GROUPS["SOUTH_EAST"]
            == UK_CGT_REGION_GROUPS["EAST_OF_ENGLAND"]
        )

    def test_report_records_the_conditioning_resource(self) -> None:
        conditioning = load_hmrc_cgt_conditioning_facts()
        frame = _frame(
            12,
            gains=[float(10_000 * (i + 1)) for i in range(12)],
            incomes=[20_000.0] * 12,
        )
        _, report = impute_uk_capital_gains_with_report(
            frame, _distribution(), PARAMETERS, conditioning=conditioning
        )
        assert report.conditioning["resource_sha256"] == conditioning.resource_sha256
        assert report.conditioning["vintage_tax_year"] == 2024
        assert report.conditioning["joint_resource"] == "synthetic.json"
        assert report.conditioning["joint_vintage"] == "2024-25"
        assert report.conditioning["fallback_policy"] == "pooled_income_band_rank_walk"
        evidence = report.evidence()
        assert set(evidence) == {
            "band_rows",
            "joint_rows",
            "rake",
            "fallback_released_mass",
            "fallback_share_by_band",
            "conditioning",
            "rounding_carry_out",
            "remainder",
            "rank_key",
            "placement_by_row_type",
            "heaviest_placed_weight",
            "income_band_rows",
            "open_band",
            "placed_share_by_wealth_decile",
        }


def _leaves(value, path=""):
    """Every leaf of a nested receipt with its path; keys must be strings."""
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str), path
            yield from _leaves(item, f"{path}.{key}")
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[{index}]")
    else:
        yield path, value


class TestPlacementReceipts:
    """The redraw reports where its walk placed each row (microcosm#1045).

    Receipts only: the walk, the plan draws and the remainder mapping are
    untouched, so every receipt is checked against the drawn amounts (a
    placed row carries more than the exempt amount, a demoted gainer at most
    the exempt amount) and against the report's existing joint rows.
    """

    FAMILIES = 12
    COPIES = 5
    EXEMPT = PARAMETERS.annual_exempt_amount
    PLACEMENT_KEYS = (
        "placement_by_row_type",
        "heaviest_placed_weight",
        "income_band_rows",
        "open_band",
        "placed_share_by_wealth_decile",
    )

    def _support_copies(self, rows: int) -> np.ndarray:
        # Twelve families of five copies at the head of the household table,
        # laid out as the split stage writes them (the root first), then
        # unsplit households.
        family_rows = self.FAMILIES * self.COPIES
        return np.asarray([self.COPIES] * family_rows + [1] * (rows - family_rows))

    def _placed_frame(self, *, support: bool = True):
        rows = 1_200
        rng = np.random.default_rng(23)
        gains = np.where(rng.random(rows) < 0.1, 0.0, rng.lognormal(9, 2, rows))
        incomes = rng.choice([20_000.0, 60_000.0, 150_000.0], rows)
        copies = self._support_copies(rows)
        family = copies > 1
        # Copies are light and the wealthiest, so the wealth-ranked walk
        # seats most of them; plain rows are heavy and spread over a low
        # wealth range, so both row types have placed and demoted rows.
        weights = np.where(family, 20.0, 100.0)
        wealth = np.where(
            family,
            rng.uniform(1.0e6, 2.0e6, rows),
            rng.uniform(0.0, 1.0e3, rows),
        )
        frame = _frame(
            rows,
            gains=gains,
            incomes=incomes,
            weights=weights,
            wealth=wealth,
            support_copies=copies if support else None,
        )
        result, report = impute_uk_capital_gains_with_report(
            frame,
            _distribution(cell_people=100.0),
            PARAMETERS,
            conditioning=load_hmrc_cgt_conditioning_facts(),
        )
        drawn = result.table("person")["capital_gains"].to_numpy()
        return frame, report, drawn, weights, gains, family

    def test_frame_builder_flags_the_later_copies_of_each_family(self) -> None:
        frame, *_ = self._placed_frame()
        household = frame.table("household")
        copies = household[CGT_SUPPORT_COPIES_COLUMN].to_numpy()
        flags = household[HOUSEHOLD_IS_CGT_SUPPORT_COPY].to_numpy()
        family_rows = self.FAMILIES * self.COPIES
        assert copies.dtype == np.int64
        assert (copies[:family_rows] == self.COPIES).all()
        assert (copies[family_rows:] == 1).all()
        expected = [False, *([True] * (self.COPIES - 1))] * self.FAMILIES
        assert flags[:family_rows].tolist() == expected
        assert not flags[family_rows:].any()

    def test_placement_partitions_the_gainers_by_row_type(self) -> None:
        _, report, drawn, weights, gains, family = self._placed_frame()
        gainer = gains > 0.0
        placed = drawn > self.EXEMPT
        demoted = (drawn > 0.0) & ~placed
        assert placed.sum() > 0 and demoted.sum() > 0
        placement = report.placement_by_row_type
        assert placement["row_type_column"] == UK_CGT_SUPPORT_COPIES_COLUMN
        assert placement["row_type_column_present"] is True
        assert placement["gain_band_lower_bounds"] == list(
            HMRC_CGT_GAIN_BAND_LOWER_BOUNDS
        )
        by_type = placement["by_row_type"]
        assert list(by_type) == list(UK_CGT_PLACEMENT_ROW_TYPES)
        initial_band = (
            np.searchsorted(HMRC_CGT_GAIN_BAND_LOWER_BOUNDS, gains, side="right") - 1
        )
        for name, in_type in {"plain": ~family, "support_family": family}.items():
            block = by_type[name]
            assert block["persons"] == int(in_type.sum())
            assert block["person_mass"] == pytest.approx(weights[in_type].sum())
            assert block["gainers"] == int((in_type & gainer).sum())
            assert block["gainer_mass"] == pytest.approx(
                weights[in_type & gainer].sum()
            )
            assert block["placed_rows"] == int((in_type & placed).sum()) > 0
            assert block["demoted_rows"] == int((in_type & demoted).sum()) > 0
            assert block["placed_rows"] + block["demoted_rows"] == block["gainers"]
            assert block["placed_mass"] == pytest.approx(
                weights[in_type & placed].sum()
            )
            assert block["demoted_mass"] == pytest.approx(
                weights[in_type & demoted].sum()
            )
            assert block["placed_mass"] + block["demoted_mass"] == pytest.approx(
                block["gainer_mass"]
            )
            bands = block["by_initial_gain_band"]
            assert list(bands) == [str(b) for b in HMRC_CGT_GAIN_BAND_LOWER_BOUNDS]
            for key in ("placed_rows", "demoted_rows"):
                assert sum(b[key] for b in bands.values()) == block[key]
            for key in ("placed_mass", "demoted_mass"):
                assert sum(b[key] for b in bands.values()) == pytest.approx(block[key])
            for gi, lower in enumerate(HMRC_CGT_GAIN_BAND_LOWER_BOUNDS):
                in_band = in_type & (initial_band == gi)
                assert bands[str(lower)]["placed_rows"] == int((in_band & placed).sum())
                assert bands[str(lower)]["demoted_rows"] == int(
                    (in_band & demoted).sum()
                )
                assert bands[str(lower)]["demoted_mass"] == pytest.approx(
                    weights[in_band & demoted].sum()
                )
        assert by_type["plain"]["gainers"] + by_type["support_family"][
            "gainers"
        ] == int(gainer.sum())
        remainder = placement["remainder_mass_by_row_type"]
        assert list(remainder) == list(UK_CGT_PLACEMENT_ROW_TYPES)
        assert remainder["plain"] + remainder["support_family"] == pytest.approx(
            report.remainder["mass"]
        )
        assert remainder["support_family"] == by_type["support_family"]["demoted_mass"]

    def test_heaviest_placed_weight_is_the_heaviest_assigned_row(self) -> None:
        _, report, drawn, weights, _, _ = self._placed_frame()
        placed = drawn > self.EXEMPT
        heaviest = report.heaviest_placed_weight
        assert heaviest["overall"] == weights[placed].max() == 100.0
        assert heaviest["placed_rows"] == int(placed.sum())
        bounds = HMRC_CGT_GAIN_BAND_LOWER_BOUNDS
        redrawn_band = np.searchsorted(bounds, drawn, side="right") - 1
        by_band = heaviest["by_gain_band"]
        assert list(by_band) == [str(b) for b in bounds]
        for gi, lower in enumerate(bounds):
            in_band = placed & (redrawn_band == gi)
            expected = weights[in_band].max() if in_band.any() else 0.0
            assert by_band[str(lower)] == expected
        assert max(by_band.values()) == heaviest["overall"]
        by_cell = heaviest["by_cell"]
        assert list(by_cell) == [str(b) for b in bounds]
        for lower in bounds:
            cells = by_cell[str(lower)]
            assert list(cells) == [str(i) for i in HMRC_CGT_INCOME_BAND_LOWER_BOUNDS]
            # A placed row's redrawn band is its plan's band.
            assert max(cells.values()) == by_band[str(lower)]
        assert report.open_band["heaviest_placed_weight"] <= heaviest["overall"]

    def test_income_band_rows_follow_the_joint_residuals(self) -> None:
        _, report, drawn, weights, gains, _ = self._placed_frame()
        placed = drawn > self.EXEMPT
        joint_rows = pd.DataFrame(report.joint_rows)
        rows = report.income_band_rows
        assert [row["income_lower_bound"] for row in rows] == list(
            HMRC_CGT_INCOME_BAND_LOWER_BOUNDS
        )
        for row in rows:
            cells = joint_rows[
                joint_rows["income_lower_bound"] == row["income_lower_bound"]
            ]
            assert len(cells) == len(HMRC_CGT_GAIN_BAND_LOWER_BOUNDS)
            for key in ("target_people", "achieved_pass1", "achieved_fallback"):
                assert row[key] == pytest.approx(cells[key].sum(), abs=1e-6)
            assert row["achieved_people"] == pytest.approx(
                row["achieved_pass1"] + row["achieved_fallback"]
            )
            residual = float(cells["residual"].sum())
            assert row["residual"] == pytest.approx(residual, abs=1e-6)
            assert row["overshoot"] >= 0.0
            assert row["overshoot"] == pytest.approx(max(0.0, -residual), abs=1e-6)
            assert (
                row["heaviest_placed_weight"]
                <= report.heaviest_placed_weight["overall"]
            )
        assert sum(row["placed_rows"] for row in rows) == int(placed.sum())
        assert sum(row["placed_mass"] for row in rows) == pytest.approx(
            weights[placed].sum()
        )
        assert sum(row["gainers"] for row in rows) == int((gains > 0.0).sum())
        assert sum(row["gainer_mass"] for row in rows) == pytest.approx(
            weights[gains > 0.0].sum()
        )

    def test_open_band_reads_against_the_summary_band_rows(self) -> None:
        # Three thousand rows at weight 100 in one income column reach the
        # GBP 5m+ band on the published surface.
        rows = 3_000
        rng = np.random.default_rng(13)
        frame = _frame(
            rows,
            gains=rng.lognormal(10, 1, rows),
            incomes=np.full(rows, 20_000.0),
            weights=np.full(rows, 100.0),
        )
        distribution = _real_distribution()
        conditioning = load_hmrc_cgt_conditioning_facts()
        result, report = impute_uk_capital_gains_with_report(
            frame, distribution, PARAMETERS, conditioning=conditioning
        )
        summary = summarize_uk_cgt_imputation(
            frame,
            result,
            distribution,
            PARAMETERS,
            conditioning=conditioning,
            report=report,
        )
        top = summary.rows.iloc[-1]
        open_band = report.open_band
        assert open_band["gain_lower_bound"] == 5_000_000 == top["gain_lower_bound"]
        assert open_band["published_people"] == top["published_people"]
        assert open_band["published_gains"] == top["published_gains"]
        assert open_band["achieved_people"] == pytest.approx(top["achieved_people"])
        assert open_band["achieved_gains"] == pytest.approx(top["achieved_gains"])
        folded = conditioning.size_bands_aggregated(HMRC_CGT_GAIN_BAND_LOWER_BOUNDS)
        assert open_band["published_people"] == float(folded[5_000_000][0])
        assert open_band["published_gains"] == float(folded[5_000_000][1])
        assert open_band["target_people"] == report.band_rows[-1]["target_people"]
        drawn = result.table("person")["capital_gains"].to_numpy()
        in_open = drawn >= 5_000_000.0
        assert open_band["placed_rows"] == int(in_open.sum()) > 0
        assert open_band["heaviest_placed_weight"] == 100.0
        cells = open_band["by_income_band"]
        assert list(cells) == [str(i) for i in HMRC_CGT_INCOME_BAND_LOWER_BOUNDS]
        assert sum(c["target_people"] for c in cells.values()) == pytest.approx(
            open_band["target_people"]
        )
        assert sum(c["achieved_people"] for c in cells.values()) == pytest.approx(
            open_band["achieved_people"]
        )
        assert sum(c["placed_rows"] for c in cells.values()) == open_band["placed_rows"]
        # Only the lowest income column has gainers, so it carries the band.
        assert cells["0"]["achieved_people"] == pytest.approx(
            open_band["achieved_people"]
        )
        assert cells["0"]["heaviest_placed_weight"] == 100.0
        assert cells["0"]["target_people"] > 0.0
        assert summary.evidence()["allocation"]["open_band"] == open_band

    def test_placed_share_rises_with_the_wealth_decile(self) -> None:
        _, report, drawn, weights, gains, _ = self._placed_frame()
        placed = drawn > self.EXEMPT
        gainer = gains > 0.0
        block = report.placed_share_by_wealth_decile
        assert block["wealth_rank_weight"] == UK_CGT_WEALTH_RANK_WEIGHT
        assert block["investable_wealth_columns"] == list(
            UK_CGT_INVESTABLE_WEALTH_COLUMNS
        )
        deciles = block["deciles"]
        assert list(deciles) == [str(tenth) for tenth in range(1, 11)]
        assert sum(d["gainers"] for d in deciles.values()) == int(gainer.sum())
        assert sum(d["gainer_mass"] for d in deciles.values()) == pytest.approx(
            weights[gainer].sum()
        )
        assert sum(d["placed_rows"] for d in deciles.values()) == int(placed.sum())
        assert sum(d["placed_mass"] for d in deciles.values()) == pytest.approx(
            weights[placed].sum()
        )
        for decile in deciles.values():
            assert 0.0 <= decile["placed_share"] <= 1.0
            if decile["gainer_mass"] > 0.0:
                assert decile["placed_share"] == pytest.approx(
                    decile["placed_mass"] / decile["gainer_mass"]
                )
        # The support families hold every top wealth rank and the walk
        # seats the wealthiest first.
        assert deciles["10"]["placed_share"] > deciles["1"]["placed_share"]
        assert deciles["10"]["placed_share"] > 0.0
        by_income = block["by_income_band"]
        assert list(by_income) == [str(i) for i in HMRC_CGT_INCOME_BAND_LOWER_BOUNDS]
        for shares in by_income.values():
            assert list(shares) == list(deciles)
            assert all(0.0 <= share <= 1.0 for share in shares.values())
        # Income columns without gainers report zero shares, not gaps.
        assert set(by_income["50000"].values()) == {0.0}

    def test_a_frame_without_the_support_column_reports_every_row_plain(
        self,
    ) -> None:
        frame, report, drawn, _, gains, _ = self._placed_frame(support=False)
        assert UK_CGT_SUPPORT_COPIES_COLUMN not in frame.table("household").columns
        placement = report.placement_by_row_type
        assert placement["row_type_column_present"] is False
        support = placement["by_row_type"]["support_family"]
        assert support["persons"] == 0
        assert support["gainers"] == 0
        assert support["placed_mass"] == 0.0
        assert support["demoted_mass"] == 0.0
        plain = placement["by_row_type"]["plain"]
        assert plain["persons"] == len(gains)
        assert plain["gainers"] == int((gains > 0.0).sum())
        assert plain["placed_rows"] == int((drawn > self.EXEMPT).sum())
        remainder = placement["remainder_mass_by_row_type"]
        assert remainder["support_family"] == 0.0
        assert remainder["plain"] == pytest.approx(report.remainder["mass"])

    def test_every_placement_value_is_finite_and_json_serialisable(self) -> None:
        import json

        _, report, *_ = self._placed_frame()
        evidence = report.evidence()
        blocks = {key: evidence[key] for key in self.PLACEMENT_KEYS}
        leaves = list(_leaves(blocks))
        assert len(leaves) > 100
        for path, value in leaves:
            # Plain Python scalars, not numpy ones, so the sidecar can carry
            # the receipt as it stands.
            assert type(value) in {bool, int, float, str}, (path, type(value))
            if type(value) in {int, float}:
                assert np.isfinite(value), path
        json.dumps(blocks)

    def test_the_row_type_column_is_the_split_stage_column(self) -> None:
        assert UK_CGT_SUPPORT_COPIES_COLUMN == CGT_SUPPORT_COPIES_COLUMN
        assert UK_CGT_PLACEMENT_ROW_TYPES == ("plain", "support_family")

    def test_refuses_a_copy_count_below_one(self) -> None:
        rows = 30
        frame = _frame(
            rows,
            gains=np.full(rows, 10_000.0),
            incomes=np.full(rows, 20_000.0),
            support_copies=[1] * rows,
        )
        household = frame.table("household").copy()
        household.iloc[0, household.columns.get_loc(CGT_SUPPORT_COPIES_COLUMN)] = 0
        broken = uk_national_frame(
            person=frame.table("person"),
            benunit=frame.table("benunit"),
            household=household,
            time_period="2023",
            household_weights=frame.weights_for("household").values,
        )
        with pytest.raises(ValueError, match="copy count"):
            impute_uk_capital_gains(broken, _distribution(), PARAMETERS)


#: (employment income, age, region, gainers) per cell, gainers weighing 100
#: each against a synthetic joint of 300 people per (gain band, income band)
#: cell: three cells in the lowest income band, whose 65-74 cell is short of
#: its raked target so the band's pooled walk runs, and one cell in each of
#: two higher bands. One cell per band leaves the rake's final scaling, which
#: holds the joint, nothing to split there, so those bands' targets do not
#: move with the lowest band's cells.
_KEYED_CELLS = (
    (20_000.0, 30, "NORTH_EAST", 20),
    (20_000.0, 45, "LONDON", 60),
    (20_000.0, 70, "LONDON", 5),
    (55_000.0, 50, "SOUTH_EAST", 40),
    (70_000.0, 60, "WALES", 40),
)
#: The cells' labels: income band and age group by their lower bounds, then
#: the region group by its label.
_KEYED_CELL_LABELS = (
    "cell:0:25:rest_of_england",
    "cell:0:45:london",
    "cell:0:65:london",
    "cell:37700:45:south_east_and_east_of_england",
    "cell:50000:55:wales_scotland_northern_ireland",
)
#: A cell that walks before every other one in the lowest income band.
_KEYED_EARLY_CELL = (20_000.0, 20, "WALES", 15)
#: A second cell in the 37,700 income band, short of its raked target, so
#: that band's pooled walk runs too: above band 0 a band's position and its
#: lower bound differ, so the label test sees which one the key names.
_KEYED_SHORT_HIGHER_CELL = (55_000.0, 70, "LONDON", 5)


def _cells_frame(cells, *, zeroed=()) -> Frame:
    """One gainer per household for each ``(income, age, region, count)`` cell.

    Each cell draws its gains from its own seeded stream and keeps its rows'
    person ids, so appending a cell or zeroing one (``zeroed`` names cells by
    position; their rows hold no gains) leaves every other row as it was.
    """

    gains, incomes, ages, regions = [], [], [], []
    for index, (income, age, region, count) in enumerate(cells):
        drawn = np.random.default_rng((7, index)).lognormal(10.0, 1.2, count)
        gains.extend(np.zeros(count) if index in zeroed else drawn)
        incomes.extend([income] * count)
        ages.extend([age] * count)
        regions.extend([region] * count)
    rows = len(gains)
    return _frame(
        rows,
        gains=gains,
        incomes=incomes,
        ages=ages,
        regions=regions,
        weights=np.full(rows, 100.0),
    )


class _Peek:
    """Hands a call its rng and records each uniform the call reads from it."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.values: list[float] = []

    def random(self) -> float:
        value = float(self.inner.random())
        self.values.append(value)
        return value


def _labelled_draws(frame: Frame):
    """Run the redraw, recording each walk's and plan's uniforms by label.

    A label comes from the call's own arguments, never from the uniform it
    is handed: a walk over the whole gainer set of a cell no walk has covered
    is that cell's walk, every later walk is its income band's pooled walk,
    and a plan is its gain band and its members' income band. Returns the new
    gains by person id and ``{label: (uniforms read, member person ids)}``.
    """

    person = frame.table("person")
    regions = frame.table("household").set_index("household_id")["region"]
    region = person["person_household_id"].map(regions).to_numpy()
    proxy = uk_cgt_taxable_income_proxy(person, PARAMETERS)
    income = np.asarray(HMRC_CGT_INCOME_BAND_LOWER_BOUNDS)[
        np.digitize(proxy, HMRC_CGT_INCOME_BAND_LOWER_BOUNDS[1:])
    ]
    age = np.asarray(UK_CGT_AGE_GROUP_LOWER_BOUNDS)[
        np.digitize(person["age"].to_numpy(), UK_CGT_AGE_GROUP_LOWER_BOUNDS[1:])
    ]
    cell = np.asarray(
        [
            f"{band}:{group}:{UK_CGT_REGION_GROUPS[name]}"
            for band, group, name in zip(income, age, region, strict=True)
        ]
    )
    gainer = person["capital_gains"].to_numpy() > 0.0
    person_id = person["person_id"].to_numpy()
    walk = cgt_imputation._walk_bands
    plan = cgt_imputation._draw_plan_amounts
    draws: dict[str, tuple[list[float], np.ndarray]] = {}
    pooled = False

    def band_of(members: np.ndarray) -> str:
        (band,) = {label.split(":")[0] for label in cell[members]}
        return band

    def record(label: str, peek: _Peek, members: np.ndarray) -> None:
        assert label not in draws, label
        draws[label] = (peek.values, np.sort(person_id[members]))

    def recording_walk(**kwargs):
        nonlocal pooled
        peek = _Peek(kwargs["rng"])
        result = walk(**{**kwargs, "rng": peek})
        members = np.asarray(kwargs["ranked"])
        first = cell[members[0]]
        whole = np.flatnonzero(gainer & (cell == first))
        if (
            not pooled
            and f"cell:{first}" not in draws
            and np.array_equal(np.sort(members), whole)
        ):
            record(f"cell:{first}", peek, members)
        else:
            pooled = True
            record(f"pool:{band_of(members)}", peek, members)
        return result

    def recording_plan(plan_cell, members, **kwargs):
        peek = _Peek(kwargs["rng"])
        plan(plan_cell, members, **{**kwargs, "rng": peek})
        members = np.asarray(members)
        record(f"plan:{plan_cell.gain_lower_bound}:{band_of(members)}", peek, members)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cgt_imputation, "_walk_bands", recording_walk)
        patch.setattr(cgt_imputation, "_draw_plan_amounts", recording_plan)
        result, _ = impute_uk_capital_gains_with_report(
            frame,
            _distribution(cell_people=300.0),
            PARAMETERS,
            conditioning=load_hmrc_cgt_conditioning_facts(),
        )
    drawn = result.table("person")
    gains = pd.Series(
        drawn["capital_gains"].to_numpy(), index=drawn["person_id"].to_numpy()
    ).sort_index()
    return gains, draws


def _label_band(label: str) -> str:
    """The income band a walk's or plan's label names."""

    kind, *parts = label.split(":")
    return parts[1] if kind == "plan" else parts[0]


class TestKeyedWalkOffsets:
    """Each walk's offset and each plan's jitter is an identity-keyed uniform
    on its own label, not the next draw of one shared stream (microcosm#931).

    The keying fixes the uniforms and nothing more. The rounding carry runs
    through an income band's cells, the pooled walk takes the band's net
    shortfall over its unassigned gainers, and a plan stratifies members
    pooled from every cell, so a change in one cell can still move the
    assignments and amounts of other cells in its income band, and a plan's
    amounts whenever its members change. These tests assert the uniforms the
    keying fixes, and members and amounts only in income bands whose targets
    the change leaves alone.
    """

    @pytest.mark.parametrize(
        ("cells", "added", "pools"),
        [
            (_KEYED_CELLS, set(), {"pool:0"}),
            (
                (*_KEYED_CELLS, _KEYED_SHORT_HIGHER_CELL),
                {"cell:37700:65:london"},
                {"pool:0", "pool:37700"},
            ),
        ],
        ids=["lowest_band_pools", "a_higher_band_pools_too"],
    )
    def test_each_walk_and_plan_reads_one_uniform_keyed_on_its_label(
        self, cells, added: set[str], pools: set[str]
    ) -> None:
        """A pooled walk is keyed on its income band's lower bound. In band 0
        that is also the band's position, so the second frame makes the
        37,700 band pool as well, where a key on the position (pool:1) or on
        the lowest band (pool:0) reads another label's uniform."""

        _, draws = _labelled_draws(_cells_frame(cells))

        walked = {label for label in draws if label.startswith("cell:")}
        assert walked == set(_KEYED_CELL_LABELS) | added
        assert {label for label in draws if label.startswith("pool:")} == pools
        plans = {label for label in draws if label.startswith("plan:")}
        assert {_label_band(label) for label in plans} == {"0", "37700", "50000"}
        for label, (uniforms, _) in draws.items():
            kind = "jitter" if label.startswith("plan:") else "offset"
            salt = f"hmrc_cgt_gains_spine:{kind}:2023"
            assert uniforms == [
                stable_identity_uniform(label, seed=UK_CGT_IMPUTATION_SEED, salt=salt)
            ], label

    def test_the_build_period_salts_every_offset_and_jitter(self, monkeypatch) -> None:
        frame = _cells_frame(_KEYED_CELLS)
        _, before = _labelled_draws(frame)
        monkeypatch.setattr(cgt_imputation, "uk_time_period", lambda frame: 2024)
        _, after = _labelled_draws(frame)

        shared = set(before) & set(after)
        assert set(_KEYED_CELL_LABELS) <= shared
        for label in shared:
            kind = "jitter" if label.startswith("plan:") else "offset"
            salt = f"hmrc_cgt_gains_spine:{kind}:2024"
            assert after[label][0] == [
                stable_identity_uniform(label, seed=UK_CGT_IMPUTATION_SEED, salt=salt)
            ], label
            assert after[label][0] != before[label][0], label

    @pytest.mark.parametrize(
        "change", ["an earlier cell gains members", "a cell skips"]
    )
    def test_a_uniform_holds_when_other_cells_skip_or_gain_members(
        self, change: str
    ) -> None:
        """Either change adds or drops a walk before the others in the lowest
        income band, which moved every later draw of the shared stream; a
        keyed uniform stays with its label. The higher income bands' cells
        and plans then take the same members and amounts, since the rake
        leaves those one-cell bands' targets where they were."""

        base_gains, base = _labelled_draws(_cells_frame(_KEYED_CELLS))
        if change == "an earlier cell gains members":
            frame = _cells_frame((*_KEYED_CELLS, _KEYED_EARLY_CELL))
            added, dropped = {"cell:0:16:wales_scotland_northern_ireland"}, set()
        else:
            frame = _cells_frame(_KEYED_CELLS, zeroed=(0,))
            added, dropped = set(), {"cell:0:25:rest_of_england"}
        gains, draws = _labelled_draws(frame)

        cells = {label for label in draws if label.startswith("cell:")}
        assert cells == (set(_KEYED_CELL_LABELS) | added) - dropped
        shared = set(draws) & set(base)
        # The walks after the change, the pooled walk among them, still read.
        assert set(_KEYED_CELL_LABELS[1:]) - dropped <= shared
        assert "pool:0" in shared
        for label in shared:
            assert draws[label][0] == base[label][0], label
        # Nothing in the higher income bands moves.
        higher = {label for label in base if _label_band(label) != "0"}
        assert {label for label in draws if _label_band(label) != "0"} == higher
        for label in higher:
            members = base[label][1]
            np.testing.assert_array_equal(draws[label][1], members, err_msg=label)
            np.testing.assert_array_equal(
                gains[members].to_numpy(), base_gains[members].to_numpy(), err_msg=label
            )

    def test_the_redraw_does_not_depend_on_the_row_order(self) -> None:
        frame = _cells_frame((*_KEYED_CELLS, _KEYED_EARLY_CELL))
        person = frame.table("person")
        order = np.random.default_rng(5).permutation(len(person))
        shuffled = uk_national_frame(
            person=person.iloc[order].reset_index(drop=True),
            benunit=frame.table("benunit"),
            household=frame.table("household"),
            time_period="2023",
            household_weights=frame.weights_for("household").values,
        )

        gains, draws = _labelled_draws(frame)
        shuffled_gains, shuffled_draws = _labelled_draws(shuffled)

        pd.testing.assert_series_equal(shuffled_gains, gains, check_exact=True)
        assert set(shuffled_draws) == set(draws)
        for label, (uniforms, members) in draws.items():
            assert shuffled_draws[label][0] == uniforms, label
            np.testing.assert_array_equal(shuffled_draws[label][1], members)


#: The rank ties' salt on the helper frames, built for 2023.
_RANK_TIE = {
    "seed": UK_CGT_IMPUTATION_SEED,
    "salt": "hmrc_cgt_gains_spine:rank_tie:2023",
}


def _redrawn(frame: Frame) -> pd.Series:
    result, _ = impute_uk_capital_gains_with_report(
        frame,
        _distribution(cell_people=300.0),
        PARAMETERS,
        conditioning=load_hmrc_cgt_conditioning_facts(),
    )
    person = result.table("person")
    return pd.Series(
        person["capital_gains"].to_numpy(), index=person["person_id"].to_numpy()
    ).sort_index()


class TestRankTies:
    """Gainers tied on a rank take the order of one identity-keyed uniform
    each, then of their person ids, not of their ids alone, which handed
    every tie to the lowest id range: the first copy or clone of a household
    (microcosm#931)."""

    def test_ranked_orders_ties_by_the_keyed_uniform_then_person_id(self) -> None:
        person_id = np.asarray([40, 41, 42, 43, 44, 45, 46], dtype=np.int64)
        key = np.asarray([0.9, 0.5, 0.5, 0.5, 0.5, 0.2, 0.7])
        tie = keyed_tie_uniforms(person_id, **_RANK_TIE)
        indices = np.arange(len(key))

        ranked = cgt_imputation._ranked(
            indices, person_id=person_id, existing=key, tie=tie
        )

        # The shared helper's order on the negated key.
        np.testing.assert_array_equal(
            ranked, keyed_tie_order(-key, person_id, **_RANK_TIE)
        )
        tied = person_id[ranked[2:6]]
        assert tied.tolist() == person_id[1:5][np.argsort(tie[1:5])].tolist()
        assert tied.tolist() != [41, 42, 43, 44]
        # Without the uniforms, person_id alone breaks ties, as before.
        np.testing.assert_array_equal(
            cgt_imputation._ranked(indices, person_id=person_id, existing=key),
            np.lexsort((person_id, -key)),
        )
        # On distinct keys the uniforms move nothing.
        distinct = np.asarray([0.9, 0.6, 0.5, 0.4, 0.3, 0.2, 0.7])
        np.testing.assert_array_equal(
            cgt_imputation._ranked(
                indices, person_id=person_id, existing=distinct, tie=tie
            ),
            np.lexsort((person_id, -distinct)),
        )

    def test_a_plan_and_the_remainder_give_ties_the_keyed_order_reversed(
        self,
    ) -> None:
        # Both walk the rank ascending, so the member of a tie with the
        # higher uniform takes the lower stratum, where the id order gave it
        # to the higher person id.
        person_id = np.arange(10, 16, dtype=np.int64)
        existing = np.asarray([1.0, 2.0, 2.0, 2.0, 3.0, 4.0])
        weights = np.full(6, 100.0)
        tie = keyed_tie_uniforms(person_id, **_RANK_TIE)
        tied = np.asarray([1, 2, 3])
        keyed_low_first = tied[np.argsort(-tie[tied])]
        assert keyed_low_first.tolist() != tied[::-1].tolist()
        plan = _CellPlan(
            1_000_000, 2_000_000.0, 1_000_000.0, 9_000.0, 1_420_000.0, False, False
        )

        def strata(gains: np.ndarray) -> list[int]:
            return tied[np.argsort(gains[tied])].tolist()

        for tie_argument, expected in ((tie, keyed_low_first), (None, tied[::-1])):
            gains = np.zeros(6)
            _draw_plan_amounts(
                plan,
                np.arange(6),
                person_id=person_id,
                existing=existing,
                weights=weights,
                rng=cgt_imputation._KeyedOffset(0.5),
                new_gains=gains,
                tie=tie_argument,
            )
            assert strata(gains) == expected.tolist()

        surface = advani_summers_rows(load_advani_summers_distribution())
        band_index = advani_summers_band_index(surface, np.full(6, 30_000.0))
        for tie_argument, expected in ((tie, keyed_low_first), (None, tied[::-1])):
            gains = existing.copy()
            _map_remainder_amounts(
                remainder=np.arange(6),
                existing=existing,
                person_id=person_id,
                person_weight=weights,
                band_index=band_index,
                rows=surface,
                annual_exempt_amount=3_000.0,
                new_gains=gains,
                tie=tie_argument,
            )
            assert strata(gains) == expected.tolist()

    def test_clone_zero_ranks_first_among_tied_clones_at_its_share(self) -> None:
        # Sixty source gainers, each as three geographic clones tied on the
        # rank key: by person id, clone 0 ranked first in every family; keyed
        # on each clone's own id, in about a third of them, inside the
        # four-sigma binomial band.
        families, clone_count = 60, 3
        sources = np.arange(1, families + 1, dtype=np.int64) * 1_000 + 1
        person_id = np.concatenate(
            [
                sources,
                *(
                    copy_id_table.mint(sources, "geographic_support", k)
                    for k in range(1, clone_count)
                ),
            ]
        )
        clone = np.repeat(np.arange(clone_count), families)
        key = np.tile(np.linspace(0.1, 0.9, families), clone_count)
        indices = np.arange(len(key))

        def firsts(tie) -> np.ndarray:
            ranked = cgt_imputation._ranked(
                indices, person_id=person_id, existing=key, tie=tie
            )
            blocks = ranked.reshape(families, clone_count)
            assert (np.ptp(key[blocks], axis=1) == 0.0).all()
            return clone[blocks[:, 0]]

        share = float((firsts(keyed_tie_uniforms(person_id, **_RANK_TIE)) == 0).mean())
        band = binomial_share_tolerance(
            target=1 / clone_count, rows=families, sigma=4.0
        )
        assert abs(share - 1 / clone_count) <= band
        assert float((firsts(None) == 0).mean()) == 1.0

    def test_every_walk_plan_and_the_remainder_rank_on_one_keyed_draw(
        self, monkeypatch
    ) -> None:
        # One uniform per person, keyed on person_id under the stage's seed
        # and salted with the build period, reaches every _ranked call.
        frame = _cells_frame((*_KEYED_CELLS, _KEYED_EARLY_CELL))
        calls: list[np.ndarray | None] = []
        ranked = cgt_imputation._ranked

        def recording(indices, **kwargs):
            calls.append(kwargs["tie"])
            return ranked(indices, **kwargs)

        monkeypatch.setattr(cgt_imputation, "_ranked", recording)
        _redrawn(frame)

        person_id = frame.table("person")["person_id"].to_numpy()
        expected = stable_identity_uniforms(person_id, **_RANK_TIE)
        # Six cell walks, the pooled walk, the plans and the remainder's bands.
        assert len(calls) > 7
        for tie in calls:
            np.testing.assert_array_equal(tie, expected)

    def test_tied_rank_keys_redraw_whatever_the_row_order(self) -> None:
        # Wealth in six-row families, as the high-value copies carry it, ties
        # the blended rank key; the redraw is still the same, gainer by
        # gainer, under a row permutation.
        rng = np.random.default_rng(44)
        rows = 1_200
        wealth = np.repeat(rng.lognormal(11.0, 1.5, rows // 6), 6)
        frame = _frame(
            rows,
            gains=np.where(rng.random(rows) < 0.6, rng.lognormal(10, 1.4, rows), 0.0),
            incomes=rng.lognormal(10.6, 0.7, rows),
            wealth=wealth,
            weights=rng.uniform(50.0, 400.0, rows),
        )
        person = frame.table("person")
        gainer = person["capital_gains"].to_numpy() > 0.0
        key, _ = cgt_imputation._allocation_rank_key(
            person, frame.table("household"), person["capital_gains"].to_numpy()
        )
        assert pd.Series(key[gainer]).duplicated().any()
        order = np.random.default_rng(5).permutation(rows)
        shuffled = uk_national_frame(
            person=person.iloc[order].reset_index(drop=True),
            benunit=frame.table("benunit"),
            household=frame.table("household"),
            time_period="2023",
            household_weights=frame.weights_for("household").values,
        )

        def redrawn(frame: Frame) -> pd.Series:
            result, _ = impute_uk_capital_gains_with_report(
                frame,
                _real_distribution(),
                PARAMETERS,
                conditioning=load_hmrc_cgt_conditioning_facts(),
            )
            drawn = result.table("person")
            return pd.Series(
                drawn["capital_gains"].to_numpy(), index=drawn["person_id"].to_numpy()
            ).sort_index()

        pd.testing.assert_series_equal(
            redrawn(shuffled), redrawn(frame), check_exact=True
        )

    def test_untied_rank_keys_redraw_as_the_id_order_did(self, monkeypatch) -> None:
        # Equal wealth leaves the prior ranking in charge, and distinct priors
        # tie no key, so the redraw is the id order's bit for bit; the
        # uniforms reorder exact ties alone.
        frame = _cells_frame((*_KEYED_CELLS, _KEYED_EARLY_CELL))
        keyed = _redrawn(frame)
        monkeypatch.setattr(
            cgt_imputation, "keyed_tie_uniforms", lambda *args, **kwargs: None
        )
        pd.testing.assert_series_equal(_redrawn(frame), keyed, check_exact=True)


def test_the_gains_wealth_correlation_rests_on_source_households_at_any_k() -> None:
    """A band's correlation is given where three or more source households
    carry its persons, counted once however many geographic clones repeat
    them: one household's clones, whose rows would meet a floor of three rows,
    read "<3", and three clones give the one-clone receipt (microcosm#931)."""

    rng = np.random.default_rng(11)
    persons = 42
    values = rng.lognormal(9.0, 1.0, persons)
    wealth = values * rng.lognormal(0.0, 0.3, persons)
    band = np.r_[np.full(40, 20_000), np.full(2, 150_000)]
    sources = np.r_[np.repeat(np.arange(20), 2), np.full(2, 99)]
    weights = np.full(persons, 30.0)
    receipts = {
        clones: cgt_imputation._within_band_spearman(
            np.tile(values, clones),
            np.tile(wealth, clones),
            np.tile(band, clones),
            np.tile(weights / clones, clones),
            np.tile(sources, clones),
        )
        for clones in (1, 3)
    }
    one, three = receipts[1], receipts[3]
    assert one["by_income_band"]["150000"] == three["by_income_band"]["150000"] == "<3"
    assert three["by_income_band"]["20000"] == pytest.approx(
        one["by_income_band"]["20000"]
    )
    assert three["mass_weighted"] == pytest.approx(one["mass_weighted"])
    assert one["mass_weighted"] == pytest.approx(one["by_income_band"]["20000"])


def test_only_the_cgt_income_proxy_sums_its_components() -> None:
    """Every CGT stage bands people on one income, the proxy's sum, whose
    trading profit counts after the losses brought forward (microcosm#1095).
    The incidence clone and anchor summed the components themselves and read
    the profit before those losses (microcosm#1879). So no module of the
    build but cgt_imputation selects the component columns or loops over
    them: the others call the proxy, and name the components only to declare
    them."""
    import ast
    import inspect
    from pathlib import Path

    from microcosm.build.uk_runtime import cgt_imputation

    def names_components(node: ast.AST) -> bool:
        return any(
            isinstance(child, ast.Name)
            and child.id == "UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS"
            for child in ast.walk(node)
        )

    proxy = Path(inspect.getfile(cgt_imputation))
    sums = []
    for path in sorted(proxy.parents[1].rglob("*.py")):
        if path == proxy:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            selects = isinstance(node, ast.Subscript) and names_components(node.slice)
            loops = isinstance(node, (ast.For, ast.comprehension)) and names_components(
                node.iter
            )
            if selects or loops:
                # A comprehension carries no line of its own; its iterable does.
                line = getattr(node, "lineno", None) or node.iter.lineno
                sums.append(f"{path.name}:{line}")
    assert not sums, sums


# --- the stage shares the columns it leaves unchanged ------------------------


def _gains_frame() -> Frame:
    """One person in each age, region and income cell, most of them gainers."""

    incomes = np.asarray([20_000.0, 55_000.0, 75_000.0, 120_000.0, 180_000.0])
    ages = np.asarray([20, 30, 40, 50, 60, 70, 80])
    regions = np.asarray(sorted(UK_CGT_REGION_GROUPS))
    rows = incomes.size * ages.size * regions.size
    position = np.arange(rows)
    rng = np.random.default_rng(23)
    gains = np.where(rng.random(rows) < 0.7, rng.lognormal(9.5, 1.4, rows), 0.0)
    gains[:5] = -2_000.0
    return with_receipts(
        with_platform_independent_floats(
            _frame(
                rows,
                gains=gains,
                incomes=incomes[position % incomes.size],
                ages=ages[(position // incomes.size) % ages.size],
                regions=regions[(position // (incomes.size * ages.size))],
                wealth=rng.lognormal(11.0, 1.5, rows),
            )
        )
    )


def _redraw_gains(frame: Frame) -> Frame:
    return uk_cgt_spine_stage_transform(_spine_stage(), parameters=PARAMETERS)(frame)


#: The stage, which also runs ``impute_uk_capital_gains_with_report``. It
#: rewrites ``capital_gains`` and adds no column. The redrawn amounts go
#: through ``np.exp``, ``np.log1p`` and ``np.power``, whose last bit can differ
#: between machines, so the result's floats are rounded before they are
#: digested.
_SHARING_STEPS = {
    "cgt_imputation.UKCGTSpineStageTransform.__call__": SharingStep(
        run=_redraw_gains,
        source=_gains_frame,
        digest="901e0882639ce20d094e25ac77e85e83ca04458f64dce523657edc46996c80a9",
        digest_rounded=True,
        written_entities=("person",),
    ),
}


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_shares_the_columns_it_leaves_unchanged(step_name) -> None:
    check_result_shares_unchanged_columns(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_leaves_its_input_unchanged_and_carries_its_receipts(step_name) -> None:
    check_input_unchanged_and_receipts_carried(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_adds_columns_to_a_table_of_many_blocks_without_a_warning(
    step_name,
) -> None:
    check_no_fragmentation_warning(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_has_the_recorded_contents(step_name) -> None:
    check_recorded_contents(step_name, _SHARING_STEPS[step_name])
