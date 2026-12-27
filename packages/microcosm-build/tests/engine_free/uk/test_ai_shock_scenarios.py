from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.ai_shock_scenarios import (
    AGE_BANDS,
    COMPLEMENTARITY_COLUMN,
    DISPLACED_COLUMN,
    KLEIN_TEESELINK_YOUTH_MULTIPLIER,
    PRE_SHOCK_EMPLOYMENT_INCOME_COLUMN,
    PRESETS,
    ShockScenario,
    apply_capital_shock,
    apply_employment_shock,
    apply_wage_shock,
    run_scenario,
    run_scenario_draws,
)

N_PERSONS = 12_000


def synthetic_persons(seed: int = 7, n: int = N_PERSONS) -> pd.DataFrame:
    """Person table with age, incomes, exposure/complementarity and weights."""

    rng = np.random.default_rng(seed)
    age = rng.integers(16, 86, size=n)
    employed = rng.uniform(size=n) < np.where(age < 65, 0.75, 0.1)
    occupation_group = rng.choice(
        ["managers", "clerical", "trades", "care", "elementary"], size=n
    )
    exposure_by_group = {
        "managers": 0.9,
        "clerical": 1.4,
        "trades": 0.2,
        "care": 0.4,
        "elementary": 0.7,
    }
    exposure = np.array([exposure_by_group[g] for g in occupation_group])
    exposure = exposure + rng.normal(0.0, 0.05, size=n)
    return pd.DataFrame(
        {
            "age": age,
            "employment_income": np.where(
                employed, rng.lognormal(10.0, 0.5, size=n), 0.0
            ),
            "savings_interest_income": rng.exponential(120.0, size=n),
            "dividend_income": rng.exponential(300.0, size=n),
            "property_income": rng.exponential(500.0, size=n),
            "ai_exposure": exposure,
            "ai_complementarity": rng.uniform(0.1, 1.0, size=n),
            "occupation_group": occupation_group,
            "person_weight": rng.uniform(0.5, 3.0, size=n),
        }
    )


def scenario(**overrides) -> ShockScenario:
    parameters = {
        "name": "test",
        "displacement_rate": 0.07,
        "wage_uplift": 0.026,
        "n_draws": 10,
        "seed": 11,
    }
    parameters.update(overrides)
    return ShockScenario(**parameters)


def employed_mask(persons: pd.DataFrame) -> pd.Series:
    return (persons["employment_income"] > 0) & (persons["age"] >= 16)


class TestEmploymentShock:
    def test_aggregate_weighted_displacement_matches_rate(self):
        persons = synthetic_persons()
        shocked, summary = apply_employment_shock(persons, scenario())

        employed = employed_mask(persons)
        employed_weight = persons.loc[employed, "person_weight"].sum()
        realised = (
            shocked.loc[shocked[DISPLACED_COLUMN], "person_weight"].sum()
            / employed_weight
        )
        # The realised draw honours the per-group weighted quotas up to the
        # granularity of one person weight per group.
        assert realised == pytest.approx(0.07, abs=0.005)
        # The draw-averaged summary matches at least as tightly.
        assert summary["displaced_weighted_share"] == pytest.approx(0.07, abs=0.005)

    def test_eq_3_4_group_totals_honoured(self):
        persons = synthetic_persons()
        shocked, summary = apply_employment_shock(persons, scenario())

        employed = employed_mask(persons)
        weights = persons["person_weight"]
        total_job_loss = 0.07 * weights[employed].sum()
        employment, means = {}, {}
        for label, block in persons[employed].groupby("occupation_group"):
            emp = block["person_weight"].sum()
            employment[label] = emp
            means[label] = (block["ai_exposure"] * block["person_weight"]).sum() / emp
        # JR16 section 3.3: group scores are shifted so the lowest is zero.
        lowest = min(means.values())
        scores = {label: employment[label] * (means[label] - lowest) for label in means}
        total_score = sum(scores.values())

        max_weight = weights.max()
        for label, score in scores.items():
            expected_quota = total_job_loss * score / total_score
            group = summary["by_occupation_group"][label]
            assert group["job_loss_quota_weighted"] == pytest.approx(expected_quota)
            # Every draw meets its quota up to one boundary person's weight,
            # so the realised table and the draw average both honour eq 3.4.
            assert group["displaced_weighted"] == pytest.approx(
                expected_quota, abs=max_weight
            )
            realised = shocked.loc[
                shocked[DISPLACED_COLUMN] & (shocked["occupation_group"] == label),
                "person_weight",
            ].sum()
            assert realised == pytest.approx(expected_quota, abs=max_weight)

    def test_displacement_concentrates_in_high_exposure_group(self):
        persons = synthetic_persons()
        _, summary = apply_employment_shock(persons, scenario())
        by_group = summary["by_occupation_group"]
        # clerical has the highest exposure, trades the lowest.
        assert (
            by_group["clerical"]["displaced_weighted_share"]
            > by_group["trades"]["displaced_weighted_share"]
        )

    def test_multi_draw_averaging_converges(self):
        persons = synthetic_persons()
        single = scenario(n_draws=1)
        many = scenario(n_draws=50)
        _, single_summary = apply_employment_shock(persons, single)
        _, many_summary = apply_employment_shock(persons, many)

        # Averaging over draws must not move the aggregate away from the
        # quota-implied share, and per-band averages stabilise: the
        # youngest band's draw-averaged share over 50 draws sits within the
        # spread of individual draws.
        target = single_summary["displaced_weighted_share"]
        assert many_summary["displaced_weighted_share"] == pytest.approx(
            target, rel=0.02
        )
        band_shares = []
        for draw in range(20):
            _, draw_summary = apply_employment_shock(
                persons, scenario(n_draws=1, seed=100 + draw)
            )
            band_shares.append(
                draw_summary["by_age_band"]["16-24"]["displaced_weighted_share"]
            )
        averaged = many_summary["by_age_band"]["16-24"]["displaced_weighted_share"]
        assert min(band_shares) <= averaged <= max(band_shares)

    def test_youth_multiplier_shifts_displacement_to_16_24(self):
        persons = synthetic_persons()
        _, neutral = apply_employment_shock(persons, scenario())
        _, tilted = apply_employment_shock(
            persons, scenario(youth_displacement_multiplier=3.0)
        )

        assert (
            tilted["by_age_band"]["16-24"]["displaced_weighted_share"]
            > neutral["by_age_band"]["16-24"]["displaced_weighted_share"]
        )
        # The group-level eq 3.4 totals are preserved under the tilt.
        for label, group in tilted["by_occupation_group"].items():
            assert group["displaced_weighted"] == pytest.approx(
                neutral["by_occupation_group"][label]["job_loss_quota_weighted"],
                abs=persons["person_weight"].max(),
            )
        # And the aggregate stays at the scenario rate.
        assert tilted["displaced_weighted_share"] == pytest.approx(0.07, abs=0.005)

    def test_displaced_income_zeroed_and_flagged(self):
        persons = synthetic_persons()
        shocked, summary = apply_employment_shock(persons, scenario())

        displaced = shocked[DISPLACED_COLUMN]
        assert displaced.any()
        assert (shocked.loc[displaced, "employment_income"] == 0.0).all()
        assert (shocked.loc[displaced, PRE_SHOCK_EMPLOYMENT_INCOME_COLUMN] > 0.0).all()
        # Non-displaced incomes are untouched by the employment shock.
        untouched = ~displaced
        pd.testing.assert_series_equal(
            shocked.loc[untouched, "employment_income"],
            persons.loc[untouched, "employment_income"],
        )
        assert summary["returned_draw"] == 0

    def test_fallback_exposure_groups_without_occupation_column(self):
        persons = synthetic_persons().drop(columns=["occupation_group"])
        _, summary = apply_employment_shock(persons, scenario())
        assert set(summary["by_occupation_group"]) <= {
            f"exposure_q{i}" for i in range(1, 6)
        }
        assert summary["displaced_weighted_share"] == pytest.approx(0.07, abs=0.005)
        # Higher exposure quintiles bear a larger displaced share.
        by_group = summary["by_occupation_group"]
        assert (
            by_group["exposure_q5"]["displaced_weighted_share"]
            > by_group["exposure_q1"]["displaced_weighted_share"]
        )

    def test_excluded_self_employed_weighted_in_summary(self):
        persons = synthetic_persons()
        # Make a slice of non-employees self-employed, plus one employee with
        # a side self-employment income (not excluded) and one under-16
        # equivalent guard via employees only being 16+ already.
        not_employed = ~employed_mask(persons)
        self_employed = not_employed & (persons.index % 3 == 0)
        persons["self_employment_income"] = 0.0
        persons.loc[self_employed, "self_employment_income"] = 15_000.0
        employee_with_side_income = persons.index[employed_mask(persons)][0]
        persons.loc[employee_with_side_income, "self_employment_income"] = 2_000.0

        _, summary = apply_employment_shock(persons, scenario())
        expected = persons.loc[self_employed, "person_weight"].sum()
        assert summary["excluded_self_employed_weighted"] == pytest.approx(expected)

    def test_excluded_self_employed_zero_without_column(self):
        persons = synthetic_persons()
        _, summary = apply_employment_shock(persons, scenario())
        assert summary["excluded_self_employed_weighted"] == 0.0


class TestWageShock:
    def test_distributed_by_complementarity_with_target_mean(self):
        persons = synthetic_persons()
        shocked, summary = apply_wage_shock(persons, scenario())

        recipients = employed_mask(persons)
        uplift = (
            shocked.loc[recipients, "employment_income"]
            / persons.loc[recipients, "employment_income"]
            - 1.0
        )
        theta = persons.loc[recipients, COMPLEMENTARITY_COLUMN]
        weights = persons.loc[recipients, "person_weight"]
        mean_theta = (theta * weights).sum() / weights.sum()

        # Eq 3.5: person uplift proportional to theta, employment-weighted
        # mean equal to the aggregate wage change.
        np.testing.assert_allclose(uplift, 0.026 * theta / mean_theta)
        weighted_mean = (uplift * weights).sum() / weights.sum()
        assert weighted_mean == pytest.approx(0.026)
        assert summary["weighted_mean_uplift"] == pytest.approx(0.026)
        assert not summary["uniform_fallback"]

    def test_uniform_fallback_without_complementarity_column(self):
        persons = synthetic_persons().drop(columns=[COMPLEMENTARITY_COLUMN])
        with pytest.warns(UserWarning, match="uniform wage uplift"):
            shocked, summary = apply_wage_shock(persons, scenario())

        recipients = employed_mask(persons)
        uplift = (
            shocked.loc[recipients, "employment_income"]
            / persons.loc[recipients, "employment_income"]
            - 1.0
        )
        np.testing.assert_allclose(uplift, 0.026)
        assert summary["uniform_fallback"]

    def test_wage_shock_leaves_displaced_at_zero(self):
        persons = synthetic_persons()
        shocked, _ = apply_employment_shock(persons, scenario())
        reshocked, _ = apply_wage_shock(shocked, scenario())

        displaced = reshocked[DISPLACED_COLUMN]
        assert displaced.any()
        assert (reshocked.loc[displaced, "employment_income"] == 0.0).all()


class TestCapitalShock:
    def test_scales_interest_and_dividends_by_return_ratio(self):
        persons = synthetic_persons()
        shocked, summary = apply_capital_shock(persons, scenario())

        # ESRI anchor: 0.004 / 0.01005 ~= +39.8% capital income.
        uplift = 0.004 / 0.01005
        assert uplift == pytest.approx(0.398, abs=0.001)
        np.testing.assert_allclose(
            shocked["savings_interest_income"],
            persons["savings_interest_income"] * (1.0 + uplift),
        )
        np.testing.assert_allclose(
            shocked["dividend_income"],
            persons["dividend_income"] * (1.0 + uplift),
        )
        assert summary["capital_uplift"] == pytest.approx(uplift)
        expected_change = (
            persons["person_weight"]
            * (persons["savings_interest_income"] + persons["dividend_income"])
            * uplift
        ).sum()
        assert summary["weighted_capital_income_change"] == pytest.approx(
            expected_change
        )

    def test_rent_excluded_by_default(self):
        persons = synthetic_persons()
        shocked, summary = apply_capital_shock(persons, scenario())
        pd.testing.assert_series_equal(
            shocked["property_income"], persons["property_income"]
        )
        assert "property_income" not in summary["capital_columns"]

    def test_errors_without_any_capital_column(self):
        persons = synthetic_persons().drop(
            columns=["savings_interest_income", "dividend_income"]
        )
        with pytest.raises(ValueError, match="capital income column"):
            apply_capital_shock(persons, scenario())


class TestRunScenario:
    def test_same_seed_identical_results(self):
        persons = synthetic_persons()
        first, first_summary = run_scenario(persons, scenario())
        second, second_summary = run_scenario(persons, scenario())

        pd.testing.assert_frame_equal(first, second)
        assert first_summary == second_summary

    def test_different_seed_differs(self):
        persons = synthetic_persons()
        first, _ = run_scenario(persons, scenario(seed=1))
        second, _ = run_scenario(persons, scenario(seed=2))
        assert not first[DISPLACED_COLUMN].equals(second[DISPLACED_COLUMN])

    def test_preset_names_and_anchors(self):
        assert set(PRESETS) == {"central", "low", "high", "central_youth_tilted"}
        central = PRESETS["central"]
        assert central.displacement_rate == pytest.approx(0.07)
        assert central.wage_uplift == pytest.approx(0.026)
        assert central.capital_uplift == pytest.approx(0.398, abs=0.001)
        assert central.youth_displacement_multiplier == 1.0
        assert central.n_draws == 50

    def test_klein_teeselink_youth_tilted_preset(self):
        # Klein Teeselink (2025): junior -5.8% vs total -4.5%.
        assert KLEIN_TEESELINK_YOUTH_MULTIPLIER == pytest.approx(5.8 / 4.5)
        assert KLEIN_TEESELINK_YOUTH_MULTIPLIER == pytest.approx(1.29, abs=0.01)
        tilted = PRESETS["central_youth_tilted"]
        central = PRESETS["central"]
        # Central parameters, only the youth multiplier differs.
        assert tilted.displacement_rate == central.displacement_rate
        assert tilted.wage_uplift == central.wage_uplift
        assert tilted.capital_return_increase == central.capital_return_increase
        assert tilted.youth_displacement_multiplier == pytest.approx(
            KLEIN_TEESELINK_YOUTH_MULTIPLIER
        )
        # Default presets stay at pure ESRI replication (multiplier 1.0).
        for name in ("central", "low", "high"):
            assert PRESETS[name].youth_displacement_multiplier == 1.0

    def test_composes_all_three_shocks(self):
        persons = synthetic_persons()
        shocked, summary = run_scenario(persons, scenario(), seed=99, draw_index=2)

        assert summary["parameters"]["seed"] == 99
        assert summary["employment"]["returned_draw"] == 2
        assert {"employment", "wage", "capital"} <= set(summary)
        displaced = shocked[DISPLACED_COLUMN]
        assert displaced.any()
        assert (shocked.loc[displaced, "employment_income"] == 0.0).all()
        survivors = employed_mask(persons) & ~displaced
        assert (
            shocked.loc[survivors, "employment_income"]
            > persons.loc[survivors, "employment_income"]
        ).all()
        assert (shocked["dividend_income"] > persons["dividend_income"]).all()
        # Age-band summaries cover every band.
        expected_labels = {
            f"{lower}-{upper - 1}" if upper else f"{lower}+"
            for lower, upper in AGE_BANDS
        }
        for shock in ("employment", "wage", "capital"):
            assert set(summary[shock]["by_age_band"]) == expected_labels

    def test_age_bands_override_threads_through_all_summaries(self):
        persons = synthetic_persons()
        custom_bands = ((16, 30), (30, 50), (50, None))
        _, summary = run_scenario(persons, scenario(), age_bands=custom_bands)

        expected_labels = {"16-29", "30-49", "50+"}
        for shock in ("employment", "wage", "capital"):
            assert set(summary[shock]["by_age_band"]) == expected_labels
        # Band totals partition the aggregate exactly.
        total = sum(
            band["displaced_weighted"]
            for band in summary["employment"]["by_age_band"].values()
        )
        assert total == pytest.approx(summary["employment"]["displaced_weighted"])

    def test_age_bands_override_preserves_youth_band_semantics(self):
        persons = synthetic_persons()
        custom_bands = ((16, 40), (40, None))
        _, neutral = apply_employment_shock(persons, scenario(), age_bands=custom_bands)
        _, tilted = apply_employment_shock(
            persons,
            scenario(youth_displacement_multiplier=3.0),
            age_bands=custom_bands,
        )
        # The multiplier still targets 16-24 by default, which shifts
        # displacement into the coarse 16-39 reporting band.
        assert (
            tilted["by_age_band"]["16-39"]["displaced_weighted_share"]
            > neutral["by_age_band"]["16-39"]["displaced_weighted_share"]
        )

    def test_unknown_preset_raises(self):
        with pytest.raises(ValueError, match="Unknown scenario preset"):
            run_scenario(synthetic_persons(), "sideways")

    def test_input_table_not_mutated(self):
        persons = synthetic_persons()
        original = persons.copy()
        run_scenario(persons, scenario())
        pd.testing.assert_frame_equal(persons, original)


class TestFrameInput:
    def test_frame_person_table_is_extracted_with_weights(self):
        pytest.importorskip("microcosm.frame")
        from microcosm.frame import (
            EntitySchema,
            Frame,
            WeightKind,
            Weights,
        )

        persons = synthetic_persons(n=400).drop(columns=["person_weight"])
        persons["person_id"] = np.arange(len(persons))
        persons["person_household_id"] = np.arange(len(persons))
        households = pd.DataFrame({"household_id": np.arange(len(persons))})
        schema = EntitySchema(group_entities=("household",))
        weights = Weights(np.full(len(persons), 1.5), WeightKind.CALIBRATED)
        frame = Frame(
            tables={"person": persons, "household": households},
            schema=schema,
            weights={"household": weights},
        )

        shocked, summary = apply_employment_shock(frame, scenario())
        assert isinstance(shocked, pd.DataFrame)
        assert "person_weight" in shocked.columns
        assert summary["displaced_weighted_share"] == pytest.approx(0.07, abs=0.01)


def _workers(exposure, *, groups=None, weights=None, **columns) -> pd.DataFrame:
    n = len(exposure)
    table = pd.DataFrame(
        {
            "age": np.full(n, 40.0),
            "employment_income": np.full(n, 30_000.0),
            "savings_interest_income": np.zeros(n),
            "ai_exposure": np.asarray(exposure, dtype=float),
            "person_weight": np.ones(n) if weights is None else weights,
            **columns,
        }
    )
    if groups is not None:
        table["occupation_group"] = groups
    return table


class TestSignedExposure:
    """JR16 section 3.3 shifts the sector scores so that the lowest is zero."""

    def test_packaged_major_groups_with_negative_scores_still_lose_jobs(self):
        from microcosm.build.uk_runtime.ai_exposure import (
            load_major_group_ai_exposure_table,
        )

        table = load_major_group_ai_exposure_table()
        persons = _workers(
            table["c_aioe"].to_numpy(),
            groups=table.index.to_numpy(),
            weights=table["employment_jobs_thousands"].to_numpy() * 1000.0,
        )
        assert (table.loc[["5", "6", "8"], "c_aioe"] < 0).all()

        _, summary = apply_employment_shock(persons, scenario(n_draws=1))

        quota = {
            label: row["job_loss_quota_weighted"]
            for label, row in summary["by_occupation_group"].items()
        }
        assert quota["5"] + quota["6"] + quota["8"] == pytest.approx(142_459.94, abs=1)
        # The lowest-scoring group is the zero point, and the total is kept.
        assert quota["9"] == 0.0
        assert sum(quota.values()) == pytest.approx(
            0.07 * persons["person_weight"].sum()
        )

    def test_quotas_do_not_depend_on_the_zero_point_of_the_score(self):
        groups = np.repeat(["a", "b", "c"], 100)
        scores = np.repeat([-1.0, 0.5, 1.0], 100)
        _, low = apply_employment_shock(_workers(scores, groups=groups), scenario())
        _, high = apply_employment_shock(
            _workers(scores + 5.0, groups=groups), scenario()
        )
        for label in "abc":
            assert low["by_occupation_group"][label][
                "job_loss_quota_weighted"
            ] == pytest.approx(
                high["by_occupation_group"][label]["job_loss_quota_weighted"]
            )

    @pytest.mark.parametrize("score", [-0.4, 0.0, 0.1])
    def test_equal_scores_spread_losses_by_employment(self, score):
        persons = _workers(np.full(300, score), groups=["a"] * 100 + ["b"] * 200)
        _, summary = apply_employment_shock(persons, scenario(displacement_rate=0.1))
        by_group = summary["by_occupation_group"]
        assert by_group["a"]["job_loss_quota_weighted"] == pytest.approx(10.0)
        assert by_group["b"]["job_loss_quota_weighted"] == pytest.approx(20.0)

    def test_capped_group_passes_its_excess_to_the_others(self):
        # Shifting makes the lowest group's score zero, so a small top group
        # can reach its cap; the rest of its share must not disappear.
        persons = _workers(
            [1.0] + [0.01] * 98 + [0.0], groups=["a"] + ["b"] * 98 + ["c"]
        )
        _, summary = apply_employment_shock(persons, scenario())
        quota = {
            label: row["job_loss_quota_weighted"]
            for label, row in summary["by_occupation_group"].items()
        }
        assert quota == pytest.approx({"a": 1.0, "b": 6.0, "c": 0.0})

    def test_losses_the_scored_groups_cannot_hold_are_refused(self):
        persons = _workers([1.0] + [0.0] * 99, groups=["a"] + ["b"] * 99)
        with pytest.raises(ValueError, match="cannot absorb"):
            apply_employment_shock(persons, scenario())


class TestMissingScores:
    def test_missing_employee_score_is_refused(self):
        with pytest.raises(ValueError, match="eligible employee"):
            apply_employment_shock(_workers([1.0] * 99 + [np.nan]), scenario())

    def test_missing_employee_group_is_refused(self):
        persons = _workers([1.0] * 4, groups=["a", "a", "b", None])
        with pytest.raises(ValueError, match="occupation_group") as error:
            apply_employment_shock(persons, scenario())
        assert "at least one" in str(error.value)

    @pytest.mark.parametrize("groups", [None, ["a"] * 50 + ["b"] * 50 + [None]])
    def test_child_without_a_score_stays_in_the_table(self, groups):
        persons = _workers([0.2] * 50 + [0.8] * 50 + [np.nan], groups=groups)
        persons.loc[100, ["age", "employment_income"]] = [8.0, 0.0]
        shocked, summary = apply_employment_shock(persons, scenario())
        assert len(shocked) == 101
        assert not shocked[DISPLACED_COLUMN].iloc[100]
        assert summary["displaced_count"] == pytest.approx(7.0, abs=0.5)

    def test_missing_recipient_complementarity_is_refused(self):
        persons = _workers([1.0, 1.0], ai_complementarity=[0.5, np.nan])
        with pytest.raises(ValueError, match="ai_complementarity"):
            apply_wage_shock(persons, scenario())

    def test_empty_table_without_groups_reports_no_losses(self):
        _, summary = apply_employment_shock(_workers([]), scenario())
        assert summary["displaced_count"] == 0.0


def test_capital_shock_covers_every_non_rent_capital_stream():
    streams = (
        "savings_interest_income",
        "other_investment_income",
        "tax_free_savings_income",
        "dividend_income",
        "individual_savings_account_dividend_income",
    )
    for stream in streams:
        persons = _workers([1.0], property_income=[1_005.0], **{stream: [1_005.0]})
        shocked, _ = apply_capital_shock(persons, scenario())
        assert shocked[stream].iloc[0] == pytest.approx(1_405.0)
        assert shocked["property_income"].iloc[0] == 1_005.0


def test_capital_shock_reports_what_falls_outside_the_adult_bands():
    persons = _workers([1.0, 1.0, 1.0], savings_interest_income=[1_005.0] * 3)
    persons["age"] = [8.0, 40.0, 70.0]
    # Neither the child nor the self-employed adult has a wage.
    persons["employment_income"] = [0.0, 0.0, 30_000.0]
    persons["person_weight"] = [2.0, 1.0, 1.0]

    shocked, summary = apply_capital_shock(persons, scenario())

    assert shocked["savings_interest_income"].tolist() == pytest.approx([1_405.0] * 3)
    outside = summary["weighted_capital_income_change_outside_age_bands"]
    assert outside == pytest.approx(800.0)
    banded = sum(
        band["weighted_capital_income_change"]
        for band in summary["by_age_band"].values()
    )
    assert banded + outside == pytest.approx(summary["weighted_capital_income_change"])


class TestExposureQuintileTies:
    """A quintile includes its upper boundary, so ties stay together below."""

    def test_unexposed_majority_is_not_in_the_top_quintile(self):
        persons = _workers([0.0] * 80 + [1.0] * 20)
        for draw in range(5):
            shocked, summary = apply_employment_shock(
                persons, scenario(), draw_index=draw
            )
            assert not shocked[DISPLACED_COLUMN].iloc[:80].any()
        groups = summary["by_occupation_group"]
        assert groups["exposure_q1"]["employed_weighted"] == 80.0
        assert groups["exposure_q5"]["employed_weighted"] == 20.0
        assert groups["exposure_q5"]["job_loss_quota_weighted"] == pytest.approx(7.0)

    @pytest.mark.parametrize("weight", [1.0, 0.33, 0.1, 1.7, 1234.567])
    def test_five_equally_frequent_scores_fill_five_quintiles(self, weight):
        persons = _workers(
            np.repeat([0.0, 0.1, 0.2, 0.3, 0.4], 20), weights=np.full(100, weight)
        )
        _, summary = apply_employment_shock(persons, scenario())
        employed = {
            label: row["employed_weighted"]
            for label, row in summary["by_occupation_group"].items()
        }
        assert employed == pytest.approx(
            {f"exposure_q{i}": 20 * weight for i in range(1, 6)}
        )


class TestSmallGroups:
    def test_quotas_under_half_a_worker_still_lose_jobs_on_average(self):
        # 19 groups of five score 1 and one scores 0: each quota is 7/19.
        persons = _workers(
            np.repeat([1.0] * 19 + [0.0], 5),
            groups=np.repeat([f"g{i:02}" for i in range(20)], 5),
        )
        _, summary = apply_employment_shock(persons, scenario(n_draws=2_000))
        # A draw's total has standard deviation sqrt(19 p (1 - p)) = 2.1, so
        # the mean of 2,000 has 0.047.
        assert summary["displaced_weighted"] == pytest.approx(7.0, abs=0.2)

    def test_expected_loss_is_the_quota_with_unequal_weights(self):
        persons = _workers(
            [1.0] * 4 + [0.0] * 4,
            groups=["a"] * 4 + ["b"] * 4,
            weights=[1.0, 2.0, 5.0, 12.0] * 2,
        )
        _, summary = apply_employment_shock(
            persons, scenario(displacement_rate=0.1, n_draws=4_000)
        )
        # The total is 4 of 40; a draw loses at most 16, so 0.3 is over 4
        # standard errors.
        assert summary["displaced_weighted"] == pytest.approx(4.0, abs=0.3)

    @pytest.mark.parametrize("weight", [1.0, 0.1, 0.33])
    def test_a_whole_number_of_workers_is_met_in_every_draw(self, weight):
        persons = _workers(
            [1.0] * 100, groups=["a"] * 100, weights=np.full(100, weight)
        )
        for draw in range(10):
            shocked, _ = apply_employment_shock(persons, scenario(), draw_index=draw)
            assert shocked[DISPLACED_COLUMN].sum() == 7


class TestFrameWeights:
    """A Frame may hold a ``person_weight`` column only beside typed person
    weights, so that is the case where the two can disagree."""

    @staticmethod
    def _frame():
        from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

        persons = _workers([1.0, 0.0], groups=["a", "b"], weights=[1.0, 1.0])
        persons["person_id"] = persons["person_household_id"] = [0, 1]
        return Frame(
            tables={
                "person": persons,
                "household": pd.DataFrame({"household_id": [0, 1]}),
            },
            schema=EntitySchema(group_entities=("household",)),
            weights={"person": Weights(np.array([2.0, 8.0]), WeightKind.CALIBRATED)},
        )

    def test_the_frames_own_weights_are_the_default(self):
        shocked, summary = run_scenario(self._frame(), scenario())
        assert summary["employment"]["employed_weighted"] == 10.0
        assert summary["wage"]["weighted_wage_bill_change"] > 0.0
        assert shocked["person_weight"].tolist() == [2.0, 8.0]

    def test_a_column_is_used_when_the_caller_names_it(self):
        _, summary = apply_employment_shock(
            self._frame(), scenario(), weight_column="person_weight"
        )
        assert summary["employed_weighted"] == 2.0

    def test_a_named_column_must_exist(self):
        with pytest.raises(ValueError, match="other_weight"):
            apply_employment_shock(
                self._frame(), scenario(), weight_column="other_weight"
            )


class TestScenarioDraws:
    def test_each_draw_matches_run_scenario(self):
        persons = synthetic_persons(n=600)
        draws = list(run_scenario_draws(persons, scenario(n_draws=3)))
        assert len(draws) == 3
        for index, (shocked, summary) in enumerate(draws):
            expected, expected_summary = run_scenario(
                persons, scenario(n_draws=3), draw_index=index
            )
            pd.testing.assert_frame_equal(shocked, expected)
            assert summary == expected_summary
            assert summary["employment"]["returned_draw"] == index

    def test_nobody_displaced_needs_one_draw(self):
        persons = synthetic_persons(n=600)
        assert (
            len(list(run_scenario_draws(persons, scenario(displacement_rate=0)))) == 1
        )

    def test_draw_index_out_of_range_is_refused(self):
        with pytest.raises(ValueError, match="draw_index"):
            run_scenario(synthetic_persons(n=50), scenario(), draw_index=10)
