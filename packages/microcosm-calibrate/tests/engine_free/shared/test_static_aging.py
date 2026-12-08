"""Behavioral contracts for static aging.

Weights carry demographics only: each projected year's weights reproduce that
year's population by cell and nothing else. Dollar columns follow their series
through factors: a national total is hit exactly under the year's weights, an
index applies as a ratio, an unmapped column carries over. Program counts are
predictions the projected frame makes and are never fed back.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from microcosm.calibrate import (
    ADAM,
    FREE_MASS,
    L2_BASIS_CHI_SQUARE,
    MARITAL_AGE_BANDS,
    MARITAL_STATUSES,
    RAKING,
    DemographicProjection,
    NestedMargin,
    RakingInfeasibleError,
    SeriesProjection,
    age_band,
    bounded_raking,
    kl_distance,
    score_predictions,
    ssa_marital_projection,
    ssa_population_projection,
    static_aging,
    weight_shift,
)
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

BASE_YEAR = 2024
SCHEMA = EntitySchema(group_entities=("household",))
AGE_TOP = 85


def _frame(n_households: int = 240, seed: int = 7) -> Frame:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 4, size=n_households)
    household_ids = np.arange(n_households, dtype="int64")
    person_household = np.repeat(household_ids, sizes)
    n_persons = len(person_household)
    age = rng.integers(0, 95, size=n_persons)
    is_female = rng.random(n_persons) < 0.51
    old = age >= 65
    employment_income = np.where(
        (age >= 18) & (age < 65), rng.lognormal(10.5, 0.6, size=n_persons), 0.0
    )
    receives_benefit = old & (rng.random(n_persons) < 0.9)
    person = pd.DataFrame(
        {
            "person_id": np.arange(n_persons, dtype="int64"),
            "person_household_id": person_household,
            "age": np.minimum(age, AGE_TOP),
            "is_female": is_female,
            "employment_income": employment_income,
            "receives_benefit": receives_benefit,
            "benefit": np.where(receives_benefit, 18_000.0, 0.0),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "rent": rng.uniform(6_000, 24_000, size=n_households),
        }
    )
    weights = rng.uniform(500, 1_500, size=n_households)
    return Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=weights, kind=WeightKind.CALIBRATED)},
    )


def _cell_counts(frame: Frame) -> pd.DataFrame:
    person = frame.person.copy()
    person["w"] = frame.resolve_weights("person").values
    return (
        person.groupby(["age", "is_female"], as_index=False)["w"]
        .sum()
        .rename(columns={"w": "count"})
    )


def _projection(frame: Frame, growth_old: float = 1.10, growth_young: float = 1.0):
    """Base-year cells at the frame's own counts; later years grow 65+ faster."""
    base = _cell_counts(frame)
    rows = []
    for year, power in ((BASE_YEAR, 0), (2025, 1), (2026, 2)):
        cells = base.copy()
        growth = np.where(cells["age"] >= 65, growth_old, growth_young) ** power
        cells["count"] = cells["count"] * growth
        cells["year"] = year
        rows.append(cells)
    return DemographicProjection(
        counts=pd.concat(rows), cells=("age", "is_female"), source="synthetic"
    )


def _series(frame: Frame) -> tuple[SeriesProjection, dict[str, str]]:
    base_income = float(
        (
            frame.resolve_weights("person").values * frame.person["employment_income"]
        ).sum()
    )
    # The series sits at three times the frame's own total, as a broader
    # concept would: only its growth may reach the factor, never its level.
    level = 3.0 * base_income
    series = SeriesProjection(
        totals={
            "soi.employment_income": {
                BASE_YEAR: level,
                2025: level * 1.05,
                2026: level * 1.10,
            }
        },
        indices={"cpi_u": {BASE_YEAR: 300.0, 2025: 309.0, 2026: 318.27}},
    )
    return series, {"employment_income": "soi.employment_income", "rent": "cpi_u"}


@pytest.fixture(scope="module")
def aged():
    frame = _frame()
    series, mapping = _series(frame)
    result = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025, 2026),
        demographics=_projection(frame),
        series=series,
        column_series=mapping,
        epochs=400,
        max_weight_ratio=3.0,
    )
    return frame, result


def _support(frame: Frame) -> pd.DataFrame:
    return (
        frame.person.groupby(["age", "is_female"])
        .size()
        .rename("n_records")
        .reset_index()
    )


def test_weights_reproduce_each_years_population_by_cell(aged) -> None:
    """Cells with real support are hit; the few single-record cells whose
    household also holds flat-cell members cannot be, and the aggregate is."""
    frame, result = aged
    support = _support(frame)
    for projection in result.years:
        fit = projection.demographic_fit.merge(
            support, on=["age", "is_female"], how="left"
        )
        supported = fit["base"] > 0
        error = (fit["achieved"] / fit["target"] - 1).abs()
        target = fit.loc[supported, "target"]
        weighted_error = float((error[supported] * target).sum() / target.sum())
        assert weighted_error < 0.01
        well_supported = supported & (fit["n_records"] >= 3)
        assert error[well_supported].max() < 0.03
        assert projection.weights.kind is WeightKind.CALIBRATED
        assert projection.fraction_within_10pct > 0.95
        old = fit["age"] >= 65
        for group in (old, ~old):
            ratio = fit.loc[group, "achieved"].sum() / fit.loc[group, "target"].sum()
            assert ratio == pytest.approx(1.0, abs=0.01)
    # The 65-and-over population grew 10 percent a year, the rest stayed flat.
    fit_2026 = result.year(2026).demographic_fit
    old = fit_2026["age"] >= 65
    assert fit_2026.loc[old, "target"].sum() == pytest.approx(
        fit_2026.loc[old, "base"].sum() * 1.21
    )
    assert fit_2026.loc[~old, "target"].sum() == pytest.approx(
        fit_2026.loc[~old, "base"].sum()
    )


def test_weights_stay_within_the_ratio_bound(aged) -> None:
    frame, result = aged
    base = frame.weights_for("household").values
    for projection in result.years:
        ratio = projection.weights.values / base
        assert ratio.max() <= 3.0 + 1e-9
        assert ratio.min() > 0


def test_total_series_factor_carries_the_projected_growth_not_the_level(
    aged,
) -> None:
    frame, result = aged
    for projection in result.years:
        aged_frame = result.frame_for(frame, projection.year)
        total = float(
            (
                aged_frame.resolve_weights("person").values
                * aged_frame.person["employment_income"]
            ).sum()
        )
        base_total = float(
            (
                frame.resolve_weights("person").values
                * frame.person["employment_income"]
            ).sum()
        )
        expected = base_total * {2025: 1.05, 2026: 1.10}[projection.year]
        assert total == pytest.approx(expected, rel=1e-9)


def test_index_series_factor_is_the_index_ratio(aged) -> None:
    _, result = aged
    assert result.year(2025).factors["rent"] == pytest.approx(309.0 / 300.0)
    assert result.year(2026).factors["rent"] == pytest.approx(318.27 / 300.0)


def test_unmapped_columns_carry_over_unchanged(aged) -> None:
    frame, result = aged
    assert "benefit" not in result.year(2025).factors
    aged_frame = result.frame_for(frame, 2025)
    assert np.array_equal(aged_frame.person["benefit"], frame.person["benefit"])
    assert np.array_equal(aged_frame.person["age"], frame.person["age"])


def test_frame_for_records_the_mass_change(aged) -> None:
    frame, result = aged
    aged_frame = result.frame_for(frame, 2025)
    assert np.array_equal(
        aged_frame.weights_for("household").values, result.year(2025).weights.values
    )
    record = aged_frame.mass_log[-1]
    assert record.entity == "household"
    assert "2025" in record.reason
    assert aged_frame.metadata["static_aging_year"] == 2025


def test_program_counts_are_predictions_not_targets(aged) -> None:
    frame, result = aged

    def recipients(f: Frame) -> float:
        return float(
            (f.resolve_weights("person").values * f.person["receives_benefit"]).sum()
        )

    base = recipients(frame)
    predicted = recipients(result.frame_for(frame, 2026))
    # Recipients live in the 65+ cells, which grew 21 percent; nothing targeted them.
    assert predicted / base == pytest.approx(1.21, rel=0.03)
    external = {"recipients": {2025: base * 1.5, 2026: base * 1.5}}
    scored = score_predictions(frame, result, {"recipients": recipients}, external)
    assert list(scored["year"]) == [2025, 2026]
    assert scored.loc[scored["year"] == 2026, "predicted"].item() == pytest.approx(
        predicted
    )
    assert scored.loc[scored["year"] == 2026, "ratio"].item() == pytest.approx(
        predicted / (base * 1.5)
    )
    # A different external number changes the score, never the prediction.
    other = score_predictions(
        frame, result, {"recipients": recipients}, {"recipients": {2026: base}}
    )
    assert other["predicted"].item() == pytest.approx(predicted)


def test_projection_anchor_targets_absolute_counts() -> None:
    frame = _frame(n_households=120, seed=3)
    projection = _projection(frame)
    scaled = DemographicProjection(
        counts=projection.counts.assign(count=projection.counts["count"] * 1.5),
        cells=projection.cells,
    )
    result = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=scaled,
        anchor="projection",
        epochs=400,
        max_weight_ratio=None,
    )
    fit = result.year(2025).demographic_fit
    supported = fit["base"] > 0
    assert fit.loc[supported, "target"].sum() == pytest.approx(
        scaled.for_year(2025).loc[supported.to_numpy(), "count"].sum()
    )
    ratio = fit.loc[supported, "achieved"].sum() / fit.loc[supported, "target"].sum()
    assert ratio == pytest.approx(1.0, abs=0.01)


def test_unsupported_cells_are_skipped_not_targeted() -> None:
    frame = _frame(n_households=60, seed=11)
    projection = _projection(frame)
    empty = pd.DataFrame(
        {
            "year": [BASE_YEAR, 2025, 2026],
            "age": [AGE_TOP, AGE_TOP, AGE_TOP],
            "is_female": [True, True, True],
            "count": [0.0, 0.0, 0.0],
        }
    )
    counts = projection.counts
    already = ((counts["age"] == AGE_TOP) & counts["is_female"]).any()
    if already:
        counts = counts[~((counts["age"] == AGE_TOP) & counts["is_female"])]
    with_empty = DemographicProjection(
        counts=pd.concat([counts, empty]), cells=projection.cells
    )
    frame_no_cell = frame.select(
        ~((frame.person["age"] == AGE_TOP) & frame.person["is_female"]).to_numpy()
    )
    result = static_aging(
        frame_no_cell,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=with_empty,
        epochs=50,
    )
    names = [d.name for d in result.year(2025).calibration.diagnostics]
    assert not any(f"age={AGE_TOP},is_female=True" in name for name in names)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda p: p.counts.drop(columns=["age"]), "missing columns"),
        (lambda p: pd.concat([p.counts, p.counts.head(1)]), "duplicate"),
        (
            lambda p: p.counts[~((p.counts["year"] == 2026) & (p.counts["age"] == 3))],
            "same cells",
        ),
        (lambda p: p.counts.assign(count=-1.0), "non-negative"),
    ],
)
def test_projection_validation(mutate, match) -> None:
    projection = _projection(_frame(n_households=40))
    with pytest.raises(ValueError, match=match):
        DemographicProjection(counts=mutate(projection), cells=projection.cells)


def test_static_aging_validation() -> None:
    frame = _frame(n_households=40)
    projection = _projection(frame)
    with pytest.raises(ValueError, match="follow base year"):
        static_aging(frame, base_year=BASE_YEAR, years=(2024,), demographics=projection)
    with pytest.raises(ValueError, match="does not carry"):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            series=SeriesProjection(),
            column_series={"rent": "cpi_u"},
        )
    with pytest.raises(ValueError, match="not found on any entity"):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            series=SeriesProjection(indices={"cpi_u": {BASE_YEAR: 1, 2025: 1}}),
            column_series={"no_such_column": "cpi_u"},
        )
    with pytest.raises(ValueError, match="anchor"):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            anchor="x",
        )
    with pytest.raises(ValueError, match="both totals and indices"):
        SeriesProjection(totals={"a": {2024: 1}}, indices={"a": {2024: 1}})


def test_ssa_population_projection_parses_and_top_codes(tmp_path) -> None:
    rows = []
    for year in (2024, 2025):
        for age in range(0, 91):
            rows.append(
                {
                    "Year": year,
                    "Age": age,
                    "Total": 1_000 + age + year - 2024,
                    "M Tot": 500 + age,
                    "F Tot": 500 + (year - 2024),
                }
            )
    path = tmp_path / "SSPopJul_TR2024.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    projection = ssa_population_projection(path, age_top=85)
    assert projection.cells == ("age", "is_female")
    assert projection.years == (2024, 2025)
    cells = projection.for_year(2025)
    assert cells["age"].max() == 85
    top = cells[(cells["age"] == 85) & ~cells["is_female"]]["count"].item()
    assert top == pytest.approx(sum(500 + age for age in range(85, 91)))
    assert projection.total(2025) == pytest.approx(
        sum(1_000 + age + 1 for age in range(0, 91))
    )
    assert "SSPopJul_TR2024.csv" in projection.source


def test_ssa_population_projection_matches_cps_age_bands(tmp_path):
    # Code 80 represents five ages in CPS. Their growth differs, so the
    # projection must sum their counts before taking the group's growth.
    table = pd.DataFrame(
        {
            "Year": np.repeat([2024, 2025], 8),
            "Age": list(range(79, 87)) * 2,
            "M Tot": [100] * 8 + [100, 200, 300, 400, 500, 600, 700, 800],
            "F Tot": [200] * 8 + [200, 300, 400, 500, 600, 700, 800, 900],
        }
    )
    path = tmp_path / "SSA.csv"
    table.to_csv(path, index=False)
    projection = ssa_population_projection(path, age_top=85, age_bands={80: 84})
    base = projection.for_year(2024)
    future = projection.for_year(2025)
    assert sorted(future["age"].unique()) == [79, 80, 85]
    male = ~future["is_female"]
    assert future.loc[male & future["age"].eq(79), "count"].item() == 100
    assert future.loc[male & future["age"].eq(80), "count"].item() == 2000
    assert future.loc[male & future["age"].eq(85), "count"].item() == 1500
    assert base.loc[~base["is_female"] & base["age"].eq(80), "count"].item() == 500
    for year in (2024, 2025):
        expected = table.loc[table["Year"].eq(year), ["M Tot", "F Tot"]].sum().sum()
        assert projection.total(year) == expected


@pytest.mark.parametrize(
    "bands", [{80: 85}, {80: 79}, {-1: 4}, {70: 75, 75: 79}, {80: 84.5}]
)
def test_ssa_population_projection_rejects_invalid_age_bands(tmp_path, bands):
    with pytest.raises(ValueError, match="disjoint integer ranges"):
        ssa_population_projection(tmp_path / "unused.csv", age_bands=bands)


@pytest.mark.parametrize(
    "values, year_weights",
    [
        ([100.0, -100.0], [1.0, 2.0]),  # Base net cancels; aged net does not.
        ([100.0, -50.0], [1.0, 2.0]),  # Aged net cancels; base net does not.
        ([100.0, -50.0], [1.0, 3.0]),  # Reweighting reverses the net sign.
        ([100.0, -50.0], [2.0, 1.0]),  # Positive net stays positive.
        ([100.0, -100.0], [2.0, 2.0]),  # Both nets cancel.
    ],
)
def test_signed_totals_preserve_gross_growth_and_record_signs(values, year_weights):
    from microcosm.calibrate.static_aging import _factors
    from microcosm.frame import MassChange

    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": [1, 2],
                    "person_household_id": [1, 2],
                    "business_income": values,
                }
            ),
            "household": pd.DataFrame({"household_id": [1, 2]}),
        },
        SCHEMA,
        {"household": Weights(np.ones(2), WeightKind.CALIBRATED)},
    )
    aged = frame.with_weights(
        "household",
        Weights(np.array(year_weights), WeightKind.CALIBRATED),
        mass=MassChange(factor=None, reason="test demographic change"),
    )
    series = SeriesProjection(totals={"income": {2024: 1000.0, 2025: 1100.0}})
    factors = _factors(aged, frame, 2024, 2025, series, {"business_income": "income"})
    factor = factors["business_income"]
    # Each gross component follows the same 10% growth even when the net
    # total cancels to zero or reweighting reverses its sign.
    projected = np.array([values[0] * factor.positive, values[1] * factor.negative])
    assert np.sign(projected).tolist() == np.sign(values).tolist()
    assert projected[0] * year_weights[0] == pytest.approx(values[0] * 1.1)
    assert projected[1] * year_weights[1] == pytest.approx(values[1] * 1.1)
    assert np.dot(projected, year_weights) == pytest.approx(sum(values) * 1.1)


@pytest.mark.parametrize(
    "base_weights, year_weights",
    [([0.0, 0.0], [1.0, 1.0]), ([1.0, 1.0], [0.0, 0.0])],
)
def test_component_factor_rejects_gaining_or_losing_weighted_support(
    base_weights, year_weights
):
    from microcosm.calibrate.static_aging import _component_factor

    with pytest.raises(ValueError, match="zero weighted support"):
        _component_factor(
            np.array([-100.0, -50.0]),
            np.array(base_weights),
            np.array(year_weights),
            1.1,
            "losses",
        )


def test_component_without_weighted_support_stays_unchanged():
    from microcosm.calibrate.static_aging import _component_factor

    assert (
        _component_factor(
            np.array([-100.0, -50.0]), np.zeros(2), np.zeros(2), 1.1, "losses"
        )
        == 1.0
    )


def test_projected_frame_preserves_signed_gross_totals_and_index_ratios():
    from microcosm.frame import SignedScale

    frame = _frame(n_households=20)
    values = np.where(frame.person["age"] >= 65, -100.0, 200.0).astype(np.float32)
    values[0] = 0.0
    frame.person["business_income"] = values
    frame.person["indexed_amount"] = values
    original = frame.person.copy(deep=True)
    result = static_aging(
        frame,
        base_year=2024,
        years=(2025,),
        demographics=_projection(frame),
        series=SeriesProjection(
            totals={"business": {2024: 1000, 2025: 1100}},
            indices={"prices": {2024: 100, 2025: 105}},
        ),
        column_series={"business_income": "business", "indexed_amount": "prices"},
        epochs=50,
    )
    assert isinstance(result.year(2025).factors["business_income"], SignedScale)
    projected = result.frame_for(frame, 2025)
    base_weights = frame.resolve_weights("person").values
    year_weights = projected.resolve_weights("person").values
    after = projected.person["business_income"].to_numpy()
    assert after.dtype == np.float64
    np.testing.assert_array_equal(np.sign(after), np.sign(values))
    for mask in (values > 0, values < 0, np.ones(len(values), dtype=bool)):
        assert np.dot(after[mask], year_weights[mask]) == pytest.approx(
            np.dot(values[mask], base_weights[mask]) * 1.1, rel=1e-10
        )
    np.testing.assert_allclose(
        projected.person["indexed_amount"], values.astype(float) * 1.05
    )
    pd.testing.assert_frame_equal(frame.person, original, check_exact=True)


def test_zero_signal_still_validates_series():
    from microcosm.calibrate.static_aging import _factors

    frame = _frame(n_households=2)
    frame.person["employment_income"] = 0.0
    mapping = {"employment_income": "income"}
    valid = SeriesProjection(totals={"income": {2024: 1000.0, 2025: 1100.0}})
    assert _factors(frame, frame, 2024, 2025, valid, mapping) == {
        "employment_income": 1.0
    }
    missing = SeriesProjection(totals={"income": {2024: 1000.0}})
    with pytest.raises(KeyError, match="no value for 2025"):
        _factors(frame, frame, 2024, 2025, missing, mapping)


def test_static_aging_rejects_stale_secondary_weights():
    frame = _frame(n_households=4)
    both = Frame(
        {entity: frame.table(entity).copy() for entity in frame.entities},
        frame.schema,
        {
            "household": frame.weights_for("household"),
            "person": frame.resolve_weights("person"),
        },
    )
    with pytest.raises(ValueError, match="sole stored weight entity"):
        static_aging(
            both, base_year=2024, years=(2025,), demographics=_projection(frame)
        )


def test_person_weighted_frame_can_age_demographics():
    frame = _frame(n_households=4)
    person_frame = Frame(
        {entity: frame.table(entity).copy() for entity in frame.entities},
        frame.schema,
        {"person": frame.resolve_weights("person")},
    )
    result = static_aging(
        person_frame,
        base_year=2024,
        years=(2025,),
        demographics=_projection(person_frame, growth_old=1.1, growth_young=1.1),
        weight_entity="person",
        epochs=400,
    )
    fit = result.year(2025).demographic_fit
    np.testing.assert_allclose(fit["achieved"], fit["target"], rtol=0.01)
    np.testing.assert_allclose(
        result.frame_for(person_frame, 2025).weights_for("person").values,
        person_frame.weights_for("person").values * 1.1,
        rtol=0.01,
    )


def test_projected_frame_preserves_link_tables():
    from microcosm.frame import LinkSpec

    schema = EntitySchema(
        group_entities=("household", "firm"),
        links=(LinkSpec(name="jobs", left_entity="person", right_entity="firm"),),
    )
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": [0, 1],
                    "person_household_id": [1, 1],
                    "person_firm_id": [1, 2],
                    "age": [30, 70],
                }
            ),
            "household": pd.DataFrame({"household_id": [1]}),
            "firm": pd.DataFrame({"firm_id": [1, 2]}),
            "jobs": pd.DataFrame({"person_id": [0, 0, 1], "firm_id": [1, 2, 2]}),
        },
        schema,
        {"household": Weights(np.array([100.0]), WeightKind.DESIGN)},
    )
    demographics = DemographicProjection(
        pd.DataFrame(
            {
                "year": [2024, 2024, 2025, 2025],
                "age": [30, 70, 30, 70],
                "count": [100.0, 100.0, 110.0, 110.0],
            }
        ),
        ("age",),
    )
    result = static_aging(
        frame, base_year=2024, years=(2025,), demographics=demographics, epochs=50
    )
    pd.testing.assert_frame_equal(
        result.frame_for(frame, 2025).link("jobs"), frame.link("jobs")
    )


def test_l2_basis_reaches_each_years_calibration() -> None:
    """``l2_basis`` is passed through to every projected year's solve.

    Aging runs at free mass, where the chi-square basis penalizes distance
    from the base-year weights rather than the total weight scale.
    """
    frame = _frame(n_households=120)
    result = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=_projection(frame),
        epochs=20,
        max_weight_ratio=3.0,
        l2_lambda=0.01,
        l2_basis=L2_BASIS_CHI_SQUARE,
    )
    options = result.years[0].calibration.options
    assert options["l2_basis"] == L2_BASIS_CHI_SQUARE
    assert options["l2_penalty"] == "chi_square_initial_pre_gate_weight_distance"


# Minimum-distance aging (method="raking") and nested margins.

AGE_GROUPS = (0, 18, 35, 50, 65, 75)


def _banded(seed: int = 7) -> tuple[Frame, DemographicProjection]:
    """The fixture frame with coarse age groups, which raking can meet exactly.

    The single-year cells above leave some cells held only by households
    that also hold other cells, so no weights meet them all; Adam misses
    them, and raking refuses (see the infeasibility test below).
    """
    frame = _frame(seed=seed)
    frame = frame.with_columns(
        "person", age_group=age_band(frame.person["age"], AGE_GROUPS)
    )
    person = frame.person.assign(w=frame.resolve_weights("person").values)
    base = (
        person.groupby(["age_group", "is_female"], as_index=False)["w"]
        .sum()
        .rename(columns={"w": "count"})
    )
    rows = []
    for year, power in ((BASE_YEAR, 0), (2025, 1), (2026, 2)):
        cells = base.copy()
        cells["count"] = (
            cells["count"] * np.where(cells["age_group"] >= 65, 1.10, 1.0) ** power
        )
        cells["year"] = year
        rows.append(cells)
    projection = DemographicProjection(
        counts=pd.concat(rows), cells=("age_group", "is_female"), source="synthetic"
    )
    return frame, projection


def _household_cell_matrix(frame: Frame, cells: tuple[str, ...]) -> pd.DataFrame:
    """Persons per household and cell, built without static_aging's code."""
    person = frame.person
    keys = person[list(cells)].astype(str).agg("|".join, axis=1)
    return pd.crosstab(person["person_household_id"], keys).reindex(
        frame.table("household")["household_id"], fill_value=0
    )


@pytest.fixture(scope="module")
def raked():
    frame, projection = _banded()
    series, mapping = _series(frame)
    result = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025, 2026),
        demographics=projection,
        series=series,
        column_series=mapping,
        method=RAKING,
        min_weight_ratio=0.8,
        max_weight_ratio=1.5,
    )
    return frame, projection, result


def test_raking_meets_every_cell_within_the_tolerance_and_bounds(raked) -> None:
    frame, _, result = raked
    base = frame.weights_for("household").values
    for projection in result.years:
        fit = projection.demographic_fit
        error = (fit["achieved"] - fit["target"]).abs() / fit["target"]
        assert error.max() <= 1e-9
        ratio = projection.weights.values / base
        assert ratio.min() >= 0.8 * (1 - 1e-12)
        assert ratio.max() <= 1.5 * (1 + 1e-12)
        options = projection.calibration.options
        assert options["method"] == RAKING
        assert options["distance"] == "kl"
        assert options["min_weight_ratio"] == 0.8
        assert options["max_weight_ratio"] == 1.5
        assert options["margin_tolerance"] == 1e-9
        assert options["max_relative_error"] <= 1e-9
        assert projection.fraction_within_10pct == 1.0
    # The 65-and-over cells grow 21 percent by 2026, which pushes some of
    # their households to the upper bound.
    assert result.year(2026).shift.max_ratio == pytest.approx(1.5)


def test_raking_is_the_bounded_minimum_over_household_person_counts(raked) -> None:
    """The year's weights are bounded_raking's answer on a matrix of persons
    per household and cell, built here independently."""
    frame, _, result = raked
    matrix = _household_cell_matrix(frame, ("age_group", "is_female"))
    base = frame.weights_for("household").values
    person_counts = matrix.to_numpy(dtype=float)
    fit = result.year(2026).demographic_fit
    keys = fit[["age_group", "is_female"]].astype(str).agg("|".join, axis=1)
    targets = fit.set_index(keys)["target"].reindex(matrix.columns).to_numpy()
    expected = bounded_raking(person_counts, targets, base, lower=0.8, upper=1.5)
    np.testing.assert_allclose(
        result.year(2026).weights.values, expected.weights, rtol=1e-9
    )


def test_raking_is_deterministic(raked) -> None:
    frame, projection, result = raked
    again = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2026,),
        demographics=projection,
        method=RAKING,
        min_weight_ratio=0.8,
        max_weight_ratio=1.5,
    )
    assert np.array_equal(
        again.year(2026).weights.values, result.year(2026).weights.values
    )


def test_total_series_factor_follows_the_raked_weights(raked) -> None:
    frame, _, result = raked
    base_total = float(
        (
            frame.resolve_weights("person").values * frame.person["employment_income"]
        ).sum()
    )
    for projection in result.years:
        aged_frame = result.frame_for(frame, projection.year)
        assert np.array_equal(
            aged_frame.weights_for("household").values, projection.weights.values
        )
        total = float(
            (
                aged_frame.resolve_weights("person").values
                * aged_frame.person["employment_income"]
            ).sum()
        )
        expected = base_total * {2025: 1.05, 2026: 1.10}[projection.year]
        assert total == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_each_year_starts_from_the_base_weights(method) -> None:
    """A year's weights do not depend on which other years were projected,
    and the reported distance is measured from the base-year weights."""
    frame, projection = _banded()
    options = {"epochs": 50} if method == ADAM else {}
    both = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025, 2026),
        demographics=projection,
        method=method,
        **options,
    )
    alone = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2026,),
        demographics=projection,
        method=method,
        **options,
    )
    weights = both.year(2026).weights.values
    assert np.array_equal(weights, alone.year(2026).weights.values)
    base = frame.weights_for("household").values
    shift = both.year(2026).shift
    assert shift.kl_distance == pytest.approx(kl_distance(weights, base), rel=1e-12)
    assert shift.max_ratio == pytest.approx((weights / base).max(), rel=1e-12)


def test_raking_refuses_bounds_a_cell_cannot_meet() -> None:
    frame, projection = _banded()
    # The 65-and-over cells need an average ratio of 1.21 in 2026.
    with pytest.raises(RakingInfeasibleError, match=r"age_group=65.*needs ratio 1\.21"):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2026,),
            demographics=projection,
            method=RAKING,
            max_weight_ratio=1.2,
        )


def test_raking_refuses_cells_no_weights_can_meet_where_adam_misses_them() -> None:
    """The single-year fixture has cells that conflict through shared
    households: no non-negative weights meet them all, so raking raises
    instead of returning weights that miss some."""
    frame = _frame(n_households=120, seed=3)
    with pytest.raises(RakingInfeasibleError, match="jointly"):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=_projection(frame),
            method=RAKING,
            max_weight_ratio=None,
        )


def test_method_options_are_checked() -> None:
    frame, projection = _banded()
    common = {"base_year": BASE_YEAR, "years": (2025,), "demographics": projection}
    with pytest.raises(ValueError, match="method must be one of"):
        static_aging(frame, method="newton", **common)
    with pytest.raises(ValueError, match=r"epochs, seed apply only to method='adam'"):
        static_aging(frame, method=RAKING, epochs=10, seed=1, **common)
    with pytest.raises(
        ValueError, match=r"min_weight_ratio apply only to method='raking'"
    ):
        static_aging(frame, min_weight_ratio=0.5, **common)
    with pytest.raises(ValueError, match=r"min_weight_ratio must be in \[0, 1\]"):
        static_aging(frame, method=RAKING, min_weight_ratio=1.5, **common)
    with pytest.raises(ValueError, match="max_weight_ratio must be at least 1"):
        static_aging(frame, method=RAKING, max_weight_ratio=0.5, **common)


def test_adam_default_calls_calibrate_with_the_previous_arguments(monkeypatch) -> None:
    """The default path hands calibrate the same arguments it always has, and
    calibrate is deterministic for them, so its weights are unchanged."""
    # The package exports the function under the module's name.
    module = importlib.import_module("microcosm.calibrate.static_aging")

    calls = []
    real = module.calibrate

    def recording(frame, targets, **kwargs):
        calls.append((frame, targets, kwargs))
        return real(frame, targets, **kwargs)

    monkeypatch.setattr(module, "calibrate", recording)
    frame = _frame(n_households=80)
    result = static_aging(
        frame, base_year=BASE_YEAR, years=(2025,), demographics=_projection(frame)
    )
    ((called_frame, targets, kwargs),) = calls
    assert called_frame is frame
    assert kwargs == {
        "weight_entity": "household",
        "epochs": 256,
        "learning_rate": 0.02,
        "mass": FREE_MASS,
        "mass_reason": "static aging: 2025 population by age, is_female",
        "max_weight_ratio": 5.0,
        "l2_lambda": 0.0,
        "l2_basis": "record",
        "seed": 0,
    }
    assert all(target.name.startswith("population[age=") for target in targets)
    again = real(frame, targets, **kwargs)
    assert np.array_equal(again.weights, result.year(2025).weights.values)
    assert result.year(2025).nested_fit == ()

    calls.clear()
    static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=_projection(frame),
        epochs=7,
        learning_rate=0.1,
        l2_lambda=0.5,
        l2_basis=L2_BASIS_CHI_SQUARE,
        seed=3,
        max_weight_ratio=2.0,
    )
    ((_, _, kwargs),) = calls
    assert (kwargs["epochs"], kwargs["learning_rate"], kwargs["seed"]) == (7, 0.1, 3)
    assert (kwargs["l2_lambda"], kwargs["l2_basis"]) == (0.5, L2_BASIS_CHI_SQUARE)
    assert kwargs["max_weight_ratio"] == 2.0


def test_weight_shift_statistics() -> None:
    base = np.array([1.0, 2.0, 4.0, 0.0])
    weights = np.array([1.0, 3.0, 2.0, 0.0])
    fit = pd.DataFrame(
        {
            "base": [3.0, 4.0, 0.0, 1.0],
            "target": [4.0, 2.0, 5.0, 0.0],
            "achieved": [4.4, 2.0, 0.0, 7.0],
        }
    )
    shift = weight_shift(base, weights, [fit])
    assert shift.kl_distance == pytest.approx(kl_distance(weights, base))
    assert shift.chi_square_distance == pytest.approx(
        ((0.0) + 1.0 / 2.0 + 4.0 / 4.0) / 7.0
    )
    assert (shift.min_ratio, shift.max_ratio) == (0.5, 1.5)
    assert shift.effective_sample_size == pytest.approx(36.0 / 14.0)
    assert shift.base_effective_sample_size == pytest.approx(49.0 / 21.0)
    assert shift.share_changed == pytest.approx(2.0 / 3.0)
    # Rows without base support or with a zero target are not scored.
    assert shift.max_margin_error == pytest.approx(0.1)
    assert set(shift.to_dict()) == {
        "kl_distance",
        "chi_square_distance",
        "min_ratio",
        "max_ratio",
        "effective_sample_size",
        "base_effective_sample_size",
        "share_changed",
        "max_margin_error",
    }
    assert weight_shift(base, weights).max_margin_error is None
    with pytest.raises(ValueError, match="shape"):
        weight_shift(base, weights[:2])
    with pytest.raises(ValueError, match="missing columns"):
        weight_shift(base, weights, [fit.drop(columns=["base"])])
    with pytest.raises(ValueError, match="positive base weight"):
        weight_shift(np.zeros(2), np.ones(2))


def _with_marital(frame: Frame, seed: int = 5) -> Frame:
    rng = np.random.default_rng(seed)
    age = frame.person["age"].to_numpy()
    draw = rng.choice(MARITAL_STATUSES, size=len(age), p=[0.3, 0.45, 0.1, 0.15])
    status = np.where(age < 15, "never_married", draw)
    return frame.with_columns("person", marital_status=status)


def _marital_margin(
    frame: Frame, married_growth: float = 1.05, group: str = "age_group"
) -> NestedMargin:
    """Base-year counts at the frame's own split; married grows each year."""
    person = frame.person.assign(w=frame.resolve_weights("person").values)
    cells = [group, "is_female", "marital_status"]
    base = (
        person.groupby(cells, as_index=False)["w"].sum().rename(columns={"w": "count"})
    )
    rows = []
    for year, power in ((BASE_YEAR, 0), (2025, 1), (2026, 2)):
        counts = base.copy()
        counts["count"] = (
            counts["count"]
            * np.where(counts["marital_status"] == "married", married_growth, 1.0)
            ** power
        )
        counts["year"] = year
        rows.append(counts)
    return NestedMargin(
        projection=DemographicProjection(counts=pd.concat(rows), cells=tuple(cells)),
        within=(group, "is_female"),
    )


@pytest.fixture(scope="module")
def nested_raked():
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = _marital_margin(frame)
    result = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025, 2026),
        demographics=projection,
        method=RAKING,
        max_weight_ratio=3.0,
        nested=(margin,),
    )
    return frame, margin, result


def test_nested_targets_split_each_groups_demographic_target(nested_raked) -> None:
    """Within each age group and sex the marital targets sum to the group's
    demographic target, split by base count times projected growth."""
    _, margin, result = nested_raked
    for projection in result.years:
        (nested,) = projection.nested_fit
        groups = ["age_group", "is_female"]
        demographic = projection.demographic_fit.set_index(groups)["target"]
        nested_sum = nested.groupby(groups)["target"].sum()
        np.testing.assert_allclose(
            nested_sum.to_numpy(),
            demographic.loc[nested_sum.index].to_numpy(),
            rtol=1e-12,
        )
        power = projection.year - BASE_YEAR
        raw = (
            nested["base"]
            * np.where(nested["marital_status"] == "married", 1.05, 1.0) ** power
        )
        share = raw / raw.groupby([nested[g] for g in groups]).transform("sum")
        expected = (
            share * demographic.loc[pd.MultiIndex.from_frame(nested[groups])].to_numpy()
        )
        np.testing.assert_allclose(nested["target"], expected, rtol=1e-12)
    assert margin.within == ("age_group", "is_female")


def test_raking_meets_nested_and_demographic_cells(nested_raked) -> None:
    _, _, result = nested_raked
    for projection in result.years:
        (nested,) = projection.nested_fit
        for fit in (projection.demographic_fit, nested):
            supported = fit["target"] > 0
            error = (fit["achieved"] - fit["target"]).abs() / fit["target"]
            assert error[supported].max() <= 1e-9
        assert projection.shift.max_margin_error <= 1e-9
        names = [d.name for d in projection.calibration.diagnostics]
        assert any("marital_status=married" in name for name in names)
    # Married persons grew 5 percent a year within fixed group sizes.
    married = result.year(2026).nested_fit[0]["marital_status"] == "married"
    nested = result.year(2026).nested_fit[0]
    assert nested.loc[married, "achieved"].sum() > nested.loc[married, "base"].sum()


def test_adam_accepts_nested_margins() -> None:
    frame, projection = _banded()
    frame = _with_marital(frame)
    result = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=projection,
        epochs=50,
        nested=(_marital_margin(frame),),
    )
    (nested,) = result.year(2025).nested_fit
    assert len(nested) == len(_marital_margin(frame).projection.for_year(2025))
    names = [d.name for d in result.year(2025).calibration.diagnostics]
    assert any("marital_status=" in name for name in names)


def test_nested_parent_columns_must_be_constant_within_each_demographic_cell() -> None:
    frame, projection = _banded()
    frame = _with_marital(frame)
    # Bands that cut across the demographic age groups.
    frame = frame.with_columns(
        "person", other_band=age_band(frame.person["age"], (0, 20, 40, 60, 80))
    )
    margin = _marital_margin(frame, group="other_band")
    with pytest.raises(ValueError, match="vary inside demographic cell"):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            method=RAKING,
            nested=(margin,),
        )


def test_nested_group_with_no_projected_split_is_refused() -> None:
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = _marital_margin(frame)
    counts = margin.projection.counts.copy()
    group = (counts["year"] == 2025) & (counts["age_group"] == 65) & counts["is_female"]
    counts.loc[group, "count"] = 0.0
    emptied = NestedMargin(
        projection=DemographicProjection(counts=counts, cells=margin.projection.cells),
        within=margin.within,
    )
    with pytest.raises(ValueError, match="no supported cell with a positive"):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            method=RAKING,
            nested=(emptied,),
        )


def test_nested_margin_validation() -> None:
    frame, _ = _banded()
    projection = _marital_margin(_with_marital(frame)).projection
    with pytest.raises(ValueError, match="at least one column"):
        NestedMargin(projection=projection, within=())
    with pytest.raises(ValueError, match="not cells"):
        NestedMargin(projection=projection, within=("region",))
    with pytest.raises(ValueError, match="outside within"):
        NestedMargin(projection=projection, within=projection.cells)


def test_age_band() -> None:
    assert age_band([0, 14, 15, 24, 25, 80, 85, 99], MARITAL_AGE_BANDS).tolist() == [
        -1,
        -1,
        15,
        15,
        25,
        75,
        85,
        85,
    ]
    for edges in ((), (15, 15), (25, 15), (-1, 15), (15.5,), (True,)):
        with pytest.raises(ValueError, match="Age band edges"):
            age_band([20], edges)
    with pytest.raises(ValueError, match="finite"):
        age_band([np.nan], MARITAL_AGE_BANDS)


def _ssa_marital_csv(path) -> pd.DataFrame:
    rows = []
    for year in (2024, 2025):
        for age in range(0, 101):
            row = {"Year": year, "Age": age}
            for sex, offset in (("M", 0), ("F", 1)):
                parts = {
                    "Sin": 40 + offset,
                    "Mar": 0 if age < 15 else 30 + (year - 2024),
                    "Wid": 0 if age < 15 else 5,
                    "Div": 0 if age < 15 else 10 + age // 50,
                }
                for code, value in parts.items():
                    row[f"{sex} {code}"] = value
                row[f"{sex} Tot"] = sum(parts.values())
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


def test_ssa_marital_projection_parses_bands_and_statuses(tmp_path) -> None:
    path = tmp_path / "SSPopJul_TR2024.csv"
    table = _ssa_marital_csv(path)
    margin = ssa_marital_projection(path)
    projection = margin.projection
    assert margin.within == ("marital_age_band", "is_female")
    assert projection.cells == ("marital_age_band", "is_female", "marital_status")
    assert projection.years == (2024, 2025)
    cells = projection.for_year(2025)
    assert sorted(cells["marital_age_band"].unique()) == list(MARITAL_AGE_BANDS)
    assert set(cells["marital_status"]) == set(MARITAL_STATUSES)
    # Ages under 15 are left out; ages 85 to 100 pool into the top band.
    adults = table[(table["Year"] == 2025) & (table["Age"] >= 15)]
    assert projection.total(2025) == pytest.approx(
        adults[["M Tot", "F Tot"]].to_numpy().sum()
    )
    top_married_men = cells[
        (cells["marital_age_band"] == 85)
        & ~cells["is_female"]
        & (cells["marital_status"] == "married")
    ]["count"].item()
    assert top_married_men == pytest.approx(16 * 31)
    widowed_women_15 = cells[
        (cells["marital_age_band"] == 15)
        & cells["is_female"]
        & (cells["marital_status"] == "widowed")
    ]["count"].item()
    assert widowed_women_15 == pytest.approx(10 * 5)
    assert "marital status" in projection.source


def test_ssa_marital_projection_requires_marital_columns(tmp_path) -> None:
    path = tmp_path / "SSA.csv"
    _ssa_marital_csv(path).drop(columns=["F Div"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"missing marital-status columns \['F Div'\]"):
        ssa_marital_projection(path)
