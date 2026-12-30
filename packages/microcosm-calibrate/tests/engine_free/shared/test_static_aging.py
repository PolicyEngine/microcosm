"""Behavioral contracts for static aging.

Weights carry demographics only: each projected year's weights reproduce that
year's population by cell and nothing else. Dollar columns follow their series
through factors: a national total is hit exactly under the year's weights, an
index applies as a ratio, an unmapped column carries over. Program counts are
predictions the projected frame makes and are never fed back.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import importlib
import io
import json
import math
import pickle
import re
import types
import warnings
import weakref
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import sparse, special

from microcosm.calibrate import (
    ADAM,
    BOUNDS_LADDER,
    COUNT_FORM,
    FREE_MASS,
    L2_BASIS_CHI_SQUARE,
    MARITAL_AGE_BANDS,
    MARITAL_LEVELS_CALIBRATED,
    MARITAL_STATUSES,
    MEAN_FORM,
    RAKING,
    CellPooling,
    ColumnGroup,
    DemographicProjection,
    NestedMargin,
    PersonDistance,
    RakingConvergenceError,
    RakingError,
    RakingInfeasibleError,
    SeriesProjection,
    Target,
    age_band,
    bounded_raking,
    cbo_marital_projection,
    cbo_population_projection,
    chi_square_distance,
    five_year_age_pooling,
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
#: How far the receipts' KL distance may sit from raking's direct form
#: (:func:`kl_distance`): the direct form's terms near ratio one keep an
#: absolute rounding error of a few eps per unit of weight, which the
#: receipts' series removes; 45 eps leaves room for weights summing to ten
#: times the base.
_KL_ROUNDING = 1e-14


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
        # 2025.5 must not truncate into 2025, which every cell would then hold.
        (
            lambda p: p.counts.assign(year=p.counts["year"].replace(2025, 2025.5)),
            r"DemographicProjection has non-integer years \['2025.5'\]",
        ),
        # Checked before the integer cast, which would wrap it.
        (
            lambda p: p.counts.assign(
                year=np.where(p.counts["year"] == 2026, 1e19, p.counts["year"])
            ),
            r"DemographicProjection has years outside 1900 to 2300 \['1e\+19'\]",
        ),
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


@pytest.mark.parametrize(
    "years, bad",
    [
        ((2025.9,), "['2025.9']"),
        ((2025, 2026.5), "['2026.5']"),
        ((2025.5,), "['2025.5']"),
    ],
)
def test_static_aging_refuses_a_requested_year_that_is_not_whole(years, bad) -> None:
    """Sol r2 finding 10: ``int()`` truncated 2025.9 to 2025, which projected
    a year the caller never asked for. A requested year is checked as
    DemographicProjection checks its years, naming it."""
    frame = _frame(n_households=40)
    with pytest.raises(
        ValueError,
        match=r"^static_aging has non-integer requested years " + re.escape(bad),
    ):
        static_aging(
            frame, base_year=BASE_YEAR, years=years, demographics=_projection(frame)
        )


def test_static_aging_reads_a_whole_float_year_as_that_year() -> None:
    """2025.0 passes, as DemographicProjection's rule passes it: it is year
    2025, a Python int in the result."""
    frame = _frame(n_households=40)
    projection = _projection(frame)
    common = {"base_year": BASE_YEAR, "demographics": projection, "epochs": 5}
    whole = static_aging(frame, years=(2025.0, np.int64(2026)), **common)
    assert whole.year_list == (2025, 2026)
    assert all(type(year) is int for year in whole.year_list)
    exact = static_aging(frame, years=(2025, 2026), **common)
    for got, expected in zip(whole.years, exact.years, strict=True):
        np.testing.assert_array_equal(got.weights.values, expected.weights.values)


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
    frame = frame.with_columns("person", business_income=values, indexed_amount=values)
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
    frame = frame.with_columns("person", employment_income=0.0)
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
    # The receipt sums terms near ratio one by a series; raking's direct form
    # differs from it there by its own rounding, about eps per unit of base
    # weight (_KL_ROUNDING).
    assert shift.kl_distance == pytest.approx(
        kl_distance(weights, base), rel=1e-12, abs=_KL_ROUNDING
    )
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
    # Ratios 0.5, 1.0 and 1.5 over the three supported records, unweighted.
    assert shift.p1_ratio == pytest.approx(0.51)
    assert shift.median_ratio == pytest.approx(1.0)
    assert shift.p99_ratio == pytest.approx(1.49)
    assert shift.effective_sample_size_ratio == pytest.approx(
        (36.0 / 14.0) / (49.0 / 21.0)
    )
    # Rows without base support or with a zero target are not scored.
    assert shift.max_margin_error == pytest.approx(0.1)
    assert set(shift.to_dict()) == {
        "kl_distance",
        "chi_square_distance",
        "min_ratio",
        "p1_ratio",
        "median_ratio",
        "p99_ratio",
        "max_ratio",
        "effective_sample_size",
        "base_effective_sample_size",
        "effective_sample_size_ratio",
        "share_changed",
        "max_margin_error",
        "unavailable",
    }
    assert shift.unavailable == {}
    assert shift.to_dict()["unavailable"] == {}
    assert weight_shift(base, weights).max_margin_error is None
    with pytest.raises(ValueError, match="shape"):
        weight_shift(base, weights[:2])
    with pytest.raises(ValueError, match="missing columns"):
        weight_shift(base, weights, [fit.drop(columns=["base"])])
    with pytest.raises(ValueError, match="positive base weight"):
        weight_shift(np.zeros(2), np.ones(2))
    for bad in (np.nan, np.inf, -1.0):
        with pytest.raises(ValueError, match="finite, non-negative weights"):
            weight_shift(base, np.array([1.0, bad, 2.0, 0.0]))
        with pytest.raises(ValueError, match="finite, non-negative base_weights"):
            weight_shift(np.array([1.0, bad, 4.0, 0.0]), weights)


def _exact_shift(base: list[float], year: list[float]) -> dict[str, float]:
    """The weight shift's distances and sizes, from the floats' exact values.

    Each ``d_i / sum(d)``, ``w_i / d_i`` and Kish ratio is formed in exact
    rational arithmetic and rounded once, so the reference holds at any
    float64 scale; only the KL term's logarithm is a float64 one."""
    d, w = [Fraction(x) for x in base], [Fraction(x) for x in year]
    total = sum(d)
    chi = sum((wi - di) ** 2 / di for wi, di in zip(w, d, strict=True)) / total
    kl = 0.0
    for wi, di in zip(w, d, strict=True):
        g = wi / di
        kl += float(di / total) * (
            float(g) * math.log(g) - float(g) + 1.0 if g else 1.0
        )
    return {
        "kl_distance": kl,
        "chi_square_distance": float(chi),
        "effective_sample_size": float(sum(w) ** 2 / sum(x * x for x in w)),
        "base_effective_sample_size": float(total**2 / sum(x * x for x in d)),
    }


@pytest.mark.parametrize(
    "base, year",
    [
        # One record, the r2 review's cases: unscaled, the chi-square square
        # underflowed to 0 (subnormal) or overflowed to inf (near 1e308), and
        # Kish's sizes came out 0 or NaN, not 1.
        ([3 * 2.0**-1074], [7 * 2.0**-1074]),
        ([5e307], [1e308]),
        # Several records whose weights differ; near 1e308 the base total and
        # the year's total overflow float64 unscaled.
        (
            [3 * 2.0**-1074, 5 * 2.0**-1074, 2.0**-1070],
            [7 * 2.0**-1074, 2.0**-1073, 0.0],
        ),
        ([1e308, 1.5e308, 4e307], [1.7e308, 9e307, 1e308]),
        ([2.0**-1000, 3 * 2.0**-1001], [2.0**-999, 2.0**-1001]),
    ],
)
def test_weight_shift_holds_at_the_ends_of_float64(base, year) -> None:
    """r2 review finding 3: the distances and Kish's effective sample sizes
    are computed with the weights scaled by a power of two, so at float64's
    ends they match their exact values, not 0, ``inf`` or ``NaN``."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shift = weight_shift(np.array(base), np.array(year))
    exact = _exact_shift(base, year)
    for name, value in exact.items():
        assert getattr(shift, name) == pytest.approx(value, rel=1e-12), name
    assert shift.effective_sample_size_ratio == pytest.approx(
        exact["effective_sample_size"] / exact["base_effective_sample_size"],
        rel=1e-12,
    )
    assert shift.unavailable == {}
    record = json.loads(json.dumps(shift.to_dict(), allow_nan=False))
    assert record["unavailable"] == {}


def test_weight_shift_withholds_what_float64_cannot_hold() -> None:
    """Each withheld distance is ``None`` with its reason, never 0, ``inf``
    or ``NaN``, and the scaling warns of nothing."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # A record with no base weight but a positive weight: infinite.
        infinite = weight_shift(np.array([1.0, 0.0]), np.array([1.0, 2.0]))
        # A base weight below 2 ** -1022 of the base total: scaled, it would
        # round (3 * 2 ** -1074 halves to 1.5 * 2 ** -1074).
        spread = weight_shift(
            np.array([1.0, 3 * 2.0**-1074]), np.array([1.0, 3 * 2.0**-1074])
        )
        # A year weight 2 ** 1030 times the base total: both distances, and
        # the one weight ratio every ratio statistic reads, are above
        # float64's range (r3 review finding 4: the ratio statistics were
        # inf, and computing them warned).
        huge = weight_shift(np.array([1e-300]), np.array([1e10]))
    for shift, start, ratios in (
        (infinite, "infinite", set()),
        (huge, "not finite in float64", set(_RATIO_STATISTICS)),
        (spread, "withheld", set()),
    ):
        assert shift.kl_distance is None and shift.chi_square_distance is None
        assert set(shift.unavailable) == {"kl_distance", "chi_square_distance"} | ratios
        assert shift.unavailable["kl_distance"].startswith(start)
        for name in ratios:
            assert getattr(shift, name) is None
            assert "past float64's largest value" in shift.unavailable[name]
        # Kish's sizes need no shared scale, so they stay available.
        assert shift.effective_sample_size_ratio is not None
        record = json.loads(json.dumps(shift.to_dict(), allow_nan=False))
        assert record["kl_distance"] is None
        assert record["unavailable"] == dict(shift.unavailable)
    assert spread.effective_sample_size == pytest.approx(1.0)
    assert spread.base_effective_sample_size == pytest.approx(1.0)


#: The weight shift's ratio statistics, each withheld on its own.
_RATIO_STATISTICS = ("min_ratio", "p1_ratio", "median_ratio", "p99_ratio", "max_ratio")


def test_weight_shift_holds_the_r3_review_example() -> None:
    """Sol r3 (microcosm#1950) finding 4: base weights ``[0.75, 1e-309]``
    moved to ``[0.75, 1]``. The second ratio, about ``1e309``, is past
    float64's largest value, so the maximum and every percentile that
    interpolates toward it came out ``inf`` or ``NaN`` (with warnings), and
    the KL distance was withheld though it is about 947.33: the direct
    term ``w log(w / d)`` overflowed, while ``w (log w - log d)`` is about
    710.5. Each ratio statistic that reads the overflowed ratio is now
    ``None`` with its reason, the minimum (which reads only the ratio 1)
    stays, and the KL distance takes that term from the logarithms."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shift = weight_shift(np.array([0.75, 1e-309]), np.array([0.75, 1.0]))
    assert shift.min_ratio == 1.0
    assert "min_ratio" not in shift.unavailable
    for name in _RATIO_STATISTICS[1:]:
        assert getattr(shift, name) is None
        assert shift.unavailable[name].startswith("withheld: it reads a weight ratio")
        assert "past float64's largest value" in shift.unavailable[name]
    # The first record's term is 0; the second's is
    # 1 (log 1 - log 1e-309) - 1 + 1e-309, over sum(d) = 0.75.
    expected = ((0.0 - math.log(1e-309)) - 1.0 + 1e-309) / 0.75
    assert shift.kl_distance == pytest.approx(expected, rel=1e-14)
    assert shift.kl_distance == pytest.approx(947.33, abs=0.01)
    assert "kl_distance" not in shift.unavailable
    # Chi-square's (w - d) ** 2 / d is itself about 1.3e309: withheld.
    assert shift.chi_square_distance is None
    assert shift.unavailable["chi_square_distance"].startswith("not finite in float64")
    record = json.loads(json.dumps(shift.to_dict(), allow_nan=False))
    assert record["max_ratio"] is None and record["min_ratio"] == 1.0
    assert record["unavailable"] == dict(shift.unavailable)
    for copied in (pickle.loads(pickle.dumps(shift)), copy.deepcopy(shift)):
        assert copied == shift


def test_weight_shift_ranks_a_zero_weight_before_a_ratio_rounded_to_zero() -> None:
    """A positive weight of ``5e-324`` over a base weight of ``1e10`` has a
    ratio float64 rounds to 0, which would be reported as a weight that fell
    to nothing; a zero weight's ratio is exactly 0. The minimum reads the
    zero weight's ratio and stays 0. The 1st percentile and the median
    (ranks 0 and 1, and 1 and 2, of 3) and the 99th (ranks 1 and 2) read
    the rounded ratio and are withheld; the maximum, 1, stays."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shift = weight_shift(np.array([1.0, 1e10, 1.0]), np.array([1.0, 5e-324, 0.0]))
    assert shift.min_ratio == 0.0
    assert shift.max_ratio == 1.0
    assert {"min_ratio", "max_ratio"}.isdisjoint(shift.unavailable)
    for name in ("p1_ratio", "median_ratio", "p99_ratio"):
        assert getattr(shift, name) is None
        assert "below float64's smallest normal value" in shift.unavailable[name]
    json.dumps(shift.to_dict(), allow_nan=False)


def test_weight_shift_keeps_the_direct_forms_on_ordinary_weights() -> None:
    """On ordinary weights nothing is withheld or taken another way: the
    ratio statistics are numpy's own on ``w / d`` and the KL distance is the
    direct form (with the series near ratio one) on the scaled weights, bit
    for bit."""
    module = _static_aging_module()
    rng = np.random.default_rng(3)
    base = rng.uniform(0.5, 2000.0, 400)
    year = base * rng.uniform(0.2, 3.0, 400)
    year[:5] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shift = weight_shift(base, year)
    assert shift.unavailable == {}
    ratio = year / base
    assert shift.min_ratio == float(ratio.min())
    assert shift.max_ratio == float(ratio.max())
    for name, quantile in (
        ("p1_ratio", 0.01),
        ("median_ratio", 0.5),
        ("p99_ratio", 0.99),
    ):
        assert getattr(shift, name) == float(np.quantile(ratio, quantile))
    exponent = module._sum_exponent(base)
    w, d = np.ldexp(year, exponent), np.ldexp(base, exponent)
    terms = special.xlogy(w, w / d) - w + d
    u = (w - d) / d
    near = np.abs(u) <= module._KL_SERIES_RADIUS
    assert near.any() and (~near).any()
    series = np.full(int(near.sum()), module._KL_SERIES[-1])
    for coefficient in reversed(module._KL_SERIES[:-1]):
        series = series * u[near] + coefficient
    terms[near] = (w - d)[near] * u[near] * series
    assert shift.kl_distance == float(np.sum(terms) / float(d.sum()))


def test_weight_shift_withholds_a_margin_error_past_float64s_largest_value() -> None:
    """A cell achieved at ``1e10`` against a target of ``1e-300`` misses it
    by about ``1e310`` times the target, past float64's largest value: the
    margin error is ``None`` with its reason, not ``inf``. An ordinary fit's
    error is the direct one."""
    fit = pd.DataFrame(
        {"base": [1.0, 1.0], "target": [1e-300, 2.0], "achieved": [1e10, 2.2]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shift = weight_shift(np.ones(2), np.ones(2), [fit])
    assert shift.max_margin_error is None
    assert shift.unavailable["max_margin_error"].startswith("not finite in float64")
    json.dumps(shift.to_dict(), allow_nan=False)
    ordinary = weight_shift(np.ones(2), np.ones(2), [fit.iloc[1:]])
    assert ordinary.max_margin_error == abs(2.2 - 2.0) / 2.0
    assert ordinary.unavailable == {}


def test_a_difference_whose_square_underflows_withholds_the_distance() -> None:
    """A record whose weight and base weight sit near ``2 ** -600`` of the
    base total: scaled exactly, their difference still squares below
    float64's normal range, to 0 here, so chi-square would drop the record's
    term. Unscaled, ``chi_square_distance`` gave 0 for a true distance near
    ``2 ** -600``. Chi-square is withheld with its reason; KL stays when the
    weight is 0, since that term is the base weight exactly, and is withheld
    too when the weight is positive."""
    base = np.array([1.0, 2.0**-600])
    dropped_weights = np.array([1.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dropped = weight_shift(base, dropped_weights)
        nudged = weight_shift(base, np.array([1.0, 2.0**-600 * (1.0 + 2.0**-52)]))
    assert chi_square_distance(dropped_weights, base) == 0.0
    assert dropped.chi_square_distance is None
    assert set(dropped.unavailable) == {"chi_square_distance"}
    reason = dropped.unavailable["chi_square_distance"]
    assert reason.startswith("withheld") and "2 ** -511" in reason
    assert dropped.kl_distance == 2.0**-600
    assert nudged.kl_distance is None and nudged.chi_square_distance is None
    assert set(nudged.unavailable) == {"kl_distance", "chi_square_distance"}
    for shift in (dropped, nudged):
        assert shift.effective_sample_size_ratio is not None
        json.dumps(shift.to_dict(), allow_nan=False)


def test_weight_shift_withholds_a_non_finite_effective_sample_size(
    monkeypatch,
) -> None:
    """A Kish size float64 cannot give is ``None`` with its reason, and the
    ratio is ``None`` rather than a division by it."""
    module = _static_aging_module()
    monkeypatch.setattr(module, "effective_sample_size", lambda values: math.nan)
    shift = weight_shift(np.array([1.0, 2.0]), np.array([2.0, 1.0]))
    assert shift.effective_sample_size is None
    assert shift.base_effective_sample_size is None
    assert shift.effective_sample_size_ratio is None
    assert set(shift.unavailable) == {
        "effective_sample_size",
        "base_effective_sample_size",
        "effective_sample_size_ratio",
    }
    assert shift.kl_distance is not None


def test_weight_shift_record_is_read_only_and_never_divides_by_zero() -> None:
    reasons = {"kl_distance": "a reason"}
    shift = _static_aging_module().WeightShift(
        kl_distance=None,
        chi_square_distance=1.0,
        min_ratio=1.0,
        max_ratio=1.0,
        effective_sample_size=1.0,
        base_effective_sample_size=0.0,
        share_changed=0.0,
        max_margin_error=None,
        p1_ratio=1.0,
        median_ratio=1.0,
        p99_ratio=1.0,
        unavailable=reasons,
    )
    # A zero base size gives no ratio, not a ZeroDivisionError.
    assert shift.effective_sample_size_ratio is None
    reasons["kl_distance"] = "changed"
    assert dict(shift.unavailable) == {"kl_distance": "a reason"}
    with pytest.raises(TypeError):
        shift.unavailable["kl_distance"] = "changed"
    for copied in (pickle.loads(pickle.dumps(shift)), copy.deepcopy(shift)):
        assert copied == shift
        assert hash(copied) == hash(shift)
        assert dict(copied.unavailable) == {"kl_distance": "a reason"}
        with pytest.raises(TypeError):
            copied.unavailable["kl_distance"] = "changed"
    assert type(shift.to_dict()["unavailable"]) is dict
    assert shift.to_dict()["effective_sample_size_ratio"] is None


def _exact_kl_near_one(base: float, year: float) -> Fraction:
    """``d h(u)``, ``h(u) = (1 + u) log(1 + u) - u``, from its series in exact
    arithmetic at the floats' exact ``u``; for ``|u| < 1e-2`` the 30 terms
    leave under ``1e-60`` of it."""
    d, u = Fraction(base), (Fraction(year) - Fraction(base)) / Fraction(base)
    return d * sum((-1) ** j * u ** (j + 2) / ((j + 1) * (j + 2)) for j in range(30))


@pytest.mark.parametrize("delta", [1e-12, 1e-9, 2.0**-30, 1e-6, -1e-6, 1e-3, -4e-3])
def test_the_kl_distance_holds_near_ratio_one(delta) -> None:
    """r2 review finding 3: near ratio one the direct KL form cancels, so a
    year whose weights barely moved came out with no correct digit (0 or a
    multiple of ``2 ** -52``, possibly negative). The receipt's KL sums those
    terms by a series and matches the exact value."""
    base = np.array([1.0, 3.0, 0.5, 2.0])
    year = base * (1.0 + delta)
    exact = sum(
        (_exact_kl_near_one(d, w) for d, w in zip(base, year, strict=True)),
        Fraction(0),
    ) / Fraction(float(base.sum()))
    shift = weight_shift(base, year)
    assert shift.kl_distance > 0.0
    assert shift.kl_distance == pytest.approx(float(exact), rel=1e-13, abs=0)
    if abs(delta) <= 1e-9:
        # The direct form, raking.kl_distance's, keeps an error near eps per
        # unit of weight against a true value near delta ** 2 / 2: it misses
        # by more than half.
        assert abs(kl_distance(year, base) - float(exact)) > 0.5 * float(exact)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("power", [10, 15, 20, 25])
def test_a_one_person_distance_near_ratio_one_sits_on_or_above_its_bounds(
    power, sign
) -> None:
    """One person, base 1, targeted at ``1 + 2 ** -power`` or
    ``1 - 2 ** -power`` and weighted to it: the distances are the exact
    minima, and the bounds sit at or below them, at ``tau = 0`` too. With the
    direct KL form's error near ``2 eps / u ** 2``, the distance could fall
    below its bound."""
    module = _static_aging_module()
    target = 1.0 + sign * 2.0**-power
    problem = _year_problem(
        [np.ones(1, dtype=bool)], np.array([target]), np.zeros(1, int)
    )
    for tolerance in (0.0, 1e-9):
        distance = module._person_distance(
            problem, np.ones(1), np.array([target]), tolerance=tolerance, year=2025
        )
        assert distance.unavailable_bounds == {}
        assert distance.unavailable_distances == {}
        assert distance.kl_distance == pytest.approx(
            float(_exact_kl_near_one(1.0, target)), rel=1e-13, abs=0
        )
        assert distance.chi_square_distance == (target - 1.0) ** 2
        assert distance.kl_distance >= distance.kl_lower_bound
        assert distance.chi_square_distance >= distance.chi_square_lower_bound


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
    assert margin.projection_anchor_requires == MARITAL_LEVELS_CALIBRATED


def test_ssa_marital_projection_requires_marital_columns(tmp_path) -> None:
    path = tmp_path / "SSA.csv"
    _ssa_marital_csv(path).drop(columns=["F Div"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"missing marital-status columns \['F Div'\]"):
        ssa_marital_projection(path)


@pytest.mark.parametrize(
    "mutate, match",
    [
        # Row 40 is 2024, age 40. 40.5 must not truncate into age 40, whose
        # cell would then count both rows.
        (
            lambda t: t.assign(Age=np.where(t.index == 40, 40.5, t["Age"])),
            r"non-integer ages \['40.5'\]",
        ),
        (
            lambda t: t.assign(Year=np.where(t.index == 0, 2024.5, t["Year"])),
            r"non-integer years \['2024.5'\]",
        ),
        # A repeated row would add its persons to the cell twice.
        (
            lambda t: pd.concat([t, t.iloc[[40]]]),
            r"more than one row for \(Year, Age\) \[\(2024, 40\)\]",
        ),
        (
            lambda t: t.assign(Age=t["Age"].replace(0, -1)),
            r"ages outside 0 to 150 \['-1'\]",
        ),
        # Checked before the integer cast, which would wrap it.
        (
            lambda t: t.assign(Age=np.where(t.index == 5, 1e19, t["Age"])),
            r"ages outside 0 to 150 \['1e\+19'\]",
        ),
        (
            lambda t: t.assign(Year=np.where(t.index == 0, 1e19, t["Year"])),
            r"years outside 1900 to 2300 \['1e\+19'\]",
        ),
        # Without its age-40 row, 2025's 35-44 band would shrink unnoticed.
        (
            lambda t: t[~((t["Year"] == 2025) & (t["Age"] == 40))],
            r"no row for \(Year, Age\) \(2025, 40\), an age another year holds; "
            r".*\(1 of 202 rows missing\)",
        ),
        # Sol r2 finding 9: labels a float parse rounds or reads as whole
        # numbers, refused as CBO's are, naming the first bad row (row 16 is
        # 2024, age 15).
        (
            lambda t: _relabel(t, "Age", 15, "15.00000000000000001"),
            r"ages \['15\.00000000000000001'\] that are not whole numbers written "
            r"in digits; the first is on data row 16\.",
        ),
        (
            lambda t: _relabel(t, "Year", 0, "2024.0000000000000001"),
            r"years \['2024\.0000000000000001'\] that are not whole numbers "
            r"written in digits; the first is on data row 1\.",
        ),
        (
            lambda t: _relabel(t, "Age", 10, "1e1"),
            r"ages \['1e1'\] that are not whole numbers written in digits; the "
            r"first is on data row 11\.",
        ),
        (
            lambda t: _relabel(t, "Age", 0, "-0"),
            r"ages \['-0'\] that are not whole numbers written in digits",
        ),
        (
            lambda t: _relabel(t, "Age", 15, "+15"),
            r"ages \['\+15'\]",
        ),
    ],
)
@pytest.mark.parametrize("reader", [ssa_population_projection, ssa_marital_projection])
def test_ssa_readers_refuse_malformed_files(tmp_path, mutate, match, reader) -> None:
    path = tmp_path / "SSPopJul_TR2024.csv"
    mutate(_ssa_marital_csv(path)).to_csv(path, index=False)
    with pytest.raises(ValueError, match=match):
        reader(path)


def _relabel(table: pd.DataFrame, column: str, row: int, text: str) -> pd.DataFrame:
    """``table`` with ``column``'s label on data row ``row + 1`` written as
    ``text``, every other label as it was."""
    labels = table[column].astype(str).to_numpy(dtype=object)
    labels[row] = text
    return table.assign(**{column: labels})


@pytest.mark.parametrize("reader", [ssa_population_projection, ssa_marital_projection])
def test_ssa_readers_read_whole_labels_with_zeros_and_spaces_alike(
    tmp_path, reader
) -> None:
    """``"15.0"`` and ``" 15 "`` are whole numbers written in digits, as
    CBO's readers take them: the projection is the one integer labels give."""
    plain = tmp_path / "plain.csv"
    table = _ssa_marital_csv(plain)
    zeros = tmp_path / "zeros.csv"
    table.assign(
        Age=table["Age"].astype(float), Year=table["Year"].astype(float)
    ).to_csv(zeros, index=False)
    spaced = tmp_path / "spaced.csv"
    _relabel(_relabel(table, "Age", 15, " 15 "), "Year", 0, " 2024").to_csv(
        spaced, index=False
    )
    assert "15.0" in zeros.read_text() and " 15 " in spaced.read_text()

    def counts(path):
        result = reader(path, label="SSA.csv")
        projection = (
            result if reader is ssa_population_projection else result.projection
        )
        return projection.counts

    expected = counts(plain)
    for path in (zeros, spaced):
        pd.testing.assert_frame_equal(counts(path), expected)


def test_ssa_readers_accept_sparse_balanced_ages(tmp_path) -> None:
    """Ages need not be contiguous, only the same in every year."""
    path = tmp_path / "SSPopJul_TR2024.csv"
    table = _ssa_marital_csv(path)
    table[table["Age"].isin([3, 40, 85, 100])].to_csv(path, index=False)
    projection = ssa_population_projection(path)
    assert sorted(projection.for_year(2025)["age"].unique()) == [3, 40, 85]
    margin = ssa_marital_projection(path)
    assert sorted(margin.projection.for_year(2025)["marital_age_band"].unique()) == [
        35,
        85,
    ]


def _with_count(table: pd.DataFrame, cells: dict) -> pd.DataFrame:
    """``table`` with each ``(year, age, column)`` in ``cells`` set to its value.

    The columns become objects first, so a string or a blank can sit among
    the numbers the CSV then writes.
    """
    table = table.copy()
    for (year, age, column), value in cells.items():
        table[column] = table[column].astype(object)
        table.loc[(table["Year"] == year) & (table["Age"] == age), column] = value
    return table


def _bad_count_message(shown: str, year: int, age: int, column: str) -> str:
    return re.escape(
        f"SSA population file has {shown} for (Year, Age, column) "
        f"({year}, {age}, '{column}'); every count a reader sums must be a "
        "finite, non-negative number"
    )


@pytest.mark.parametrize(
    "value, year, age, column, shown",
    [
        # Summing would skip the blank and shrink the 85+ cell.
        (np.nan, 2025, 87, "M Tot", "a blank count"),
        # Summing would take five persons off the 85+ cell.
        (-5, 2025, 87, "F Tot", "count '-5'"),
        ("12x", 2024, 40, "M Tot", "count '12x'"),
        (np.inf, 2025, 60, "F Tot", "count 'inf'"),
    ],
)
def test_ssa_population_reader_refuses_a_bad_count_before_summing(
    tmp_path, value, year, age, column, shown
) -> None:
    path = tmp_path / "SSPopJul_TR2024.csv"
    table = _ssa_marital_csv(path)
    # The valid fixture loads.
    assert ssa_population_projection(path).total(2025) == pytest.approx(
        table.loc[table["Year"] == 2025, ["M Tot", "F Tot"]].to_numpy().sum()
    )
    _with_count(table, {(year, age, column): value}).to_csv(path, index=False)
    with pytest.raises(ValueError, match=_bad_count_message(shown, year, age, column)):
        ssa_population_projection(path)


@pytest.mark.parametrize(
    "value, year, age, column, shown",
    [
        # Summing would skip the blank and shrink the 35-44 band.
        (np.nan, 2025, 40, "M Mar", "a blank count"),
        # Summing would take five widowed women off the 35-44 band.
        (-5, 2025, 41, "F Wid", "count '-5'"),
        ("12x", 2024, 90, "F Div", "count '12x'"),
        (np.inf, 2025, 60, "M Sin", "count 'inf'"),
        # Ages below the first band edge fall in no band, but a bad count
        # there still marks the file as malformed.
        (np.nan, 2025, 3, "F Sin", "a blank count"),
    ],
)
def test_ssa_marital_reader_refuses_a_bad_count_before_summing(
    tmp_path, value, year, age, column, shown
) -> None:
    path = tmp_path / "SSPopJul_TR2024.csv"
    table = _ssa_marital_csv(path)
    # The valid fixture loads.
    adults = table[(table["Year"] == 2025) & (table["Age"] >= 15)]
    assert ssa_marital_projection(path).projection.total(2025) == pytest.approx(
        adults[["M Tot", "F Tot"]].to_numpy().sum()
    )
    _with_count(table, {(year, age, column): value}).to_csv(path, index=False)
    with pytest.raises(ValueError, match=_bad_count_message(shown, year, age, column)):
        ssa_marital_projection(path)


@pytest.mark.parametrize(
    "reader, first",
    [
        # (2024, 30) comes first, but the population reader sums no M Div.
        (ssa_population_projection, (2024, 50, "F Tot", "count '-1'")),
        (ssa_marital_projection, (2024, 30, "M Div", "a blank count")),
    ],
)
def test_ssa_readers_name_the_first_bad_count_they_sum(tmp_path, reader, first):
    path = tmp_path / "SSPopJul_TR2024.csv"
    table = _ssa_marital_csv(path)
    bad = {
        (2025, 20, "M Tot"): np.nan,
        (2024, 50, "F Tot"): -1,
        (2024, 50, "F Mar"): -1,
        (2024, 30, "M Div"): np.nan,
    }
    _with_count(table, bad).to_csv(path, index=False)
    year, age, column, shown = first
    with pytest.raises(ValueError, match=_bad_count_message(shown, year, age, column)):
        reader(path)


@pytest.mark.parametrize(
    "value, shown",
    [
        # Past float64's largest value: pandas keeps the text or reads it as
        # inf, and either is refused.
        ("1e400", r"count '(?:1e400|inf)'"),
        # pandas reads NA and null (among its missing-value markers) as
        # missing, so the reader reports them as blank counts.
        ("NA", "a blank count"),
        ("null", "a blank count"),
    ],
)
@pytest.mark.parametrize(
    "reader, column",
    [(ssa_population_projection, "F Tot"), (ssa_marital_projection, "F Mar")],
)
def test_ssa_readers_refuse_an_overflowing_or_missing_count(
    tmp_path, reader, column, value, shown
) -> None:
    path = tmp_path / "SSPopJul_TR2024.csv"
    table = _ssa_marital_csv(path)
    _with_count(table, {(2025, 60, column): value}).to_csv(path, index=False)
    with pytest.raises(
        ValueError,
        match="SSA population file has "
        + shown
        + re.escape(
            f" for (Year, Age, column) (2025, 60, '{column}'); every count a "
            "reader sums must be a finite, non-negative number"
        ),
    ):
        reader(path)


@pytest.mark.parametrize(
    "reader, column",
    [(ssa_population_projection, "M Tot"), (ssa_marital_projection, "F Wid")],
)
def test_ssa_readers_refuse_an_all_boolean_count_column(
    tmp_path, reader, column
) -> None:
    """pandas reads a column of True and False as Booleans, which a float
    cast would turn into counts of 1 and 0."""
    path = tmp_path / "SSPopJul_TR2024.csv"
    table = _ssa_marital_csv(path)
    table.assign(**{column: table["Age"] % 2 == 0}).to_csv(path, index=False)
    with pytest.raises(
        ValueError, match=_bad_count_message("count 'True'", 2024, 0, column)
    ):
        reader(path)


# Distance form, bounds ladder and per-year receipts (microcosm#1950).


def _static_aging_module():
    # The package exports the function under the module's name.
    return importlib.import_module("microcosm.calibrate.static_aging")


def _banded_projection(frame: Frame, growth: float) -> DemographicProjection:
    """Base-year age-group cells at the frame's own counts, every cell
    growing by ``growth`` a year."""
    person = frame.person.assign(w=frame.resolve_weights("person").values)
    base = (
        person.groupby(["age_group", "is_female"], as_index=False)["w"]
        .sum()
        .rename(columns={"w": "count"})
    )
    rows = []
    for year, power in ((BASE_YEAR, 0), (2025, 1), (2026, 2)):
        cells = base.copy()
        cells["count"] = cells["count"] * growth**power
        cells["year"] = year
        rows.append(cells)
    return DemographicProjection(
        counts=pd.concat(rows), cells=("age_group", "is_female"), source="synthetic"
    )


def _banded_targets(frame: Frame, fit: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Persons per household and cell, and each cell's target, aligned."""
    matrix = _household_cell_matrix(frame, ("age_group", "is_female"))
    keys = fit[["age_group", "is_female"]].astype(str).agg("|".join, axis=1)
    targets = fit.set_index(keys)["target"].reindex(matrix.columns).to_numpy()
    return matrix.to_numpy(dtype=float), targets


def _ladder(frame: Frame, projection: DemographicProjection, **options):
    return static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2026,),
        demographics=projection,
        method=RAKING,
        max_weight_ratio=None,
        ratio_bounds=BOUNDS_LADDER,
        **options,
    ).year(2026)


def test_the_mean_form_rakes_with_household_size_as_the_distance_scale() -> None:
    frame, projection = _banded()
    common = {
        "base_year": BASE_YEAR,
        "years": (2026,),
        "demographics": projection,
        "method": RAKING,
        "max_weight_ratio": 3.0,
    }
    mean = static_aging(frame, distance_form=MEAN_FORM, **common).year(2026)
    count = static_aging(frame, **common).year(2026)
    counts, targets = _banded_targets(frame, mean.demographic_fit)
    base = frame.weights_for("household").values
    members = np.bincount(
        frame.person["person_household_id"].to_numpy(), minlength=base.size
    ).astype(float)
    expected = bounded_raking(counts, targets, base, upper=3.0, distance_scale=members)
    np.testing.assert_allclose(mean.weights.values, expected.weights, rtol=1e-9)
    assert mean.calibration.options["distance_form"] == MEAN_FORM
    assert count.calibration.options["distance_form"] == COUNT_FORM
    assert not np.allclose(mean.weights.values, count.weights.values)


def test_the_ladder_keeps_an_unbounded_solve_inside_the_box() -> None:
    """Under the mean form, cells that all grow by g give every household
    ratio g, which lies inside the box."""
    frame, _ = _banded()
    year = _ladder(frame, _banded_projection(frame, 1.05), distance_form=MEAN_FORM)
    base = frame.weights_for("household").values
    np.testing.assert_allclose(year.weights.values / base, 1.05**2, rtol=1e-8)
    bounds = year.bounds
    assert (bounds.rung, bounds.bounds) == (2, "unbounded")
    assert (bounds.lower, bounds.upper) == (0.0, np.inf)
    assert bounds.growth_range == pytest.approx((1.1025, 1.1025))
    assert bounds.box == pytest.approx((0.8 * 1.1025, 1.25 * 1.1025))
    assert bounds.pooled == ()
    assert bounds.attempts == (
        {
            "pooling_step": 0,
            "bounds": "unbounded",
            "lower": 0.0,
            "upper": None,
            "outcome": "kept",
        },
    )
    receipt = json.loads(json.dumps(bounds.to_dict()))
    assert receipt["rung"] == 2
    assert receipt["upper"] is None


def test_the_ladder_box_is_clamped_to_contain_ratio_one() -> None:
    frame, _ = _banded()
    year = _ladder(frame, _banded_projection(frame, 0.85), distance_form=MEAN_FORM)
    # 0.85 ** 2 = 0.7225, and 1.25 * 0.7225 < 1: the box's top is raised to 1.
    assert year.bounds.box == pytest.approx((0.8 * 0.7225, 1.0))
    assert year.bounds.rung == 2


def _unbounded_max_ratio(frame: Frame, projection: DemographicProjection) -> float:
    fit = _ladder(frame, projection).demographic_fit
    counts, targets = _banded_targets(frame, fit)
    base = frame.weights_for("household").values
    return float((bounded_raking(counts, targets, base).weights / base).max())


def test_the_ladder_solves_within_the_box_when_the_unbounded_solve_leaves_it(
    monkeypatch,
) -> None:
    frame, projection = _banded()
    # The 65-and-over cells grow 21 percent by 2026; the existing fixture
    # meets every cell within [0.8, 1.5], so a box with that top is feasible.
    assert _unbounded_max_ratio(frame, projection) > 1.5
    monkeypatch.setattr(
        _static_aging_module(), "LADDER_BOX_MULTIPLIERS", (0.8, 1.5 / 1.21)
    )
    year = _ladder(frame, projection)
    bounds = year.bounds
    assert (bounds.rung, bounds.bounds) == (3, "box")
    assert bounds.growth_range == pytest.approx((1.0, 1.21))
    assert (bounds.lower, bounds.upper) == pytest.approx((0.8, 1.5))
    assert [attempt["bounds"] for attempt in bounds.attempts] == ["unbounded", "box"]
    assert "leave the box" in bounds.attempts[0]["outcome"]
    counts, targets = _banded_targets(frame, year.demographic_fit)
    base = frame.weights_for("household").values
    expected = bounded_raking(
        counts, targets, base, lower=bounds.lower, upper=bounds.upper
    )
    np.testing.assert_allclose(year.weights.values, expected.weights, rtol=1e-9)


def test_the_ladder_widens_the_box_when_the_box_cannot_meet_the_cells(
    monkeypatch,
) -> None:
    frame, projection = _banded()
    # A box topping out at 1.2 cannot meet cells that need an average 1.21.
    monkeypatch.setattr(
        _static_aging_module(), "LADDER_BOX_MULTIPLIERS", (0.8, 1.2 / 1.21)
    )
    year = _ladder(frame, projection)
    bounds = year.bounds
    assert (bounds.rung, bounds.bounds) == (4, "wide")
    assert (bounds.lower, bounds.upper) == (1 / 3, 3.0)
    outcomes = [attempt["outcome"] for attempt in bounds.attempts]
    assert outcomes[1].startswith("RakingInfeasibleError")
    assert outcomes[2] == "kept"
    counts, targets = _banded_targets(frame, year.demographic_fit)
    base = frame.weights_for("household").values
    expected = bounded_raking(counts, targets, base, lower=1 / 3, upper=3.0)
    np.testing.assert_allclose(year.weights.values, expected.weights, rtol=1e-9)


def _infeasible_bounds(monkeypatch) -> None:
    module = _static_aging_module()
    monkeypatch.setattr(module, "LADDER_BOX_MULTIPLIERS", (0.8, 1.2 / 1.21))
    monkeypatch.setattr(module, "LADDER_WIDE_BOUNDS", (0.8, 1.2))


def test_the_ladder_pools_cells_in_the_declared_order(monkeypatch) -> None:
    frame, projection = _banded()
    _infeasible_bounds(monkeypatch)
    pooling = CellPooling("age_group", ((0, 18), (35, 50, 65, 75)))
    year = _ladder(frame, projection, pooling=pooling)
    bounds = year.bounds
    assert bounds.rung == 5
    assert bounds.pooled == (
        "age_group=0..18,is_female=False",
        "age_group=0..18,is_female=True",
        "age_group=35..75,is_female=False",
        "age_group=35..75,is_female=True",
    )
    steps = [attempt["pooling_step"] for attempt in bounds.attempts]
    assert steps[0] == 0 and steps[-1] == 2 and steps == sorted(steps)
    assert bounds.attempts[-1]["outcome"] == "kept"
    base = frame.weights_for("household").values
    ratio = year.weights.values / base
    assert ratio.min() >= bounds.lower * (1 - 1e-12)
    assert ratio.max() <= bounds.upper * (1 + 1e-12)
    # The pooled cells are met; the single cells inside them are not targeted.
    fit = year.demographic_fit
    for female in (False, True):
        for groups in ((0, 18), (35, 50, 65, 75)):
            rows = fit[fit["is_female"].eq(female) & fit["age_group"].isin(groups)]
            assert rows["achieved"].sum() == pytest.approx(
                rows["target"].sum(), rel=1e-9
            )
    assert year.person_distance.kl_distance >= year.person_distance.kl_lower_bound


def test_the_ladder_fails_the_year_after_the_last_rung(monkeypatch) -> None:
    frame, projection = _banded()
    _infeasible_bounds(monkeypatch)
    with pytest.raises(RakingInfeasibleError, match=r"(?s)rung 6.*step 0 box"):
        _ladder(frame, projection)


def _rake_failing_with(monkeypatch, errors: dict) -> None:
    """Make each ladder rung's solve raise ``errors[rung]`` (by its bounds:
    unbounded, the wide envelope, or else the box), or solve as usual when
    the rung is not listed."""
    module = _static_aging_module()
    real = module._rake

    def rake(frame, targets, columns, **options):
        lower, upper = options["lower"], options["upper"]
        if math.isinf(upper):
            name = "unbounded"
        elif (lower, upper) == module.LADDER_WIDE_BOUNDS:
            name = "wide"
        else:
            name = "box"
        if name in errors:
            raise errors[name](f"{name}: a stand-in failure")
        return real(frame, targets, columns, **options)

    monkeypatch.setattr(module, "_rake", rake)


@pytest.mark.parametrize(
    "errors, expected",
    [
        # No rung proves anything: the cells are not proven infeasible.
        (
            {
                "unbounded": RakingConvergenceError,
                "box": RakingConvergenceError,
                "wide": RakingConvergenceError,
            },
            RakingConvergenceError,
        ),
        # The box is proven infeasible, but the wide rung, which contains
        # it, failed numerically: wider bounds were not ruled out.
        (
            {
                "unbounded": RakingError,
                "box": RakingInfeasibleError,
                "wide": RakingError,
            },
            RakingConvergenceError,
        ),
        # The widest rung is proven infeasible, so the box is too.
        (
            {
                "unbounded": RakingConvergenceError,
                "box": RakingConvergenceError,
                "wide": RakingInfeasibleError,
            },
            RakingInfeasibleError,
        ),
        # The unbounded solve is proven infeasible: no bounds can help.
        ({"unbounded": RakingInfeasibleError}, RakingInfeasibleError),
    ],
)
def test_the_ladder_calls_a_failed_year_infeasible_only_on_a_proof(
    monkeypatch, errors, expected
) -> None:
    """r3 of microcosm#1950, finding 1: rung 6 raised
    ``RakingInfeasibleError`` whatever its attempts' errors were, a stalled
    or numerically failed solve included. It is now infeasible only when the
    last pooling step's unbounded solve or widest rung was proven so, and
    ``RakingConvergenceError`` otherwise. The default bounds give the
    fixture a wide rung, so each step tries three rungs, unless the
    unbounded solve is proven infeasible."""
    frame, projection = _banded()
    _rake_failing_with(monkeypatch, errors)
    with pytest.raises(expected, match=r"rung 6") as caught:
        _ladder(frame, projection)
    assert type(caught.value) is expected
    message = str(caught.value)
    if expected is RakingInfeasibleError:
        assert "was proven infeasible" in message
    else:
        assert "not proven infeasible" in message
    tried = re.findall(r"step 0 (\w+): ", message)
    assert tried == list(errors)


def test_a_numerical_failure_at_the_unbounded_rung_skips_no_bounded_rung(
    monkeypatch,
) -> None:
    """Only a proof of infeasibility skips a step's bounded rungs. An
    unbounded solve that failed numerically (raking's plain ``RakingError``,
    as when float64 rounding moves a returned weight outside its bounds)
    proves nothing, so the box is tried and kept at rung 3, without
    pooling."""
    frame, projection = _banded()
    _rake_failing_with(monkeypatch, {"unbounded": RakingError})
    year = _ladder(frame, projection, pooling=_LADDER_POOLING)
    bounds = year.bounds
    assert (bounds.rung, bounds.bounds) == (3, "box")
    assert [attempt["bounds"] for attempt in bounds.attempts] == ["unbounded", "box"]
    assert bounds.attempts[0]["outcome"].startswith("RakingError: ")
    assert bounds.pooled == ()


_LADDER_POOLING = CellPooling("age_group", ((0, 18), (35, 50, 65, 75)))


def _record_pooling_steps(monkeypatch) -> list[tuple[int, int]]:
    """Record each pooling step static aging builds, as ``(step, released)``.

    ``released`` counts the pooled arrays of the same year's earlier steps,
    every one of which must be unreachable by the time the step is built.
    Step 0 starts a year: the previous year's kept step's pooled counts stay
    reachable through its result, whose targets measure them (its masks do
    not; see the next year's test below). Every array a step targets must be
    read-only, since
    steps and years share the unpooled cells' arrays.
    """
    module = _static_aging_module()
    original = module._pooled_cells
    built: list[tuple[int, int]] = []
    earlier: list[weakref.ref] = []

    def recording(cells, columns, pooling, level, *args):
        if level == 0:
            earlier.clear()
        gc.collect()
        live = [ref for ref in earlier if ref() is not None]
        assert not live, (
            f"pooling step {level} was built while {len(live)} pooled arrays "
            "of an earlier, failed step were still reachable"
        )
        built.append((level, len(earlier)))
        result = original(cells, columns, pooling, level, *args)
        assert not any(a.flags.writeable for a in (*result.counts, *result.masks))
        for members, counts, mask in zip(
            result.members, result.counts, result.masks, strict=True
        ):
            if len(members) > 1:
                earlier.extend((weakref.ref(counts), weakref.ref(mask)))
        return result

    monkeypatch.setattr(module, "_pooled_cells", recording)
    return built


def test_a_year_kept_at_rung_2_builds_no_pooled_step(monkeypatch) -> None:
    """The ladder builds a pooling step only after every rung of the step
    before it fails, so a year kept at rung 2 builds step 0 alone."""
    frame, _ = _banded()
    built = _record_pooling_steps(monkeypatch)
    result = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025, 2026),
        demographics=_banded_projection(frame, 1.05),
        method=RAKING,
        max_weight_ratio=None,
        ratio_bounds=BOUNDS_LADDER,
        distance_form=MEAN_FORM,
        pooling=_LADDER_POOLING,
    )
    assert [result.year(year).bounds.rung for year in (2025, 2026)] == [2, 2]
    assert built == [(0, 0), (0, 0)]


def test_the_ladder_builds_each_pooling_step_after_releasing_the_last(
    monkeypatch,
) -> None:
    """Step 1 pools ages 0 and 18 for each sex (two cells, four arrays);
    both rungs fail there, and its arrays are gone before step 2 is built."""
    frame, projection = _banded()
    _infeasible_bounds(monkeypatch)
    built = _record_pooling_steps(monkeypatch)
    year = _ladder(frame, projection, pooling=_LADDER_POOLING)
    assert year.bounds.rung == 5
    assert year.bounds.attempts[-1]["pooling_step"] == 2
    assert built == [(0, 0), (1, 0), (2, 4)]


def test_a_years_kept_pooled_step_is_released_before_the_next_years_ladder(
    monkeypatch,
) -> None:
    """Both years keep pooling step 2 (2025 takes 2026's counts, so each
    needs the pooled cells). Once 2025 is recorded, static aging drops its
    own references to the kept step, so its pooled person masks are
    unreachable when 2026's ladder builds step 0. Before, the loop's
    ``kept`` held 2025's kept step through 2026's ladder. The pooled count
    vectors stay reachable through 2025's result, whose targets measure
    them, so only the masks are counted."""
    frame, projection = _banded()
    _infeasible_bounds(monkeypatch)
    counts = projection.counts
    late = counts[counts["year"] == 2026]
    both_late = DemographicProjection(
        counts=pd.concat(
            [counts[counts["year"] == BASE_YEAR], late.assign(year=2025), late]
        ),
        cells=projection.cells,
        source=projection.source,
    )
    module = _static_aging_module()
    original = module._pooled_cells
    masks_by_year: list[list[weakref.ref]] = []
    live_at_next_year: list[int] = []

    def recording(cells, columns, pooling, level, *args):
        if level == 0:
            if masks_by_year:
                gc.collect()
                live = [ref for ref in masks_by_year[-1] if ref() is not None]
                live_at_next_year.append(len(live))
            masks_by_year.append([])
        result = original(cells, columns, pooling, level, *args)
        for members, mask in zip(result.members, result.masks, strict=True):
            if len(members) > 1:
                masks_by_year[-1].append(weakref.ref(mask))
        return result

    monkeypatch.setattr(module, "_pooled_cells", recording)
    result = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025, 2026),
        demographics=both_late,
        method=RAKING,
        max_weight_ratio=None,
        ratio_bounds=BOUNDS_LADDER,
        pooling=_LADDER_POOLING,
    )
    for year in (2025, 2026):
        bounds = result.year(year).bounds
        assert (bounds.rung, bounds.attempts[-1]["pooling_step"]) == (5, 2)
    # 2025 pooled 2 cells at step 1 and 4 at step 2 (the kept step); none of
    # their masks was reachable when 2026 began.
    assert [len(masks) for masks in masks_by_year] == [6, 6]
    assert live_at_next_year == [0]


def test_pooling_steps_share_the_unpooled_cells_arrays() -> None:
    """An unpooled cell keeps the caller's own arrays at every step; only a
    pooled cell gets new ones, read-only, holding its members' sum and union."""
    module = _static_aging_module()
    columns = ("age_group", "is_female")
    cells = pd.DataFrame(
        {"age_group": [0, 0, 18, 18, 35, 35], "is_female": [False, True] * 3}
    )
    rng = np.random.default_rng(3)
    masks = [rng.random(20) < 0.4 for _ in range(6)]
    counts = [rng.integers(0, 3, size=8).astype(float) for _ in range(6)]
    labels = [f"cell{index}" for index in range(6)]
    pooling = CellPooling("age_group", ((0, 18),))
    step0 = module._pooled_cells(cells, columns, pooling, 0, masks, counts, labels)
    assert step0.labels == tuple(labels)
    assert step0.pooled == ()
    assert all(a is b for a, b in zip(step0.counts, counts, strict=True))
    assert all(a is b for a, b in zip(step0.masks, masks, strict=True))
    step1 = module._pooled_cells(cells, columns, pooling, 1, masks, counts, labels)
    assert step1.members == ((0, 2), (1, 3), (4,), (5,))
    assert step1.labels == (
        "age_group=0..18,is_female=False",
        "age_group=0..18,is_female=True",
        "cell4",
        "cell5",
    )
    assert step1.counts[2] is counts[4] and step1.masks[2] is masks[4]
    assert step1.counts[3] is counts[5] and step1.masks[3] is masks[5]
    for index, (first, second) in enumerate(((0, 2), (1, 3))):
        np.testing.assert_array_equal(
            step1.counts[index], counts[first] + counts[second]
        )
        np.testing.assert_array_equal(step1.masks[index], masks[first] | masks[second])
        assert not step1.counts[index].flags.writeable
        assert not step1.masks[index].flags.writeable


def test_person_distance_sits_on_or_above_the_person_level_bounds(raked) -> None:
    """With every person in one cell, person-level weights meet the cells
    by moving each cell's persons by its growth g, so the exact minima are
    sum(B g log g - B g + B) and sum(B (g - 1) ** 2) over the base total.
    The bounds sit at or just below them."""
    frame, _, result = raked
    person_base = frame.resolve_weights("person").values
    total = person_base.sum()
    for year in result.years:
        fit = year.demographic_fit
        base = fit["base"].to_numpy()
        growth = fit["target"].to_numpy() / base
        kl_bound = float((base * (growth * np.log(growth) - growth + 1)).sum()) / total
        chi_bound = float((base * (growth - 1) ** 2).sum()) / total
        distance = year.person_distance
        assert distance.kl_lower_bound <= kl_bound
        assert distance.chi_square_lower_bound <= chi_bound
        assert distance.kl_lower_bound == pytest.approx(kl_bound, rel=1e-6)
        assert distance.chi_square_lower_bound == pytest.approx(chi_bound, rel=1e-6)
        weights = result.frame_for(frame, year.year).resolve_weights("person").values
        assert distance.kl_distance == pytest.approx(
            kl_distance(weights, person_base), rel=1e-12, abs=_KL_ROUNDING
        )
        assert distance.chi_square_distance == pytest.approx(
            chi_square_distance(weights, person_base), rel=1e-12
        )
        assert distance.kl_distance >= distance.kl_lower_bound
        assert distance.chi_square_distance >= distance.chi_square_lower_bound
        # The bounds use the year's margin tolerance (raking's default here).
        assert distance.bound_tolerance == 1e-9
        assert distance.to_dict() == {
            "kl_distance": distance.kl_distance,
            "chi_square_distance": distance.chi_square_distance,
            "kl_lower_bound": distance.kl_lower_bound,
            "chi_square_lower_bound": distance.chi_square_lower_bound,
            "bound_tolerance": 1e-9,
            "unavailable_bounds": {},
            "unavailable_distances": {},
        }
        json.dumps(distance.to_dict())


def test_adam_years_report_person_distance_and_no_rung(aged) -> None:
    _, result = aged
    year = result.year(2025)
    assert year.bounds is None
    assert year.person_distance.chi_square_lower_bound is not None
    assert year.person_distance.chi_square_distance > 0.0
    # Adam takes no margin tolerance: its bounds use raking's default.
    assert year.person_distance.bound_tolerance == 1e-9


def test_an_adam_year_with_a_zero_target_has_no_kl_bound() -> None:
    frame = _frame(n_households=60, seed=11)
    projection = _projection(frame)
    counts = projection.counts.copy()
    cell = (counts["age"] == AGE_TOP) & counts["is_female"] & (counts["year"] == 2025)
    assert cell.sum() == 1
    counts.loc[cell, "count"] = 0.0
    zeroed = DemographicProjection(counts=counts, cells=projection.cells)

    result = static_aging(
        frame, base_year=BASE_YEAR, years=(2025,), demographics=zeroed, epochs=50
    )

    # Linear calibration can meet a zero target, so the chi-square bound stays.
    distance = result.year(2025).person_distance
    assert distance.kl_lower_bound is None
    assert distance.chi_square_lower_bound is not None
    assert set(distance.unavailable_bounds) == {"kl_lower_bound"}
    reason = distance.unavailable_bounds["kl_lower_bound"]
    assert "target is zero" in reason
    # Sol r3 finding 7: the reason is the diagnostic solver's, not KL's. The
    # KL distance itself is finite at a zero target: a base weight of 1
    # moved to 0 meets a target of 0 at a KL of 1.
    assert "requires strictly positive targets" in reason
    assert "always positive" not in reason
    assert weight_shift(np.ones(1), np.zeros(1)).kl_distance == 1.0


def _year_problem(masks: list[np.ndarray], targets: np.ndarray, household: np.ndarray):
    """A ``_YearProblem`` over ``masks``, built without static_aging's code."""
    module = _static_aging_module()
    counts = []
    for mask in masks:
        column = np.zeros(int(household.max()) + 1)
        np.add.at(column, household, mask.astype(float))
        counts.append(column)
    return module._YearProblem(
        targets=[
            Target(
                name=f"population[{index}]",
                entity="household",
                measure=module._constant_measure(column),
                value=float(value),
            )
            for index, (column, value) in enumerate(zip(counts, targets, strict=True))
        ],
        columns=counts,
        person_masks=masks,
        pooled=(),
        level=0,
    )


@pytest.mark.parametrize("shift", [0.0, 1e-9, 1e-6, -1e-6])
def test_one_person_cell_bounds_stay_at_or_below_the_exact_minima(
    monkeypatch, shift
) -> None:
    """One person with base weight 1 in a cell targeted at 2. The exact
    minima are 2 log 2 - 1 (KL) and 1 (chi-square). The bounds stay at or
    below them when the KL multiplier stops short of the optimum or passes
    it. A bound read off the primal distance would exceed the minimum at
    any positive shift: the weight would land above 2."""
    module = _static_aging_module()
    problem = _year_problem([np.ones(1, dtype=bool)], np.array([2.0]), np.zeros(1, int))
    solve = module.bounded_raking

    def stopped_off_the_optimum(matrix, targets, base, **options):
        result = solve(matrix, targets, base, **options)
        multipliers = result.multipliers + shift
        weights = base * np.exp(matrix @ multipliers)
        return dataclasses.replace(result, multipliers=multipliers, weights=weights)

    monkeypatch.setattr(module, "bounded_raking", stopped_off_the_optimum)
    distance = module._person_distance(
        problem, np.ones(1), np.full(1, 2.0), tolerance=1e-9, year=2025
    )
    kl_minimum = 2.0 * np.log(2.0) - 1.0
    assert distance.kl_lower_bound <= kl_minimum
    assert distance.chi_square_lower_bound <= 1.0
    assert distance.kl_lower_bound == pytest.approx(kl_minimum, abs=1e-8)
    assert distance.chi_square_lower_bound == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("factor", [1.0 + 1e-9, 1.0 - 1e-9])
def test_one_person_cell_chi_square_bound_survives_an_inexact_linear_solve(
    monkeypatch, factor
) -> None:
    """The same cell, with the linear-calibration solve off by ``factor``.

    ``mu = 1`` solves the normal equations; ``mu (1 + 1e-9)`` still passes
    their check (relative 1e-8). The chi-square minimum is 1, and
    ``mu' G mu``, the bound read off the solution, would be ``1 + 2e-9`` at
    ``1 + 1e-9``: above it. The dual value stays below it at either side.
    """
    module = _static_aging_module()
    problem = _year_problem([np.ones(1, dtype=bool)], np.array([2.0]), np.zeros(1, int))
    solve = np.linalg.lstsq

    def inexact(a, b, rcond=None):
        solution, *rest = solve(a, b, rcond=rcond)
        return (solution * factor, *rest)

    monkeypatch.setattr(np.linalg, "lstsq", inexact)
    distance = module._person_distance(
        problem, np.ones(1), np.full(1, 2.0), tolerance=1e-9, year=2025
    )
    assert distance.chi_square_lower_bound is not None
    assert distance.chi_square_lower_bound <= 1.0
    assert distance.chi_square_lower_bound == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("tolerance", [1e-9, 0.0])
@pytest.mark.parametrize(
    "base, target",
    [
        # Subnormal: unscaled, nu' t and d' G*(s) rounded to whole multiples
        # of 2 ** -1074 and the relative allowance underflowed to 0, so the
        # chi-square bound came out 2, above the minimum 16 / 9.
        (3 * 2.0**-1074, 7 * 2.0**-1074),
        # Near overflow: unscaled, |nu|' t = 2e308 overflowed and the bound
        # raised, refusing a year that had met its cells.
        (5e307, 1e308),
    ],
)
def test_one_person_cell_bounds_hold_at_the_ends_of_float64(
    monkeypatch, base, target, tolerance
) -> None:
    """r1 verifier on microcosm#1950's dual bounds: one person, scaled to
    float64's ends. Rescaled by a power of two, the bounds come out as at
    any other scale: at or below the exact minima ``g log g - g + 1`` and
    ``(g - 1) ** 2``, ``g = target / base``, and within 1e-6 of them.

    The KL multiplier is set to ``log g``: raking itself, on a subnormal
    base, can resolve its estimate only to whole multiples of ``2 ** -1074``,
    and this test is about the bound computed from a multiplier.
    """
    module = _static_aging_module()
    growth = Fraction(target) / Fraction(base)
    multiplier = np.array([math.log(growth)])
    monkeypatch.setattr(
        module,
        "bounded_raking",
        lambda *args, **options: types.SimpleNamespace(multipliers=multiplier),
    )
    problem = _year_problem(
        [np.ones(1, dtype=bool)], np.array([target]), np.zeros(1, int)
    )
    base_weights = np.array([base])
    distance = module._person_distance(
        problem, base_weights, base_weights, tolerance=tolerance, year=2025
    )
    chi_minimum = (growth - 1) ** 2
    kl_minimum = float(growth) * math.log(growth) - float(growth) + 1.0
    assert distance.unavailable_bounds == {}
    assert distance.chi_square_lower_bound <= chi_minimum
    assert distance.chi_square_lower_bound == pytest.approx(
        float(chi_minimum), rel=1e-6
    )
    assert distance.kl_lower_bound <= kl_minimum
    assert distance.kl_lower_bound == pytest.approx(kl_minimum, rel=1e-6)
    # r2 review finding 3: the year's own distances, with the person weighted
    # to the target, are the exact minima too, not the 0 or inf the unscaled
    # squares gave, and they sit on or above the bounds.
    year_weights = np.array([target])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moved = module._person_distance(
            problem, base_weights, year_weights, tolerance=tolerance, year=2025
        )
        shift = weight_shift(base_weights, year_weights)
    assert moved.unavailable_distances == {}
    assert moved.chi_square_distance == pytest.approx(float(chi_minimum), rel=1e-12)
    assert moved.kl_distance == pytest.approx(kl_minimum, rel=1e-12)
    assert moved.chi_square_distance >= moved.chi_square_lower_bound
    assert moved.kl_distance >= moved.kl_lower_bound
    assert shift.chi_square_distance == moved.chi_square_distance
    assert shift.kl_distance == moved.kl_distance
    assert shift.effective_sample_size == 1.0
    assert shift.base_effective_sample_size == 1.0
    assert shift.effective_sample_size_ratio == 1.0
    assert shift.unavailable == {}


def _random_person_problem(seed: int, *, overlapping: bool):
    """A small seeded person-level problem and its households.

    Persons sit in households of one to three. The cells partition persons by
    ``group`` (three values), so the exact minima have a closed form, or,
    when ``overlapping``, are one-way margins by ``group`` and by ``sex``,
    which overlap and have none. One single-person household for each group
    and sex keeps every margin set feasible for household weights.
    """
    rng = np.random.default_rng(seed)
    sizes = np.concatenate([np.ones(6, dtype=int), rng.integers(1, 4, size=14)])
    household = np.repeat(np.arange(sizes.size), sizes)
    group = rng.integers(0, 3, size=household.size)
    sex = rng.integers(0, 2, size=household.size)
    group[:6], sex[:6] = np.repeat(np.arange(3), 2), np.tile(np.arange(2), 3)
    household_base = rng.uniform(0.5, 2.0, size=sizes.size)
    base = household_base[household]
    projected = base * rng.uniform(0.8, 1.4, size=(3, 2))[group, sex]
    masks = [group == g for g in range(3)]
    if overlapping:
        masks += [sex == s for s in range(2)]
    targets = np.array([projected[mask].sum() for mask in masks])
    minima = None
    if not overlapping:
        cell_base = np.array([base[mask].sum() for mask in masks])
        growth = targets / cell_base
        minima = (
            float((cell_base * (growth * np.log(growth) - growth + 1)).sum())
            / base.sum(),
            float((cell_base * (growth - 1) ** 2).sum()) / base.sum(),
        )
    person_matrix = np.column_stack(masks).astype(float)
    household_matrix = np.zeros((sizes.size, len(masks)))
    np.add.at(household_matrix, household, person_matrix)
    problem = _year_problem(masks, targets, household)
    return problem, targets, base, household, person_matrix, household_matrix, minima


@pytest.mark.parametrize("tolerance", [1e-9, 1e-3])
@pytest.mark.parametrize("overlapping", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_person_bounds_sit_at_or_below_every_weighting_that_meets_the_cells(
    seed, overlapping, tolerance
) -> None:
    """Raking at the person level and at the household level returns weights
    that meet each cell only to the tolerance. The bounds sit at or below
    both distances and at or below the exact minima, and so does the dual at
    any multipliers (weak duality)."""
    module = _static_aging_module()
    problem, targets, base, household, persons, households, minima = (
        _random_person_problem(seed, overlapping=overlapping)
    )
    household_base = np.zeros(households.shape[0])
    household_base[household] = base
    solutions = [
        bounded_raking(persons, targets, base, tolerance=tolerance).weights,
        bounded_raking(
            households, targets, household_base, tolerance=tolerance
        ).weights[household],
    ]
    kl_floor = min(kl_distance(weights, base) for weights in solutions)
    chi_floor = min(chi_square_distance(weights, base) for weights in solutions)
    if minima is not None:
        kl_floor, chi_floor = min(kl_floor, minima[0]), min(chi_floor, minima[1])

    distance = module._person_distance(
        problem, base, solutions[1], tolerance=tolerance, year=2025
    )
    assert 0.0 < distance.kl_lower_bound <= kl_floor
    assert 0.0 < distance.chi_square_lower_bound <= chi_floor
    if minima is not None and tolerance == 1e-9:
        assert distance.kl_lower_bound == pytest.approx(minima[0], abs=1e-8)
        assert distance.chi_square_lower_bound == pytest.approx(minima[1], abs=1e-8)

    matrix = sparse.csr_matrix(persons)
    rng = np.random.default_rng(100 + seed)
    for _ in range(5):
        nu = rng.normal(scale=0.5, size=targets.size)
        for kind, floor in ((module._KL, kl_floor), (module._CHI_SQUARE, chi_floor)):
            bound = module._dual_bound(
                matrix,
                nu,
                targets,
                base,
                distance=kind,
                tolerance=tolerance,
            )
            assert 0.0 <= bound <= floor


def _one_person_households(growth: np.ndarray) -> tuple[Frame, DemographicProjection]:
    """400 one-person households in eight age-sex cells, each cell's
    projected count its base count times ``growth``, in cell order."""
    rng = np.random.default_rng(3)
    n = 400
    person = pd.DataFrame(
        {
            "person_id": np.arange(n),
            "person_household_id": np.arange(n),
            "age": rng.integers(0, 4, size=n),
            "is_female": rng.random(n) < 0.5,
        }
    )
    weights = rng.uniform(500, 1_500, size=n)
    frame = Frame(
        {"person": person, "household": pd.DataFrame({"household_id": np.arange(n)})},
        SCHEMA,
        {"household": Weights(values=weights, kind=WeightKind.CALIBRATED)},
    )
    cells = (
        person.assign(w=weights)
        .groupby(["age", "is_female"], as_index=False)["w"]
        .sum()
        .rename(columns={"w": "count"})
    )
    assert len(cells) == growth.size
    projected = cells.assign(count=cells["count"] * growth)
    projection = DemographicProjection(
        counts=pd.concat([cells.assign(year=BASE_YEAR), projected.assign(year=2025)]),
        cells=("age", "is_female"),
        source="synthetic",
    )
    return frame, projection


#: Cell growth for the loosely raked year: five cells shrink, three grow.
LOOSE_GROWTH = np.linspace(0.4, 1.3, 8)


def test_a_loosely_raked_years_distance_sits_at_or_above_its_bounds() -> None:
    """With one-person households, raking moves each person alone, so a year
    raked to a loose margin tolerance sits on the person-level optimum up to
    that tolerance, on either side. The bounds allow for the tolerance, so
    the year's distances never fall below them.

    Newton's steps on ``d exp(lambda)`` overshoot, so a stopped year's
    weights sit above each cell's target: past the optimum for a growing
    cell, short of it for a shrinking one. The cell whose first step
    overshoots most (by ``g - 1 - log g`` in logs) lags most; here that is
    the shrinking cell at growth 0.4, so the year's distances sit below the
    exact optimum at tolerances 1e-2 to 1e-4, and bounds read off the
    optimum, as they were before the dual bounds, sit above them. With
    growth 1.3 to 1.9, or 0.5 to 1.9 (where the 1.9 cell lags most), the
    year sits above the optimum and such bounds passed.
    """
    frame, projection = _one_person_households(LOOSE_GROWTH)
    for tolerance in (1e-2, 1e-3, 1e-4, 1e-9):
        year = static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            method=RAKING,
            max_weight_ratio=None,
            margin_tolerance=tolerance,
        ).year(2025)
        distance = year.person_distance
        assert distance.bound_tolerance == tolerance
        assert distance.kl_distance >= distance.kl_lower_bound > 0.0
        assert distance.chi_square_distance >= distance.chi_square_lower_bound > 0.0


def test_a_non_finite_person_bound_is_unavailable_not_an_error(monkeypatch) -> None:
    """A bound is a receipt field: it never refuses a year that met its cells.

    A KL multiplier of 800 overflows ``exp``, so the KL dual value is not
    finite. The bound is ``None``, the receipt says why and names the year,
    and the chi-square bound is unaffected.
    """
    module = _static_aging_module()
    assert (
        module._dual_bound(
            sparse.csr_matrix(np.ones((1, 1))),
            np.array([800.0]),
            np.array([2.0]),
            np.ones(1),
            distance=module._KL,
            tolerance=1e-9,
        )
        is None
    )
    monkeypatch.setattr(
        module,
        "bounded_raking",
        lambda *args, **options: types.SimpleNamespace(multipliers=np.array([800.0])),
    )
    problem = _year_problem([np.ones(1, dtype=bool)], np.array([2.0]), np.zeros(1, int))
    distance = module._person_distance(
        problem, np.ones(1), np.full(1, 2.0), tolerance=1e-9, year=2031
    )
    assert distance.kl_lower_bound is None
    assert distance.chi_square_lower_bound == pytest.approx(1.0, abs=1e-8)
    assert set(distance.unavailable_bounds) == {"kl_lower_bound"}
    assert distance.unavailable_bounds["kl_lower_bound"].startswith(
        "2031: the bound is not finite"
    )
    record = json.loads(json.dumps(distance.to_dict()))
    assert record["kl_lower_bound"] is None
    assert record["unavailable_bounds"] == dict(distance.unavailable_bounds)


@pytest.mark.parametrize("kind", ["kl", "chi_square"])
def test_a_target_the_bounds_rescaling_overflows_leaves_the_bound_unavailable(
    kind,
) -> None:
    """r2 verifier: the bounds rescale base weights and targets by ``2 **
    -E``, ``E`` the exponent of ``sum(d)``. A target ``1e308`` over a base of
    ``1e-10`` (``2 ** 33`` times it) overflows that rescale. The ldexp ran
    outside the overflow guard, so it warned and the bound was computed from
    an infinite target; it is now ``None``, with no warning."""
    module = _static_aging_module()
    distance = {"kl": module._KL, "chi_square": module._CHI_SQUARE}[kind]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for multiplier in (0.0, 1.0, -1.0):
            bound = module._dual_bound(
                sparse.csr_matrix(np.ones((1, 1))),
                np.array([multiplier]),
                np.array([1e308]),
                np.array([1e-10]),
                distance=distance,
                tolerance=1e-9,
            )
            assert bound is None


def test_a_target_the_bounds_rescaling_overflows_is_recorded_for_the_year(
    monkeypatch,
) -> None:
    """The same target through the year's receipt: the KL bound is ``None``
    and the reason names the year, with no warning raised."""
    module = _static_aging_module()
    monkeypatch.setattr(
        module,
        "bounded_raking",
        lambda *args, **options: types.SimpleNamespace(multipliers=np.array([0.0])),
    )
    problem = _year_problem(
        [np.ones(1, dtype=bool)], np.array([1e308]), np.zeros(1, int)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        distance = module._person_distance(
            problem, np.array([1e-10]), np.array([1e-10]), tolerance=1e-9, year=2031
        )
    assert distance.kl_lower_bound is None
    assert distance.unavailable_bounds["kl_lower_bound"].startswith(
        "2031: the bound is not finite"
    )
    assert distance.chi_square_lower_bound is None


def _fixed_kl_multipliers(monkeypatch, module, multipliers: list[float]) -> None:
    """Stands in for person-level raking, so a test reads the chi-square
    bound alone."""
    monkeypatch.setattr(
        module,
        "bounded_raking",
        lambda *args, **options: types.SimpleNamespace(
            multipliers=np.asarray(multipliers, dtype=np.float64)
        ),
    )


def _person_matrix(problem) -> sparse.csr_matrix:
    """The person-by-cell matrix, built as ``_person_distance`` builds it."""
    rows = np.concatenate([np.flatnonzero(mask) for mask in problem.person_masks])
    cols = np.concatenate(
        [
            np.full(int(mask.sum()), index, dtype=np.int64)
            for index, mask in enumerate(problem.person_masks)
        ]
    )
    return sparse.csr_matrix(
        (np.ones(rows.size), (rows, cols)),
        shape=(problem.person_masks[0].size, len(problem.person_masks)),
    )


def test_a_cell_the_linear_solve_truncates_keeps_its_chi_square_bound(
    monkeypatch,
) -> None:
    """r2 review finding 4: lstsq drops singular values below ``eps`` times
    the largest. Two persons in disjoint cells with base weights ``1e12`` and
    ``1e-6`` give the Gram matrix ``diag(1e12, 1e-6)``; targeted at ``1e12``
    and ``1e6``, the gap is ``(0, 1e6 - 1e-6)``, solved by ``(0, about
    1e12)``. lstsq returned ``(0, 0)``, so the receipt said no person-level
    weights met the cells, though the target weights meet them exactly. The
    bound now comes from the solve scaled to a unit diagonal: at or below the
    exact minimum and within 1e-6 of it."""
    module = _static_aging_module()
    base = np.array([1e12, 1e-6])
    targets = np.array([1e12, 1e6])
    problem = _year_problem(
        [np.array([True, False]), np.array([False, True])], targets, np.arange(2)
    )
    # The reproduction: lstsq's least-norm answer misses the normal equations.
    gram = np.diag(base)
    gap = targets - base
    plain, *_ = np.linalg.lstsq(gram, gap, rcond=None)
    assert abs(plain[1]) < 1.0
    assert not np.allclose(gram @ plain, gap, rtol=1e-8, atol=1e-8 * targets.max())
    _fixed_kl_multipliers(monkeypatch, module, [0.0, math.log(1e12)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        distance = module._person_distance(
            problem, base, targets, tolerance=1e-9, year=2025
        )
    d = [Fraction(x) for x in base]
    growth = Fraction(targets[1]) / d[1]
    minimum = float(d[1] * (growth - 1) ** 2 / (d[0] + d[1]))
    assert "chi_square_lower_bound" not in distance.unavailable_bounds
    assert distance.chi_square_lower_bound <= minimum
    assert distance.chi_square_lower_bound == pytest.approx(minimum, rel=1e-6)
    assert distance.chi_square_distance == pytest.approx(minimum, rel=1e-12)
    assert distance.chi_square_distance >= distance.chi_square_lower_bound


def test_a_gram_matrix_that_overflows_unscaled_keeps_its_chi_square_bound(
    monkeypatch,
) -> None:
    """r2 review finding 4: two persons with base weights ``1e308`` in one
    cell. Unscaled, the Gram matrix's one entry, ``2e308``, is infinite, and
    lstsq's LinAlgError escaped the receipt. Scaled first, the bounds are the
    exact minima for the weights ``5e307`` each, which meet the target
    ``1e308``: ``1 / 4`` (chi-square) and ``1 / 2 - log(2) / 2`` (KL). A
    solve on an infinite or NaN Gram matrix gives no multiplier and raises
    nothing."""
    module = _static_aging_module()
    base = np.array([1e308, 1e308])
    year_weights = base * 0.5
    problem = _year_problem(
        [np.ones(2, dtype=bool)], np.array([1e308]), np.zeros(2, int)
    )
    _fixed_kl_multipliers(monkeypatch, module, [-math.log(2.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        distance = module._person_distance(
            problem, base, year_weights, tolerance=1e-9, year=2025
        )
        shift = weight_shift(base, year_weights)
        for broken in (np.inf, np.nan):
            assert (
                module._chi_square_multipliers(
                    np.array([[broken]]), np.array([1.0]), atol=1e-8
                )
                == []
            )
    kl_minimum = 0.5 - math.log(2.0) / 2
    assert distance.unavailable_bounds == {}
    assert distance.unavailable_distances == {}
    assert distance.chi_square_lower_bound <= 0.25
    assert distance.chi_square_lower_bound == pytest.approx(0.25, rel=1e-6)
    assert distance.kl_lower_bound <= kl_minimum
    assert distance.kl_lower_bound == pytest.approx(kl_minimum, rel=1e-6)
    assert distance.chi_square_distance == pytest.approx(0.25, rel=1e-15, abs=0)
    assert distance.kl_distance == pytest.approx(kl_minimum, rel=1e-14, abs=0)
    assert shift.chi_square_distance == distance.chi_square_distance
    assert shift.effective_sample_size == pytest.approx(2.0, rel=1e-15, abs=0)
    assert shift.base_effective_sample_size == pytest.approx(2.0, rel=1e-15, abs=0)
    assert shift.unavailable == {}


@pytest.mark.parametrize("failure", ["raises", "nan"])
def test_a_linear_solve_that_fails_is_numerically_unavailable_not_infeasible(
    monkeypatch, failure
) -> None:
    """A solve that raises or returns no finite multiplier says nothing
    about the cells: the chi-square bound is ``None``, numerically
    unavailable, not proven infeasible, and the KL bound stands."""
    module = _static_aging_module()
    _fixed_kl_multipliers(monkeypatch, module, [math.log(2.0)])

    def broken(*args, **options):
        if failure == "raises":
            raise np.linalg.LinAlgError("SVD did not converge")
        return (np.array([np.nan]), np.zeros(0), 0, np.zeros(1))

    monkeypatch.setattr(np.linalg, "lstsq", broken)
    problem = _year_problem([np.ones(1, dtype=bool)], np.array([2.0]), np.zeros(1, int))
    distance = module._person_distance(
        problem, np.ones(1), np.full(1, 2.0), tolerance=1e-9, year=2031
    )
    assert distance.chi_square_lower_bound is None
    reason = distance.unavailable_bounds["chi_square_lower_bound"]
    assert reason.startswith("2031: numerically unavailable")
    assert "infeasible" not in reason
    assert set(distance.unavailable_bounds) == {"chi_square_lower_bound"}
    assert distance.kl_lower_bound == pytest.approx(2 * math.log(2.0) - 1, rel=1e-6)
    assert distance.chi_square_distance == 1.0


@pytest.mark.parametrize("year_weights", [[1.0, 0.0], [1.0, 2.0]])
def test_a_cell_only_zero_base_persons_hold_is_proven_infeasible(year_weights) -> None:
    """A cell with a positive target that only zero-base persons hold: any
    weights within ``tau < 1`` of it weight one of them, at an infinite
    distance, so the chi-square bound is ``None``, proven infeasible, and
    the reason names the cell. Weights that give such a person a positive
    weight are at an infinite distance themselves, withheld as ``None``."""
    module = _static_aging_module()
    problem = _year_problem(
        [np.array([True, False]), np.array([False, True])],
        np.array([1.0, 2.0]),
        np.arange(2),
    )
    distance = module._person_distance(
        problem,
        np.array([1.0, 0.0]),
        np.array(year_weights),
        tolerance=1e-9,
        year=2025,
    )
    assert distance.chi_square_lower_bound is None
    reason = distance.unavailable_bounds["chi_square_lower_bound"]
    assert reason.startswith("2025: proven infeasible")
    assert "population[1]" in reason and "population[0]" not in reason
    if year_weights[1] > 0.0:
        assert distance.kl_distance is None and distance.chi_square_distance is None
        assert distance.unavailable_distances["chi_square_distance"].startswith(
            "infinite"
        )
    else:
        assert distance.unavailable_distances == {}
        assert distance.chi_square_distance == 0.0
        assert distance.kl_distance == 0.0


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_an_approximate_multiplier_still_gives_a_valid_chi_square_bound(
    monkeypatch, seed
) -> None:
    """When neither solve meets the normal equations, each finite candidate
    still gives a valid, weaker bound (weak duality), and the receipt takes
    the largest. With lstsq patched to return half its solution, the dual at
    half the linear-calibration multipliers is ``3 / 4`` of the exact
    minimum (``g(t nu*) = (2 t - t ** 2) min``), and the bound sits there: at
    or below the minimum, the exact optimum on a partition and on one
    person."""
    module = _static_aging_module()
    real = np.linalg.lstsq

    def halved(a, b, rcond=None):
        solution, *rest = real(a, b, rcond=rcond)
        return (0.5 * solution, *rest)

    problem, targets, base, *_, minima = _random_person_problem(seed, overlapping=False)
    one = _year_problem([np.ones(1, dtype=bool)], np.array([2.0]), np.zeros(1, int))
    monkeypatch.setattr(np.linalg, "lstsq", halved)
    for year_problem, year_base, minimum in (
        (problem, base, minima[1]),
        (one, np.ones(1), 1.0),
    ):
        distance = module._person_distance(
            year_problem, year_base, year_base, tolerance=1e-9, year=2025
        )
        assert "chi_square_lower_bound" not in distance.unavailable_bounds
        assert 0.0 < distance.chi_square_lower_bound <= minimum
        assert distance.chi_square_lower_bound == pytest.approx(
            0.75 * minimum, rel=1e-6
        )


@pytest.mark.parametrize("tolerance", [1e-9, 1e-3])
@pytest.mark.parametrize("overlapping", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_scaled_chi_square_bound_is_the_unscaled_one_bit_for_bit(
    seed, overlapping, tolerance
) -> None:
    """On ordinary weights the power-of-two scaling is exact, so the
    normal equations are the unscaled ones times ``2 ** E`` and the bound is
    the one the unscaled solve gave, bit for bit."""
    module = _static_aging_module()
    problem, targets, base, *_ = _random_person_problem(seed, overlapping=overlapping)
    matrix = _person_matrix(problem)
    gram = (matrix.T @ matrix.multiply(base[:, None])).toarray()
    gap = targets - matrix.T @ base
    mu, *_ = np.linalg.lstsq(gram, gap, rcond=None)
    assert np.allclose(gram @ mu, gap, rtol=1e-8, atol=1e-8 * np.abs(targets).max())
    unscaled = module._dual_bound(
        matrix,
        2.0 * mu,
        targets,
        base,
        distance=module._CHI_SQUARE,
        tolerance=tolerance,
    )
    distance = module._person_distance(
        problem, base, base, tolerance=tolerance, year=2025
    )
    assert unscaled is not None
    assert distance.chi_square_lower_bound == unscaled


def test_person_distance_holds_its_unavailable_bounds_read_only() -> None:
    """A frozen record holds no mutable state: the reasons are a read-only
    copy of the mapping given, written as a plain dict, and the record still
    pickles and copies."""
    reasons = {"kl_lower_bound": "a cell's target is zero"}
    distance = PersonDistance(
        kl_distance=0.5,
        chi_square_distance=1.0,
        kl_lower_bound=None,
        chi_square_lower_bound=0.25,
        bound_tolerance=1e-9,
        unavailable_bounds=reasons,
    )
    with pytest.raises(TypeError):
        distance.unavailable_bounds["chi_square_lower_bound"] = "changed"
    reasons["chi_square_lower_bound"] = "changed"
    assert dict(distance.unavailable_bounds) == {
        "kl_lower_bound": "a cell's target is zero"
    }
    record = distance.to_dict()
    assert type(record["unavailable_bounds"]) is dict
    assert record["unavailable_bounds"] == {"kl_lower_bound": "a cell's target is zero"}
    for copied in (pickle.loads(pickle.dumps(distance)), copy.deepcopy(distance)):
        assert copied == distance
        assert hash(copied) == hash(distance)
        assert dict(copied.unavailable_bounds) == dict(distance.unavailable_bounds)
        with pytest.raises(TypeError):
            copied.unavailable_bounds["kl_lower_bound"] = "changed"
    assert PersonDistance(0.0, 0.0, 0.0, 0.0, 1e-9).unavailable_bounds == {}
    assert PersonDistance(0.0, 0.0, 0.0, 0.0, 1e-9).unavailable_distances == {}
    # The withheld distances' reasons are held and written the same way.
    withheld = {"kl_distance": "infinite", "chi_square_distance": "infinite"}
    unmoved = PersonDistance(None, None, None, None, 1e-9, {}, withheld)
    withheld["kl_distance"] = "changed"
    assert unmoved.unavailable_distances["kl_distance"] == "infinite"
    with pytest.raises(TypeError):
        unmoved.unavailable_distances["kl_distance"] = "changed"
    assert type(unmoved.to_dict()["unavailable_distances"]) is dict
    for copied in (pickle.loads(pickle.dumps(unmoved)), copy.deepcopy(unmoved)):
        assert copied == unmoved
        assert hash(copied) == hash(unmoved)
        with pytest.raises(TypeError):
            copied.unavailable_distances["kl_distance"] = "changed"
    assert json.loads(json.dumps(unmoved.to_dict()))["kl_distance"] is None
    # As its docstring says: dataclasses.asdict deep-copies the read-only
    # mapping, which cannot be copied; to_dict gives the plain form.
    with pytest.raises(TypeError):
        dataclasses.asdict(distance)


def _without_old_women(frame: Frame) -> Frame:
    keep = ~((frame.person["age_group"] == 75) & frame.person["is_female"])
    return frame.select(keep.to_numpy())


def test_skipped_cells_carry_their_projected_share() -> None:
    frame, projection = _banded()
    result = static_aging(
        _without_old_women(frame),
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=projection,
        method=RAKING,
        max_weight_ratio=None,
    )
    skipped = result.year(2025).skipped_cells
    assert skipped[["age_group", "is_female"]].to_numpy().tolist() == [[75, True]]
    cells = projection.for_year(2025)
    held = cells["age_group"].eq(75) & cells["is_female"]
    assert skipped["projected"].item() == pytest.approx(cells.loc[held, "count"].item())
    assert skipped["share"].item() == pytest.approx(
        cells.loc[held, "count"].item() / cells["count"].sum()
    )
    assert skipped["reason"].item() == "no record holds the cell"


def _partly_covered() -> tuple[Frame, DemographicProjection]:
    """Sol r2 finding 5: one-person households aged 40 and 65 at weight 100
    (and one aged 70 at weight 0), and a projection of age 40 alone, growing
    from 100 to 200."""
    person = pd.DataFrame(
        {
            "person_id": [0, 1, 2],
            "person_household_id": [0, 1, 2],
            "age": [40, 65, 70],
        }
    )
    frame = Frame(
        {"person": person, "household": pd.DataFrame({"household_id": [0, 1, 2]})},
        SCHEMA,
        {
            "household": Weights(
                values=np.array([100.0, 100.0, 0.0]), kind=WeightKind.CALIBRATED
            )
        },
    )
    projection = DemographicProjection(
        counts=pd.DataFrame(
            {"age": [40, 40], "year": [BASE_YEAR, 2025], "count": [100.0, 200.0]}
        ),
        cells=("age",),
        source="synthetic",
    )
    return frame, projection


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_partial_projection_reports_the_persons_it_leaves_out(method) -> None:
    """Sol r2 finding 5: raking meets the age-40 cell exactly (weights
    [200, 100]) and skips no cell, so the fit alone reads as a complete one.
    Each year's ``uncovered`` says one person with a positive base weight,
    half the base population, falls in no cell."""
    frame, projection = _partly_covered()
    options = {"epochs": 20} if method == ADAM else {}
    year = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=projection,
        method=method,
        **options,
    ).year(2025)
    weights = year.weights.values
    if method == RAKING:
        np.testing.assert_allclose(weights, [200.0, 100.0, 0.0], rtol=1e-9)
        assert year.calibration.options["max_relative_error"] <= 1e-9
        assert year.demographic_fit["achieved"].item() == pytest.approx(200.0, rel=1e-9)
    assert len(year.skipped_cells) == 0
    uncovered = year.uncovered
    assert uncovered.persons == 1
    assert uncovered.base_count == 100.0
    assert uncovered.base_share == 0.5
    assert uncovered.count == weights[1] + weights[2]
    assert uncovered.share == pytest.approx(
        (weights[1] + weights[2]) / weights.sum(), rel=1e-15
    )
    if method == RAKING:
        assert uncovered.share == pytest.approx(1 / 3, rel=1e-9)
    assert dict(uncovered.unavailable) == {}
    record = uncovered.to_dict()
    assert type(record["unavailable"]) is dict
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    for copied in (pickle.loads(pickle.dumps(uncovered)), copy.deepcopy(uncovered)):
        assert copied == uncovered
        assert hash(copied) == hash(uncovered)
        with pytest.raises(TypeError):
            copied.unavailable["count"] = "changed"


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_projection_covering_every_person_leaves_no_one_out(method) -> None:
    frame, projection = _banded()
    options = {"epochs": 20} if method == ADAM else {"max_weight_ratio": None}
    year = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=projection,
        method=method,
        **options,
    ).year(2025)
    assert year.uncovered.to_dict() == {
        "persons": 0,
        "base_count": 0.0,
        "base_share": 0.0,
        "count": 0.0,
        "share": 0.0,
        "unavailable": {},
    }


def test_uncovered_persons_withhold_a_count_past_float64s_largest_value() -> None:
    module = _static_aging_module()
    big = np.finfo(np.float64).max
    uncovered = module._uncovered_persons(
        np.array([True, True, False]),
        np.array([big, big, 1.0]),
        np.array([1.0, 1.0, 2.0]),
    )
    assert uncovered.persons == 2
    assert uncovered.base_count is None
    assert "largest value" in uncovered.unavailable["base_count"]
    # The share is taken on the weights scaled by a power of two.
    assert uncovered.base_share == 1.0
    assert uncovered.count == 2.0
    assert uncovered.share == 0.5
    assert set(uncovered.unavailable) == {"base_count"}
    assert json.dumps(uncovered.to_dict(), allow_nan=False)


def test_uncovered_persons_withhold_a_share_below_float64s_normal_values() -> None:
    """A person in no cell weighted ``1e-300`` beside one weighted ``1e10``
    is a share of about ``1e-310``, a subnormal that keeps only a few
    digits: both shares are ``None`` with the reason (they were reported as
    the subnormal), while the count, a normal number, stays."""
    module = _static_aging_module()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        uncovered = module._uncovered_persons(
            np.array([True, False]), np.array([1e-300, 1e10]), np.array([1e-300, 1e10])
        )
    assert uncovered.base_count == 1e-300 and uncovered.count == 1e-300
    for name in ("base_share", "share"):
        assert getattr(uncovered, name) is None
        assert "below float64's smallest normal value" in uncovered.unavailable[name]
    assert set(uncovered.unavailable) == {"base_share", "share"}
    assert json.dumps(uncovered.to_dict(), allow_nan=False)


def _skipped_demographic_cells(counts: list[float]) -> pd.DataFrame:
    """``_skipped_cells`` for three age cells projected at ``counts``: the
    first held by one record, the other two by none."""
    module = _static_aging_module()
    cells = pd.DataFrame({"age_group": [0, 65, 75], "count": counts})
    return module._skipped_cells(
        cells[["age_group"]],
        cells,
        [np.ones(1), np.zeros(1), np.zeros(1)],
        np.array([True, False, False]),
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        ADAM,
        ["age_group=0", "age_group=65", "age_group=75"],
    )


def test_skipped_cell_shares_hold_at_the_ends_of_float64() -> None:
    """Sol r3 (microcosm#1950) finding 4: two cells no record holds, each
    projected at ``1e308``, sum past float64's largest value, so each one's
    share of the projected total came out 0. Each is half. A share below
    float64's smallest normal value is ``None``, with the reason in the
    row's ``unavailable``; an ordinary share is the direct quotient."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        huge = _skipped_demographic_cells([1.0, 1e308, 1e308])
        tiny = _skipped_demographic_cells([1e10, 1e-300, 0.0])
        ordinary = _skipped_demographic_cells([3.0, 5.0, 7.0])
    assert huge["cell"].tolist() == ["age_group=65", "age_group=75"]
    assert huge["share"].tolist() == [0.5, 0.5]
    assert huge["share"].dtype == np.float64
    assert huge["unavailable"].tolist() == [{}, {}]
    assert tiny["share"].tolist() == [None, 0.0]
    assert tiny["share"].dtype == object
    assert (
        "below float64's smallest normal value" in tiny["unavailable"].iloc[0]["share"]
    )
    assert tiny["unavailable"].iloc[1] == {}
    assert ordinary["share"].tolist() == [5.0 / 15.0, 7.0 / 15.0]
    assert ordinary["share"].dtype == np.float64
    for table in (huge, tiny, ordinary):
        json.dumps(table.to_dict(orient="records"), allow_nan=False)


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_nested_skipped_shares_hold_when_the_counts_sum_past_float64(method) -> None:
    """Sol r3 finding 4, for a nested margin: the widowed and divorced women
    65 to 74, whom no record holds, projected at ``1e308`` each. The
    margin's total and their parent group's both sum past float64's largest
    value, so each share and parent share came out 0; each is half."""
    frame, projection = _married_old_women("no_record")
    margin = _split_margin(frame, projection, {"married": 0.6, "widowed": 0.4})
    counts = margin.projection
    for status in ("widowed", "divorced"):
        counts = _source_counts(
            counts, {**_WOMEN_65, "marital_status": status}, {2025: 1e308}
        )
    margin = NestedMargin(projection=counts, within=margin.within)
    options = {"epochs": 20} if method == ADAM else {"max_weight_ratio": None}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        year = static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            nested=(margin,),
            method=method,
            **options,
        ).year(2025)
    skipped = year.skipped_cells.set_index("cell")
    for status in ("widowed", "divorced"):
        row = skipped.loc[f"age_group=65,is_female=True,marital_status={status}"]
        assert row["share"] == 0.5
        assert row["parent_share"] == 0.5
        assert row["unavailable"] == {}
    json.dumps(year.skipped_cells.to_dict(orient="records"), allow_nan=False)


def test_projection_anchor_raking_refuses_a_cell_no_record_holds() -> None:
    frame, projection = _banded()
    with pytest.raises(
        RakingInfeasibleError, match=r"age_group=75,is_female=True.*Pool them"
    ):
        static_aging(
            _without_old_women(frame),
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            method=RAKING,
            anchor="projection",
            max_weight_ratio=None,
        )


# Support is a record with a positive base weight; growth from a zero source
# count is undefined (microcosm#1950 review r1).

OLD_WOMEN = "age_group=75,is_female=True"


def _reweighted(frame: Frame, weights: np.ndarray, **columns) -> Frame:
    """``frame`` with new household weights and person columns."""
    return Frame(
        {
            "person": frame.person.assign(**columns),
            "household": frame.table("household"),
        },
        SCHEMA,
        {"household": Weights(values=weights, kind=WeightKind.CALIBRATED)},
    )


def _old_women_at_zero_weight() -> tuple[Frame, DemographicProjection]:
    """The banded fixture with every household holding a woman aged 75 or
    over at zero weight: records hold that cell, but none can move."""
    frame, projection = _banded()
    person = frame.person
    old_women = (person["age_group"].eq(75) & person["is_female"]).to_numpy()
    weights = frame.weights_for("household").values.copy()
    weights[np.unique(person.loc[old_women, "person_household_id"])] = 0.0
    zeroed = _reweighted(frame, weights)
    positive = zeroed.resolve_weights("person").values > 0
    cells = person[["age_group", "is_female"]].astype(str).agg("|".join, axis=1)
    supported = set(cells[positive])
    assert "75|True" not in supported
    assert len(supported) == cells.nunique() - 1
    return zeroed, projection


@pytest.mark.parametrize("ratio_bounds", [None, BOUNDS_LADDER])
def test_projection_anchor_raking_refuses_a_cell_only_zero_weight_records_hold(
    ratio_bounds,
) -> None:
    """With the cell's projected count cut to 5%, the ladder before the fix
    pooled ages 65-75 and returned: women 75 and over got none of their
    target and women 65-74 carried all of it, with no skipped cell. The
    refusal now comes before any pooling."""
    frame, projection = _old_women_at_zero_weight()
    counts = projection.counts.copy()
    old_women = counts["age_group"].eq(75) & counts["is_female"]
    counts.loc[old_women, "count"] *= 0.05
    projection = DemographicProjection(
        counts=counts, cells=projection.cells, source=projection.source
    )
    options = {}
    if ratio_bounds is not None:
        options = {
            "ratio_bounds": ratio_bounds,
            "pooling": CellPooling("age_group", ((65, 75),)),
        }
    with pytest.raises(
        RakingInfeasibleError,
        match=rf"^2025: .*positive base weight.*{OLD_WOMEN}\. Pool them",
    ):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            method=RAKING,
            anchor="projection",
            max_weight_ratio=None,
            **options,
        )


@pytest.mark.parametrize(
    "method, anchor",
    [(RAKING, "frame"), (ADAM, "frame"), (ADAM, "projection")],
)
def test_a_cell_only_zero_weight_records_hold_is_listed_by_raking_and_adam(
    method, anchor
) -> None:
    """Listed by raking under the frame anchor and by Adam under both
    anchors: raking leaves the cell out; Adam targets it at 0 under the
    frame anchor, and at its projected count, positive here, which it cannot
    meet, under the projection anchor (raking refuses that case, so the
    projection anchor runs Adam only)."""
    frame, projection = _old_women_at_zero_weight()
    options = {"epochs": 20} if method == ADAM else {"max_weight_ratio": None}
    year = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=projection,
        method=method,
        anchor=anchor,
        **options,
    ).year(2025)
    skipped = year.skipped_cells
    assert skipped["cell"].tolist() == [OLD_WOMEN]
    assert skipped["reason"].item() == "only zero-weight records hold the cell"
    assert skipped["margin"].item() == "demographic"
    assert skipped[["parent", "parent_share", "parent_target", "carried_by"]].iloc[
        0
    ].tolist() == [None, None, None, None]
    fit = year.demographic_fit.set_index(["age_group", "is_female"])
    cells = projection.for_year(2025).set_index(["age_group", "is_female"])
    projected = cells.loc[(75, True), "count"]
    assert skipped["projected"].item() == pytest.approx(projected)
    expected = projected if anchor == "projection" else 0.0
    assert fit.loc[(75, True), "target"] == expected
    solver_target = skipped["solver_target"].item()
    if method == RAKING:
        assert solver_target is None
    else:
        assert solver_target == expected
        assert fit.loc[(75, True), "achieved"] == 0.0
        names = [d.name for d in year.calibration.diagnostics]
        assert any(OLD_WOMEN in name for name in names)
    json.dumps(skipped.to_dict(orient="records"), allow_nan=False)


def _married_old_women(mode: str) -> tuple[Frame, DemographicProjection]:
    """The banded fixture with marital status, every woman aged 65-74 married.

    ``mode="zero_weight"`` makes a few of those women who live alone widowed
    and sets their households' weights to zero, so records hold the widowed
    cell but none with a positive weight.
    """
    frame, projection = _banded()
    frame = _with_marital(frame)
    person = frame.person
    group = (person["age_group"].eq(65) & person["is_female"]).to_numpy()
    status = np.where(group, "married", person["marital_status"].to_numpy())
    weights = frame.weights_for("household").values.copy()
    if mode == "zero_weight":
        household = person["person_household_id"].to_numpy()
        alone = np.bincount(household, minlength=weights.size)[household] == 1
        widowed = np.flatnonzero(group & alone)[:3]
        assert widowed.size
        status[widowed] = "widowed"
        weights[household[widowed]] = 0.0
    return _reweighted(frame, weights, marital_status=status), projection


def _split_margin(
    frame: Frame, demographics: DemographicProjection, split: dict[str, float]
) -> NestedMargin:
    """The marital margin with the 65-74 women's group split as ``split`` of
    the group's demographic count in every year (other statuses at zero)."""
    margin = _marital_margin(frame)
    counts = margin.projection.counts
    group = counts["age_group"].eq(65) & counts["is_female"]
    demographic = demographics.counts
    totals = demographic[
        demographic["age_group"].eq(65) & demographic["is_female"]
    ].set_index("year")["count"]
    added = pd.DataFrame(
        [
            {
                "age_group": 65,
                "is_female": True,
                "marital_status": status,
                "count": split.get(status, 0.0) * totals[year],
                "year": year,
            }
            for year in totals.index
            for status in MARITAL_STATUSES
        ]
    )
    return NestedMargin(
        projection=DemographicProjection(
            counts=pd.concat([counts[~group], added]), cells=margin.projection.cells
        ),
        within=margin.within,
    )


@pytest.mark.parametrize("anchor", ["frame", "projection"])
@pytest.mark.parametrize("mode", ["no_record", "zero_weight"])
@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_nested_cell_without_positive_weight_support_is_listed_and_carried(
    method, mode, anchor
) -> None:
    """The review's example: SSA splits a group 60 married, 40 widowed, but
    the base holds only married records (or widowed records at zero weight).
    The married cell must carry the group's whole target, and the year's
    skipped cells say so instead of reporting an exact fit to a 100-0 split."""
    frame, projection = _married_old_women(mode)
    margin = _split_margin(frame, projection, {"married": 0.6, "widowed": 0.4})
    options = {"epochs": 20} if method == ADAM else {"max_weight_ratio": None}
    year = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=projection,
        nested=(margin,),
        method=method,
        anchor=anchor,
        **options,
    ).year(2025)
    (nested,) = year.nested_fit
    nested = nested.set_index(["age_group", "is_female", "marital_status"])
    group = year.demographic_fit.set_index(["age_group", "is_female"]).loc[
        (65, True), "target"
    ]
    assert nested.loc[(65, True, "married"), "target"] == pytest.approx(
        group, rel=1e-12
    )
    assert nested.loc[(65, True, "widowed"), "target"] == 0.0
    widowed = "age_group=65,is_female=True,marital_status=widowed"
    rows = year.skipped_cells[year.skipped_cells["cell"] == widowed]
    # Listed under every method and anchor, Adam's zero-weight-only cell under
    # the frame anchor included (round 1 left that one out).
    assert len(rows) == 1
    row = rows.iloc[0].to_dict()
    # Adam still targets a zero-weight-only cell, at 0; raking leaves it out,
    # and neither targets a cell no record holds.
    if method == ADAM and mode == "zero_weight":
        assert row["solver_target"] == 0.0
    else:
        assert row["solver_target"] is None
    expected = margin.projection.for_year(2025)
    in_group = expected["age_group"].eq(65) & expected["is_female"]
    count = expected.loc[
        in_group & expected["marital_status"].eq("widowed"), "count"
    ].item()
    assert row["margin"] == "nested[0]"
    assert row["parent"] == "age_group=65,is_female=True"
    assert row["projected"] == pytest.approx(count)
    assert row["share"] == pytest.approx(count / expected["count"].sum())
    assert row["parent_share"] == pytest.approx(0.4)
    assert row["parent_target"] == pytest.approx(group, rel=1e-12)
    assert row["carried_by"] == ["age_group=65,is_female=True,marital_status=married"]
    assert row["reason"] == (
        "no record holds the cell"
        if mode == "no_record"
        else "only zero-weight records hold the cell"
    )
    assert row["age_group"] is None and row["is_female"] is None
    assert (year.skipped_cells["margin"] == "nested[0]").all()
    json.dumps(year.skipped_cells.to_dict(orient="records"), allow_nan=False)


def _source_counts(
    projection: DemographicProjection,
    cell: dict[str, object],
    counts: dict[int, float],
) -> DemographicProjection:
    """``projection`` with the cell's count replaced in the given years."""
    table = projection.counts.copy()
    chosen = np.logical_and.reduce([table[c].eq(v) for c, v in cell.items()])
    for year, count in counts.items():
        rows = chosen & table["year"].eq(year)
        assert rows.sum() == 1
        table.loc[rows, "count"] = count
    return DemographicProjection(
        counts=table, cells=projection.cells, source=projection.source
    )


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_frame_anchor_refuses_growth_from_a_zero_source_count(method) -> None:
    """The review's example: the frame holds the cell, the source counts it 0
    in the base year and 5 times the frame's count in 2025. Before the fix
    the growth fell back to 1 and the target stayed at the frame's count."""
    frame, projection = _banded()
    held = (
        frame.resolve_weights("person").values
        * (frame.person["age_group"].eq(75) & frame.person["is_female"])
    ).sum()
    source = _source_counts(
        projection,
        {"age_group": 75, "is_female": True},
        {BASE_YEAR: 0.0, 2025: 5.0 * held},
    )
    common = {"base_year": BASE_YEAR, "years": (2025,), "method": method}
    with pytest.raises(
        ValueError, match=rf"^2025: anchor='frame' .*base year 2024.*{OLD_WOMEN} \(0 to"
    ):
        static_aging(frame, demographics=source, **common)
    # The projection anchor needs no growth: it targets the 2025 count.
    if method == RAKING:
        common["max_weight_ratio"] = None
    else:
        common["epochs"] = 20
    fit = static_aging(frame, demographics=source, anchor="projection", **common)
    target = fit.year(2025).demographic_fit.set_index(["age_group", "is_female"])
    assert target.loc[(75, True), "target"] == pytest.approx(5.0 * held)


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_frame_anchor_refuses_nested_growth_from_a_zero_source_count(method) -> None:
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = _marital_margin(frame)
    widowed = {"age_group": 65, "is_female": True, "marital_status": "widowed"}
    source = NestedMargin(
        projection=_source_counts(margin.projection, widowed, {BASE_YEAR: 0.0}),
        within=margin.within,
    )
    assert (frame.person[list(widowed)] == pd.Series(widowed)).all(axis=1).any()
    with pytest.raises(
        ValueError,
        match=r"^2025: anchor='frame' cannot grow nested\[0\] cells .*"
        r"age_group=65,is_female=True,marital_status=widowed \(0 to",
    ):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            nested=(source,),
            method=method,
        )


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_parent_groups_raw_total_that_overflows_is_refused(method) -> None:
    """r2 verifier: two married and widowed women 65 to 74 whose tiny,
    normal base-year source counts give each a finite target near 1e308.
    Their group's sum overflows, so every cell's share of it was 0 and the
    group's positive target became zero targets without failing. Now the
    year raises, naming the parent group."""
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = _marital_margin(frame)
    table = margin.projection.counts
    counts = margin.projection
    for status in ("married", "widowed"):
        cell = {"age_group": 65, "is_female": True, "marital_status": status}
        rows = np.logical_and.reduce([table[c].eq(v) for c, v in cell.items()])
        base = float(table.loc[rows & table["year"].eq(BASE_YEAR), "count"].item())
        later = float(table.loc[rows & table["year"].eq(2025), "count"].item())
        assert base > 0.0
        # The frame's count times growth later / tiny is about 1e308.
        counts = _source_counts(counts, cell, {BASE_YEAR: base * later / 1e308})
    source = NestedMargin(projection=counts, within=margin.within)
    with pytest.raises(
        ValueError,
        match=r"^2025: the nested\[0\] cells of parent groups "
        r"age_group=65,is_female=True have targets.*sum past float64's largest",
    ):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            nested=(source,),
            method=method,
        )


class _CapturedError(Exception):
    """Raised by a stand-in solver once it holds the year's targets."""


def _solver_targets(monkeypatch, method: str, frame: Frame, **options) -> dict:
    """The targets ``static_aging`` hands its solver, by name. The stand-in
    (``calibrate`` for Adam, ``_rake`` for raking) records them and raises,
    so no solve runs."""
    module = _static_aging_module()
    captured: dict[str, float] = {}

    def capture(frame, targets, *args, **kwargs):
        captured.update({target.name: target.value for target in targets})
        raise _CapturedError

    monkeypatch.setattr(module, "calibrate" if method == ADAM else "_rake", capture)
    with pytest.raises(_CapturedError):
        static_aging(frame, method=method, **options)
    return captured


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_parent_groups_target_is_its_demographic_targets_sum(
    monkeypatch, method
) -> None:
    """r2 verifier: subnormal frame weights make each demographic cell's
    base count subnormal, so under ``anchor="projection"`` its target per
    base person overflowed, and with it every parent group's total; round 2
    refused the year. Sol r2 (finding 2): each group's target is now the sum
    of its demographic cells' targets, never taken per base person, so
    nothing overflows: within each group the nested targets sum to the
    group's demographic target, and the solver gets finite targets."""
    from microcosm.frame import MassChange

    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = _marital_margin(frame)
    tiny = frame.with_weights(
        "household",
        Weights(
            frame.weights_for("household").values * 2.0**-1060,
            WeightKind.CALIBRATED,
        ),
        mass=MassChange(factor=None, reason="test subnormal weights"),
    )
    weights = tiny.weights_for("household").values
    assert (weights > 0.0).all() and (weights < np.finfo(np.float64).tiny).all()
    targets = _solver_targets(
        monkeypatch,
        method,
        tiny,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=projection,
        nested=(margin,),
        anchor="projection",
    )
    assert all(math.isfinite(value) for value in targets.values())
    groups = projection.for_year(2025)
    nested = margin.projection.for_year(2025)
    checked = 0
    for group in groups.to_dict("records"):
        age, female = group["age_group"], group["is_female"]
        prefix = f"population[age_group={age},is_female={female}"
        demographic = targets.get(f"{prefix}]")
        parts = [
            value
            for name, value in targets.items()
            if name.startswith(f"{prefix},marital_status=")
        ]
        held = nested["age_group"].eq(age) & nested["is_female"].eq(female)
        if demographic is None or not parts or not held.any():
            continue
        # Under anchor="projection" the group's target is its projected count.
        assert demographic == group["count"]
        assert math.fsum(parts) == pytest.approx(demographic, rel=1e-12)
        checked += 1
    assert checked > 0


def _one_married_woman(weight: float) -> Frame:
    """One household: one married woman aged 65 to 74, at ``weight``."""
    person = pd.DataFrame(
        {
            "person_id": [0],
            "person_household_id": [0],
            "age_group": [65],
            "is_female": [True],
            "marital_status": ["married"],
        }
    )
    return Frame(
        {"person": person, "household": pd.DataFrame({"household_id": [0]})},
        SCHEMA,
        {"household": Weights(values=np.array([weight]), kind=WeightKind.CALIBRATED)},
    )


def _woman_margins(
    base_count: float, count: float
) -> tuple[DemographicProjection, NestedMargin]:
    """Her age-sex cell, projected at ``base_count`` in the base year and
    ``count`` in 2025, and its married cell, projected at 1 in both."""
    cell = {"age_group": [65, 65], "is_female": [True, True], "year": [BASE_YEAR, 2025]}
    demographics = DemographicProjection(
        counts=pd.DataFrame({**cell, "count": [base_count, count]}),
        cells=("age_group", "is_female"),
        source="synthetic",
    )
    married = DemographicProjection(
        counts=pd.DataFrame(
            {**cell, "marital_status": ["married", "married"], "count": [1.0, 1.0]}
        ),
        cells=("age_group", "is_female", "marital_status"),
        source="synthetic",
    )
    return demographics, NestedMargin(
        projection=married, within=("age_group", "is_female")
    )


@pytest.mark.parametrize(
    "anchor, base_count, count",
    [
        # Sol r2's example: a target of 1e-250 over a base count of 1e100 is
        # 1e-350 per base person, which float64 rounds to 0. The group's
        # target was then 0, which also kept the lost-target refusal (it
        # needs a positive group target) from firing: the married cell was
        # targeted at 0, silently.
        ("projection", 1e100, 1e-250),
        # Under anchor="frame" the target is the base count times the
        # growth, so its value per base person is the growth itself.
        ("frame", 1e150, 1e-150),
        # A zero demographic target still gives the nested cell a zero
        # target, under either anchor.
        ("projection", 1e100, 0.0),
        ("frame", 1e150, 0.0),
    ],
)
@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_tiny_demographic_target_over_a_huge_base_reaches_the_nested_cell(
    monkeypatch, method, anchor, base_count, count
) -> None:
    """Sol r2 finding 2: the nested cell's target is its group's demographic
    target (its only cell's share of the group is 1), exactly, whatever the
    base weight."""
    demographics, margin = _woman_margins(base_count, count)
    targets = _solver_targets(
        monkeypatch,
        method,
        _one_married_woman(1e100),
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=demographics,
        nested=(margin,),
        anchor=anchor,
    )
    demographic = targets["population[age_group=65,is_female=True]"]
    nested = targets["population[age_group=65,is_female=True,marital_status=married]"]
    if count == 0.0:
        assert demographic == 0.0
        assert nested == 0.0
    else:
        assert demographic >= np.finfo(np.float64).tiny
        assert nested == demographic
    if anchor == "projection":
        assert demographic == count


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_frame_target_whose_growth_underflows_is_taken_whole(
    monkeypatch, method
) -> None:
    """Sol r3 (microcosm#1950) finding 2: a frame count of ``1e100`` and a
    source count falling from ``1e200`` to ``1e-150`` is a growth of
    ``1e-350``, which float64 rounds to 0, so the target, the base count
    times the growth, came out 0, though it is ``1e-250``, a normal number:
    Adam targeted the cell at 0, and the ladder pooled the fabricated zero
    away. The target is now taken without that intermediate rounding, and
    reaches the nested cell whole.

    Verifier R12b: ``pytest.approx`` given only ``rel`` keeps its default
    ``abs=1e-12``, which admitted the bug's 0 against ``1e-250``; the
    comparisons set ``abs=0``, so 0 or any value off by more than ``1e-15``
    relative fails."""
    demographics, margin = _woman_margins(1e200, 1e-150)
    targets = _solver_targets(
        monkeypatch,
        method,
        _one_married_woman(1e100),
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=demographics,
        nested=(margin,),
    )
    exact = float(Fraction(1e100) * Fraction(1e-150) / Fraction(1e200))
    demographic = targets["population[age_group=65,is_female=True]"]
    assert demographic >= np.finfo(np.float64).tiny
    assert demographic == pytest.approx(exact, rel=1e-15, abs=0)
    assert demographic == pytest.approx(1e-250, rel=1e-15, abs=0)
    married = "population[age_group=65,is_female=True,marital_status=married]"
    assert targets[married] == demographic


def _never_solve(monkeypatch) -> None:
    """Make any solve fail the test: a refusal must come before one."""
    module = _static_aging_module()

    def solve(*args, **kwargs):
        raise AssertionError("static_aging ran a solve")

    monkeypatch.setattr(module, "calibrate", solve)
    monkeypatch.setattr(module, "_rake", solve)


def test_the_ladder_refuses_a_growth_range_float64_cannot_hold(monkeypatch) -> None:
    """Sol r3 finding 2 under the ladder: the target of ``1e-250`` over the
    base count of ``1e100`` is a growth of ``1e-350``, which float64 rounds
    to 0, so the box would be built on a fabricated zero. The year raises,
    naming the cell and the year, before any solve or pooling."""
    _never_solve(monkeypatch)
    demographics, margin = _woman_margins(1e200, 1e-150)
    with pytest.raises(
        ValueError,
        match=r"^2025: the bounds ladder sets its box .*: age_group=65,"
        r"is_female=True \(base-year count 1e\+100, target 1e-250\)\. Check",
    ):
        static_aging(
            _one_married_woman(1e100),
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=demographics,
            nested=(margin,),
            method=RAKING,
            ratio_bounds=BOUNDS_LADDER,
            max_weight_ratio=None,
        )


@pytest.mark.parametrize(
    "source_base, source_count, target",
    [
        # 1e100 * 1e-300 / 1e300 is 1e-500, which float64 rounds to 0.
        (1e300, 1e-300, "0"),
        # 1e100 * 1e-210 / 1e200 is 1e-310: subnormal, its digits lost.
        (1e200, 1e-210, "1e-310"),
    ],
)
@pytest.mark.parametrize(
    "options",
    [
        {"method": ADAM},
        {"method": RAKING, "ratio_bounds": BOUNDS_LADDER, "max_weight_ratio": None},
    ],
)
def test_a_frame_target_float64_cannot_hold_is_refused_before_pooling(
    monkeypatch, options, source_base, source_count, target
) -> None:
    """Sol r3 finding 2: a frame target from positive counts that is 0 or
    subnormal even taken without intermediate rounding is refused where it
    is taken, naming the cell and the year, before any solve or pooling:
    Adam would target a person-bearing cell at 0 or a rounded value, and the
    ladder would pool it away."""
    _never_solve(monkeypatch)
    demographics, margin = _woman_margins(source_base, source_count)
    with pytest.raises(
        ValueError,
        match=r"^2025: anchor='frame' gives demographic cells of synthetic a "
        r"target of 0 or below float64's smallest normal value "
        r"\(2\.22507e-308\), though the frame's count and the projection's "
        r"counts in 2024 and 2025 are positive: "
        + re.escape(
            f"age_group=65,is_female=True (frame count 1e+100, projected "
            f"{source_base:.6g} to {source_count:.6g}, target {target})"
        ),
    ):
        static_aging(
            _one_married_woman(1e100),
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=demographics,
            nested=(margin,),
            **options,
        )


def test_frame_targets_keep_the_direct_form_on_ordinary_counts() -> None:
    """On ordinary counts the frame target is the direct ``base * (projected /
    base_projection)``, bit for bit: the retaking applies only where that
    form over- or underflows."""
    frame, projection = _banded()
    year = static_aging(
        frame, base_year=BASE_YEAR, years=(2025,), demographics=projection, epochs=5
    ).year(2025)
    fit = year.demographic_fit
    cells = list(projection.cells)
    keys = pd.MultiIndex.from_frame(fit[cells])
    base = projection.for_year(BASE_YEAR).set_index(cells)["count"].loc[keys]
    later = projection.for_year(2025).set_index(cells)["count"].loc[keys]
    base, later = base.to_numpy(dtype=float), later.to_numpy(dtype=float)
    growth = np.divide(later, base, out=np.ones_like(later), where=base > 0)
    np.testing.assert_array_equal(
        fit["target"].to_numpy(dtype=float), fit["base"].to_numpy() * growth
    )


def test_the_growth_range_holds_its_ends_or_refuses() -> None:
    """The ladder's growth range is the direct ``min`` and ``max`` of target
    over base on ordinary counts. A zero target makes its low end exactly
    0, so a positive growth that rounds is then neither end; otherwise a
    growth, or the box around it, that float64 cannot hold as a normal
    number refuses the year, naming the cell."""
    module = _static_aging_module()
    held = [np.ones(1)] * 3

    def growth_range(base, target):
        return module._growth_range(
            held, np.array(base), np.array(target), ["a", "b", "c"], year=2025
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        base, target = np.array([2.0, 3.0, 5.0]), np.array([2.2, 2.7, 6.0])
        ratio = target / base
        assert growth_range(base, target) == (
            float(ratio.min()),
            float(ratio.max()),
        )
        assert growth_range([1.0, 1e100, 1.0], [0.0, 1e-250, 1.1]) == (0.0, 1.1)
        for base, target in (
            # 1e-250 over 1e100 rounds to 0, with no zero target below it.
            ([1.0, 1e100, 1.0], [1.0, 1e-250, 1.1]),
            # Every positive growth rounds: the high end would be 0.
            ([1.0, 1e100, 1.0], [0.0, 1e-250, 0.0]),
            # 1e10 over 1e-300 overflows.
            ([1.0, 1e-300, 1.0], [1.0, 1e10, 1.1]),
            # 1.5e308 is finite; the box's 1.25 times it is not.
            ([1.0, 1.0, 1.0], [1.0, 1.5e308, 1.1]),
        ):
            with pytest.raises(
                ValueError,
                match=r"^2025: the bounds ladder sets its box .*: b \(base-year "
                r"count [^,]+, target [^)]+\)\. Check",
            ):
                growth_range(base, target)


def test_a_pooled_cells_target_past_float64s_largest_value_is_refused() -> None:
    """Each cell's target is finite, but a pooled cell's sum of them can
    overflow; the pooling step raises, naming the pooled cell and the year,
    where the target would have been ``inf``."""
    module = _static_aging_module()
    cells = module._PooledCells(
        labels=("age_group=65-84",),
        members=((0, 1),),
        counts=(np.ones(2),),
        masks=(np.ones(2, dtype=bool),),
        pooled=("age_group=65-84",),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(
            ValueError,
            match=r"^2025: pooling step 1 pools cells into age_group=65-84, whose "
            r"targets sum past float64's largest value",
        ):
            module._year_problem(
                cells,
                np.array([1e308, 1e308]),
                np.ones(2),
                [],
                year=2025,
                level=1,
                method=ADAM,
                weight_entity="household",
                source="synthetic",
            )


def test_a_parent_groups_demographic_targets_that_overflow_are_refused() -> None:
    """Two demographic cells in one parent group, each with a finite target
    near float64's largest value: the group's sum of them overflows, so the
    year raises, naming the year, the margin and the group, rather than
    splitting an infinite target."""
    person = pd.DataFrame(
        {
            "person_id": [0, 1],
            "person_household_id": [0, 1],
            "age": [70, 72],
            "age_group": [65, 65],
            "is_female": [True, True],
            "marital_status": ["married", "married"],
        }
    )
    frame = Frame(
        {"person": person, "household": pd.DataFrame({"household_id": [0, 1]})},
        SCHEMA,
        {"household": Weights(values=np.ones(2), kind=WeightKind.CALIBRATED)},
    )
    big = np.finfo(np.float64).max / 1.5
    demographics = DemographicProjection(
        counts=pd.DataFrame(
            {
                "age": [70, 72, 70, 72],
                "is_female": [True] * 4,
                "year": [BASE_YEAR, BASE_YEAR, 2025, 2025],
                "count": [1.0, 1.0, big, big],
            }
        ),
        cells=("age", "is_female"),
        source="synthetic",
    )
    _, margin = _woman_margins(1.0, 1.0)
    with pytest.raises(
        ValueError,
        match=r"^2025: nested\[0\]'s parent groups age_group=65,is_female=True take "
        r"their targets from their demographic cells' targets, which sum past "
        r"float64's largest value",
    ):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=demographics,
            nested=(margin,),
            anchor="projection",
        )


#: Women 65 to 74, and their widowed cell, in the marital margin's labels.
_WOMEN_65 = {"age_group": 65, "is_female": True}
_WIDOWED_65 = {**_WOMEN_65, "marital_status": "widowed"}


def _projected_in_2025(
    cell: dict, count: float
) -> tuple[Frame, DemographicProjection, NestedMargin]:
    """The banded fixture with marital status, with ``cell`` (a demographic
    or a marital cell) projected at ``count`` in 2025."""
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = _marital_margin(frame)
    if "marital_status" in cell:
        margin = NestedMargin(
            projection=_source_counts(margin.projection, cell, {2025: count}),
            within=margin.within,
        )
    else:
        projection = _source_counts(projection, cell, {2025: count})
    return frame, projection, margin


#: The opening of the refusal of nested targets float64 rounds away.
_LOST = (
    r"^2025: nested\[0\] cells with a positive count in a parent group with a "
    r"positive target get targets of 0 or below float64's smallest normal "
    r"value \(2\.22507e-308\): "
)


@pytest.mark.parametrize(
    "cell, lost",
    [
        # A subnormal group target: every cell's share of it is subnormal.
        (_WOMEN_65, r"marital_status=\w+"),
        # A subnormal count for one cell: its share, and so its target.
        (_WIDOWED_65, "marital_status=widowed"),
    ],
)
@pytest.mark.parametrize("anchor", ["frame", "projection"])
@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_nested_target_rounded_below_float64s_normal_values_is_refused(
    method, anchor, cell, lost
) -> None:
    """r3 verifier: a group target of about 1e-310 (or one cell's count of
    1e-310) times a supported cell's positive share rounds to a subnormal
    target. Under ``anchor="projection"`` Adam targeted the cells there
    silently, and raking, given those subnormal targets, ran to its
    iteration cap and raised ``RakingConvergenceError`` (only a target of
    exactly 0 met raking's zero-target refusal); neither named the rounding.
    Now the year raises, naming the year, the margin, the parent group and
    the cell. Under ``anchor="frame"`` the frame's counts grow by the same
    tiny factor, so the cell's own target (the demographic cell's, or the
    nested cell's count before scaling) is subnormal from positive counts:
    since Sol r3 (finding 2) that is refused where it is taken, naming the
    cell and the year, before any nested scaling or pooling."""
    frame, projection, margin = _projected_in_2025(cell, 1e-310)
    if anchor == "frame":
        label = ",".join(f"{key}={value}" for key, value in cell.items())
        match = (
            r"^2025: anchor='frame' gives \S+ cells of .* a target of 0 or below "
            r"float64's smallest normal value \(2\.22507e-308\), though .*: "
            + re.escape(f"{label} (frame count ")
        )
    else:
        match = (
            _LOST + rf"age_group=65,is_female=True,{lost} in parent group "
            r"age_group=65,is_female=True \(projected count "
        )
    with pytest.raises(ValueError, match=match) as caught:
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            nested=(margin,),
            method=method,
            anchor=anchor,
        )
    assert type(caught.value) is ValueError


@pytest.mark.parametrize("anchor", ["frame", "projection"])
@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_positive_nested_count_whose_share_or_growth_underflows_is_refused(
    method, anchor
) -> None:
    """r4 verifier: the refusal above read a cell's positivity from its
    share, so a supported cell with a positive count whose share of its
    group (``anchor="projection"``: 1e-322 against a group of about 3e4) or
    whose growth (``anchor="frame"``: 1e-322 over a base-year count of at
    least 500) underflows to exactly 0 still got a zero target, which Adam
    took silently and raking refused as a zero target, neither naming the
    rounding. Positivity is now read from the projected count, so the year
    raises, naming the year, the margin, the group and that one cell. Under
    the frame anchor the count before scaling, the frame's count times the
    growth, is itself subnormal taken without the growth's rounding (about
    ``1e-322`` times the frame's count over the source's), and since Sol r3
    (finding 2) is refused where it is taken, before any scaling."""
    count = 1e-322
    assert count > 0.0 and count / 500.0 == 0.0  # the premise: it underflows
    frame, projection, margin = _projected_in_2025(_WIDOWED_65, count)
    if anchor == "frame":
        match = (
            r"^2025: anchor='frame' gives nested\[0\] cells of .* a target of 0 "
            r"or below float64's smallest normal value \(2\.22507e-308\), "
            r"though .*: "
            + re.escape(
                "age_group=65,is_female=True,marital_status=widowed (frame count "
            )
            + r"[^,]+, projected [^ ]+ to "
            + re.escape(f"{count:.6g}, target ")
            + r"[^)]+\)\. The target"
        )
    else:
        match = (
            _LOST
            + re.escape(
                "age_group=65,is_female=True,marital_status=widowed in parent group "
                f"age_group=65,is_female=True (projected count {count:.6g}, count "
                f"before scaling {count:.6g}, group target "
            )
            + r"[^,]+, share 0, target 0\)\. Each cell's target"
        )
    with pytest.raises(ValueError, match=match) as caught:
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            nested=(margin,),
            method=method,
            anchor=anchor,
        )
    assert type(caught.value) is ValueError


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_frame_count_kept_from_zero_to_zero_is_refused_when_rounded_away(
    method,
) -> None:
    """Under ``anchor="frame"`` a cell the projection counts 0 in both years
    keeps the frame's count, so its count before scaling is positive though
    its projected count is 0. Here its group's target is about 1e-300 and
    the group's married cell, grown 1e300-fold, holds nearly all of the
    group's count (the other cells fall to 0), so the kept cell's share is
    about 1e-300 and its target, about 1e-600, rounds to 0, even taken
    without intermediate rounding. The refusal reads its positivity from
    that kept count and names it alone. (Sol r3 finding 2: a frame target
    or count before scaling that is itself subnormal from positive counts,
    as a group target of 1e-310 here was, is refused earlier, where it is
    taken; this case keeps every one of them a normal number.)"""
    frame, projection, margin = _projected_in_2025(_WOMEN_65, 1e-300)
    counts = margin.projection
    table = counts.counts
    in_group = table["age_group"].eq(65) & table["is_female"]
    statuses = table.loc[in_group & table["year"].eq(2025), "marital_status"].tolist()
    assert {"widowed", "married"} <= set(statuses) and len(statuses) > 2
    for status in statuses:
        if status == "widowed":
            years = {BASE_YEAR: 0.0, 2025: 0.0}
        elif status == "married":
            rows = in_group & table["marital_status"].eq(status)
            base = table.loc[rows & table["year"].eq(BASE_YEAR), "count"].item()
            assert base > 0.0
            years = {2025: base * 1e300}
        else:
            years = {2025: 0.0}
        counts = _source_counts(counts, {**_WOMEN_65, "marital_status": status}, years)
    margin = NestedMargin(projection=counts, within=margin.within)
    with pytest.raises(
        ValueError,
        match=_LOST
        + re.escape(
            "age_group=65,is_female=True,marital_status=widowed in parent group "
            "age_group=65,is_female=True (projected count 0, count before "
            "scaling "
        )
        + r"[^,]+, group target [^,]+, share [^,]+, target 0\)\. Each cell's",
    ) as caught:
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            nested=(margin,),
            method=method,
        )
    assert type(caught.value) is ValueError


@pytest.mark.parametrize(
    "cell, zero",
    [
        # A group the projection counts empty: every cell's target is 0.
        (_WOMEN_65, "population[age_group=65,is_female=True]"),
        # A cell it counts 0 in a group it does not (as CBO counts nobody
        # aged 15 to 24 widowed): that cell's count before scaling, share
        # and target are 0.
        (_WIDOWED_65, "population[age_group=65,is_female=True,marital_status=widowed]"),
    ],
)
@pytest.mark.parametrize("anchor", ["frame", "projection"])
@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_a_zero_group_target_or_cell_count_gives_zero_nested_targets(
    method, anchor, cell, zero
) -> None:
    """A zero target is no rounding: the refusals above leave it alone,
    under either anchor (under ``anchor="frame"`` a 2025 count of 0 is a
    growth of 0 from a positive base-year count). Adam targets the cells at
    0; raking's solver, whose weights stay positive, refuses a zero target,
    naming the target. With a lower ratio bound of 0 that refusal is a plain
    ``RakingError``, not ``RakingInfeasibleError``: a weight of 0 lies inside
    the bounds, so the cells are not proven infeasible (r3 of
    microcosm#1950)."""
    frame, projection, margin = _projected_in_2025(cell, 0.0)
    common = {
        "base_year": BASE_YEAR,
        "years": (2025,),
        "demographics": projection,
        "nested": (margin,),
        "method": method,
        "anchor": anchor,
    }
    if method == RAKING:
        with pytest.raises(
            RakingError,
            match=r"its solver cannot meet a zero target: " + re.escape(zero),
        ) as caught:
            static_aging(frame, max_weight_ratio=None, **common)
        assert type(caught.value) is RakingError
        assert "not proven infeasible" in str(caught.value)
        return
    year = static_aging(frame, epochs=20, **common).year(2025)
    (nested,) = year.nested_fit
    group = nested[nested["age_group"].eq(65) & nested["is_female"]]
    assert np.isfinite(nested["target"]).all()
    targets = group.set_index("marital_status")["target"]
    group_target = year.demographic_fit.set_index(["age_group", "is_female"]).loc[
        (65, True), "target"
    ]
    if "marital_status" in cell:
        # The other cells carry the whole group's target.
        assert group_target > 0.0
        assert targets["widowed"] == 0.0
        assert targets.drop("widowed").sum() == pytest.approx(group_target, rel=1e-12)
    else:
        assert group_target == 0.0
        assert (targets == 0.0).all()


@pytest.mark.parametrize(
    "cell, zero",
    [
        (_WOMEN_65, "population[age_group=65,is_female=True]"),
        (_WIDOWED_65, "population[age_group=65,is_female=True,marital_status=widowed]"),
    ],
)
@pytest.mark.parametrize("anchor", ["frame", "projection"])
def test_a_zero_target_under_a_positive_lower_bound_is_proven_infeasible(
    anchor, cell, zero
) -> None:
    """With ``min_weight_ratio > 0`` a record with a positive base weight
    that holds the cell keeps at least that ratio of its weight, so the
    cell's total is positive: a zero target is proven infeasible, and raking
    raises ``RakingInfeasibleError``, naming the cell."""
    frame, projection, margin = _projected_in_2025(cell, 0.0)
    with pytest.raises(
        RakingInfeasibleError,
        match=r"(?s)No weights with ratios in \[0\.5, inf\] meet a zero target.*"
        r"so the cell's total is positive: " + re.escape(zero),
    ):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            nested=(margin,),
            method=RAKING,
            anchor=anchor,
            min_weight_ratio=0.5,
            max_weight_ratio=None,
        )


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_frame_anchor_refuses_a_growth_that_overflows(method) -> None:
    """A subnormal base-year source count overflows the growth to infinity.
    Before the fix a held cell's target became infinite and the Target
    refused it without naming the year, and a cell no record holds took 0
    times infinity, a NaN target. Now the held cell raises, naming the cell
    and the year, and the unheld cell never takes the growth: its target is
    0 and it is listed as skipped."""
    frame, projection = _banded()
    held = (
        frame.resolve_weights("person").values
        * (frame.person["age_group"].eq(75) & frame.person["is_female"])
    ).sum()
    source = _source_counts(
        projection,
        {"age_group": 75, "is_female": True},
        {BASE_YEAR: 1e-310, 2025: held},
    )
    common = {"base_year": BASE_YEAR, "years": (2025,), "method": method}
    with pytest.raises(
        ValueError,
        match=rf"^2025: anchor='frame' gives demographic cells .*base year 2024 "
        rf"to 2025.*not finite: {OLD_WOMEN} \(1e-310 to",
    ):
        static_aging(frame, demographics=source, **common)
    options = {"epochs": 20} if method == ADAM else {"max_weight_ratio": None}
    year = static_aging(
        _without_old_women(frame), demographics=source, **common, **options
    ).year(2025)
    fit = year.demographic_fit
    assert np.isfinite(fit["target"]).all()
    assert fit.set_index(["age_group", "is_female"]).loc[(75, True), "target"] == 0.0
    assert year.skipped_cells["cell"].tolist() == [OLD_WOMEN]
    assert year.skipped_cells["solver_target"].item() is None
    json.dumps(year.skipped_cells.to_dict(orient="records"), allow_nan=False)


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_frame_anchor_refuses_a_nested_growth_that_overflows(method) -> None:
    widowed = {"age_group": 65, "is_female": True, "marital_status": "widowed"}
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = _marital_margin(frame)
    source = NestedMargin(
        projection=_source_counts(margin.projection, widowed, {BASE_YEAR: 1e-310}),
        within=margin.within,
    )
    common = {"base_year": BASE_YEAR, "years": (2025,), "method": method}
    with pytest.raises(
        ValueError,
        match=r"^2025: anchor='frame' gives nested\[0\] cells .*not finite: "
        r"age_group=65,is_female=True,marital_status=widowed \(1e-310 to",
    ):
        static_aging(frame, demographics=projection, nested=(source,), **common)
    # A cell no record holds never takes the overflowed growth, and the raise
    # above stays on supported cells. The nested path already gave such a
    # cell a target of 0 before the fix (np.where on the supported cells), so
    # the checks below alone passed on that code too. What the fix changed
    # here is the arithmetic: the old code divided by 1e-310 and multiplied
    # the infinite growth by the cell's zero base count unguarded, and numpy
    # warned of the overflow and the NaN. Every RuntimeWarning is an error
    # here, whichever module numpy attributes it to, so this half fails on
    # the old code even if that arithmetic moves to another module.
    frame, projection = _married_old_women("no_record")
    margin = _split_margin(frame, projection, {"married": 0.6, "widowed": 0.4})
    unheld = NestedMargin(
        projection=_source_counts(margin.projection, widowed, {BASE_YEAR: 1e-310}),
        within=margin.within,
    )
    options = {"epochs": 20} if method == ADAM else {"max_weight_ratio": None}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        year = static_aging(
            frame, demographics=projection, nested=(unheld,), **common, **options
        ).year(2025)
    (nested,) = year.nested_fit
    assert np.isfinite(nested["target"]).all()
    nested = nested.set_index(["age_group", "is_female", "marital_status"])
    assert nested.loc[(65, True, "widowed"), "target"] == 0.0
    cell = "age_group=65,is_female=True,marital_status=widowed"
    assert (year.skipped_cells["cell"] == cell).sum() == 1
    json.dumps(year.skipped_cells.to_dict(orient="records"), allow_nan=False)


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_frame_anchor_keeps_the_frames_count_from_zero_to_zero(method) -> None:
    """A held cell the source counts zero in both years keeps the frame's
    count (growth 1), and the year records it, demographic and nested."""
    frame, projection = _banded()
    frame = _with_marital(frame)
    source = _source_counts(
        projection,
        {"age_group": 75, "is_female": True},
        {BASE_YEAR: 0.0, 2025: 0.0},
    )
    margin = _marital_margin(frame)
    widowed = {"age_group": 65, "is_female": True, "marital_status": "widowed"}
    nested = NestedMargin(
        projection=_source_counts(
            margin.projection, widowed, {BASE_YEAR: 0.0, 2025: 0.0}
        ),
        within=margin.within,
    )
    options = {"epochs": 20} if method == ADAM else {"max_weight_ratio": None}
    year = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025,),
        demographics=source,
        nested=(nested,),
        method=method,
        **options,
    ).year(2025)
    fit = year.demographic_fit.set_index(["age_group", "is_female"])
    assert fit.loc[(75, True), "base"] > 0.0
    assert fit.loc[(75, True), "target"] == fit.loc[(75, True), "base"]
    (nested_fit,) = year.nested_fit
    nested_base = nested_fit.set_index(["age_group", "is_female", "marital_status"])
    zero = year.zero_source_cells
    assert zero.to_dict(orient="records") == [
        {
            "margin": "demographic",
            "cell": OLD_WOMEN,
            "parent": None,
            "base": fit.loc[(75, True), "base"],
        },
        {
            "margin": "nested[0]",
            "cell": "age_group=65,is_female=True,marital_status=widowed",
            "parent": "age_group=65,is_female=True",
            "base": nested_base.loc[(65, True, "widowed"), "base"],
        },
    ]
    assert nested_base.loc[(65, True, "widowed"), "target"] > 0.0
    json.dumps(zero.to_dict(orient="records"), allow_nan=False)
    assert year.skipped_cells.empty
    if method == RAKING:
        assert fit.loc[(75, True), "achieved"] == pytest.approx(
            fit.loc[(75, True), "base"], rel=1e-9
        )


@pytest.mark.parametrize("method", [ADAM, RAKING])
def test_nested_margins_refuse_persons_outside_every_nested_cell(method) -> None:
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = _marital_margin(frame)
    status = frame.person["marital_status"].to_numpy().copy()
    status[np.flatnonzero(frame.person["age"].to_numpy() >= 20)[0]] = "separated"
    with pytest.raises(
        ValueError, match="1 persons in NestedMargin parent groups.*no nested cell"
    ):
        static_aging(
            frame.with_columns("person", marital_status=status),
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            nested=(margin,),
            method=method,
            max_weight_ratio=3.0,
        )


def test_nested_margins_refuse_persons_outside_every_demographic_cell() -> None:
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = _marital_margin(frame)
    counts = projection.counts
    partial = DemographicProjection(
        counts=counts[~(counts["age_group"].eq(75) & counts["is_female"])],
        cells=projection.cells,
    )
    with pytest.raises(ValueError, match="fall in no demographic cell"):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=partial,
            nested=(margin,),
        )


def test_projection_anchor_needs_calibrated_marital_levels() -> None:
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = dataclasses.replace(
        _marital_margin(frame), projection_anchor_requires=MARITAL_LEVELS_CALIBRATED
    )
    common = {
        "base_year": BASE_YEAR,
        "years": (2025,),
        "demographics": projection,
        "nested": (margin,),
        "method": RAKING,
        "max_weight_ratio": None,
    }
    with pytest.raises(ValueError, match="'marital_levels_calibrated'"):
        static_aging(frame, anchor="projection", **common)
    # The frame anchor applies only the projected growth, so it needs no flag.
    static_aging(frame, **common)
    flagged = Frame(
        {"person": frame.person, "household": frame.table("household")},
        SCHEMA,
        {"household": frame.weights_for("household")},
        metadata={MARITAL_LEVELS_CALIBRATED: True},
    )
    static_aging(flagged, anchor="projection", **common)


@pytest.mark.parametrize("flag", ["false", "true", "1", 1, False])
def test_projection_anchor_needs_the_boolean_true_flag(flag) -> None:
    """Only the Boolean ``True`` attests the #1212 fix. A string such as
    ``"false"`` is truthy, so a truthiness check would let it through."""
    frame, projection = _banded()
    frame = _with_marital(frame)
    margin = dataclasses.replace(
        _marital_margin(frame), projection_anchor_requires=MARITAL_LEVELS_CALIBRATED
    )
    flagged = Frame(
        {"person": frame.person, "household": frame.table("household")},
        SCHEMA,
        {"household": frame.weights_for("household")},
        metadata={MARITAL_LEVELS_CALIBRATED: flag},
    )
    with pytest.raises(ValueError, match="'marital_levels_calibrated'") as raised:
        static_aging(
            flagged,
            anchor="projection",
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            nested=(margin,),
            method=RAKING,
            max_weight_ratio=None,
        )
    assert f"it is {flag!r}" in str(raised.value)


def test_distance_and_ladder_options_are_checked() -> None:
    frame, projection = _banded()
    common = {"base_year": BASE_YEAR, "years": (2025,), "demographics": projection}
    pooling = CellPooling("age_group", ((65, 75),))
    with pytest.raises(
        ValueError,
        match=r"distance_form, pooling, ratio_bounds apply only to method='raking'",
    ):
        static_aging(
            frame,
            distance_form=MEAN_FORM,
            ratio_bounds=BOUNDS_LADDER,
            pooling=pooling,
            **common,
        )
    with pytest.raises(ValueError, match="distance_form must be one of"):
        static_aging(frame, method=RAKING, distance_form="median", **common)
    with pytest.raises(ValueError, match="ratio_bounds must be one of"):
        static_aging(frame, method=RAKING, ratio_bounds="loose", **common)
    with pytest.raises(ValueError, match="sets each year's bounds itself"):
        static_aging(frame, method=RAKING, ratio_bounds=BOUNDS_LADDER, **common)
    with pytest.raises(ValueError, match="pooling applies only to ratio_bounds"):
        static_aging(
            frame, method=RAKING, max_weight_ratio=None, pooling=pooling, **common
        )
    with pytest.raises(ValueError, match="is not a demographic cell"):
        _ladder(frame, projection, pooling=CellPooling("age", ((1, 2),)))
    with pytest.raises(ValueError, match="values the projection lacks"):
        _ladder(frame, projection, pooling=CellPooling("age_group", ((65, 99),)))


def test_cell_pooling() -> None:
    pooling = five_year_age_pooling(range(80))
    assert pooling.column == "age"
    assert len(pooling.groups) == 16
    assert pooling.groups[0] == (75, 76, 77, 78, 79)
    assert pooling.groups[-1] == (0, 1, 2, 3, 4)
    # A band holding one listed age has nothing to pool.
    assert five_year_age_pooling([10, 15, 16], column="a").groups == ((15, 16),)
    with pytest.raises(ValueError, match="at least one group"):
        CellPooling("age", ())
    with pytest.raises(ValueError, match="at least two values"):
        CellPooling("age", ((1,),))
    with pytest.raises(ValueError, match="disjoint"):
        CellPooling("age", ((1, 2), (2, 3)))
    with pytest.raises(ValueError, match="non-negative"):
        five_year_age_pooling([-1, 0])


# CBO's layout: every age 0 to 99 and an open 100+, which the reader requires.
_CBO_AGES = (*(str(age) for age in range(100)), "100+")
_CBO_MARITAL_CODES = ("single", "married", "widowed", "divorced")


def _cbo_csv(path) -> pd.DataFrame:
    rows = []
    for year in (2024, 2025):
        for age in _CBO_AGES:
            for code_index, marital in enumerate(_CBO_MARITAL_CODES):
                for sex in ("female", "male"):
                    rows.append(
                        {
                            "year": year,
                            "age": age,
                            "marital": marital,
                            "sex": sex,
                            "number_of_people": (year - 2023) * 1_000
                            + int(age.rstrip("+")) * 10
                            + code_index
                            + (0.5 if sex == "female" else 0.0),
                        }
                    )
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


def test_cbo_population_projection_sums_out_marital_status(tmp_path) -> None:
    path = tmp_path / "ss_area_population_2026-01.csv"
    table = _cbo_csv(path)
    projection = cbo_population_projection(path, age_top=85, age_bands={80: 84})
    assert projection.cells == ("age", "is_female")
    assert projection.years == (2024, 2025)
    cells = projection.for_year(2025)
    assert sorted(cells["age"].unique()) == [*range(81), 85]
    # 85 to 99 and 100+ pool into the top cell.
    top_women = cells[(cells["age"] == 85) & cells["is_female"]]["count"].item()
    source = table[
        (table["year"] == 2025)
        & (table["age"].str.rstrip("+").astype(int) >= 85)
        & (table["sex"] == "female")
    ]
    assert top_women == pytest.approx(source["number_of_people"].sum())
    assert projection.total(2025) == pytest.approx(
        table.loc[table["year"] == 2025, "number_of_people"].sum()
    )
    assert "CBO" in projection.source
    assert path.name in projection.source


def test_cbo_marital_projection_maps_single_to_never_married(tmp_path) -> None:
    path = tmp_path / "ss_area_population_2026-01.csv"
    table = _cbo_csv(path)
    margin = cbo_marital_projection(path)
    projection = margin.projection
    assert margin.within == ("marital_age_band", "is_female")
    assert margin.projection_anchor_requires == MARITAL_LEVELS_CALIBRATED
    cells = projection.for_year(2024)
    assert set(cells["marital_status"]) == set(MARITAL_STATUSES)
    # Ages under 15 are left out; 84 is in the 75 band; 85 and over pool.
    assert sorted(cells["marital_age_band"].unique()) == list(MARITAL_AGE_BANDS)
    ages = table["age"].str.rstrip("+").astype(int)
    for band, in_band in ((75, ages.between(75, 84)), (85, ages >= 85)):
        never_married_men = cells[
            (cells["marital_age_band"] == band)
            & ~cells["is_female"]
            & (cells["marital_status"] == "never_married")
        ]["count"].item()
        source = table[
            (table["year"] == 2024)
            & in_band
            & (table["sex"] == "male")
            & (table["marital"] == "single")
        ]
        assert never_married_men == pytest.approx(source["number_of_people"].sum())


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda t: t.drop(columns=["marital"]), r"missing columns \['marital'\]"),
        (lambda t: t.assign(marital="separated"), "unknown marital codes"),
        (lambda t: t.assign(sex="other"), "unknown sex codes"),
        (
            lambda t: t.assign(age="old"),
            r"ages \['old'\] that are not whole numbers written in digits; the "
            r"first is on data row 1\.",
        ),
        (
            lambda t: t.assign(number_of_people=-1.0),
            r"count '-1\.0' for \(year, age, sex, marital\) "
            r"\(2024, '0', 'female', 'single'\)",
        ),
        # A repeated row would add its persons to the cell twice. Row 10 is
        # 2024, age 1, female, married.
        (
            lambda t: pd.concat([t, t.iloc[[10]]]),
            r"more than one row for \(year, age, sex, marital\) "
            r"\[\(2024, '1', 'female', 'married'\)\]",
        ),
        # "1.0" is age 1 again, so it repeats the key too.
        (
            lambda t: pd.concat([t, t.iloc[[10]].assign(age="1.0")]),
            r"\[\(2024, '1', 'female', 'married'\)\]",
        ),
        # 15.5 must not truncate into age 15. Each age has eight rows (four
        # marital codes, two sexes), so 2024's age-15 rows start at row 121.
        (
            lambda t: t.assign(age=t["age"].replace("15", "15.5")),
            r"ages \['15.5'\] that are not whole numbers written in digits; the "
            r"first is on data row 121\.",
        ),
        (
            lambda t: t.assign(year=np.where(t.index == 0, 2024.5, t["year"])),
            r"years \['2024.5'\] that are not whole numbers written in digits; "
            r"the first is on data row 1\.",
        ),
        # A float parse reads these as whole numbers (15, 2024, 10 and 0), so
        # the reader used to accept each as that number, putting its persons
        # in a cell the file never names. Only digits are read now. "1e1"
        # fails the old reader on every platform: unlike "1e19" below, it
        # parses to an in-range age, with no integer cast involved.
        (
            lambda t: t.assign(age=t["age"].replace("15", "15.00000000000000001")),
            r"ages \['15.00000000000000001'\] that are not whole numbers written "
            r"in digits; the first is on data row 121\.",
        ),
        (
            lambda t: t.assign(
                year=t["year"].astype(str).replace("2024", "2024.0000000000000001")
            ),
            r"years \['2024.0000000000000001'\] that are not whole numbers "
            r"written in digits; the first is on data row 1\.",
        ),
        (
            lambda t: t.assign(age=t["age"].replace("10", "1e1")),
            r"ages \['1e1'\] that are not whole numbers written in digits; the "
            r"first is on data row 81\.",
        ),
        (
            lambda t: t.assign(age=t["age"].replace("0", "-0")),
            r"ages \['-0'\] that are not whole numbers written in digits; the "
            r"first is on data row 1\.",
        ),
        # The open 100+ already holds everyone 100 and over.
        (
            lambda t: pd.concat([t, t[t["age"] == "100+"].assign(age="101")]),
            r"numeric ages \['101'\] at or above its open top age '100\+'",
        ),
        (lambda t: t[t["age"] != "100+"], r"one open top age .* it has \[\]"),
        (
            lambda t: t.assign(age=t["age"].replace("99", "99+")),
            r"one open top age .* it has \['99\+', '100\+'\]",
        ),
        (
            lambda t: t.assign(sex=np.where(t.index == 3, "Male", t["sex"])),
            r"unknown sex codes \['Male'\]",
        ),
        (
            lambda t: t.assign(sex=np.where(t.index == 3, None, t["sex"])),
            r"unknown sex codes \['nan'\]",
        ),
        # A missing row would shrink its cell's count without failing: 2025
        # without its 100+ rows, then without one married woman aged 15.
        (
            lambda t: t[~((t["year"] == 2025) & (t["age"] == "100+"))],
            r"no row for \(year, age, sex, marital\) "
            r"\(2025, '100\+', 'female', 'single'\).* \(8 of 1616 rows missing\)",
        ),
        (
            lambda t: t[
                ~(
                    (t["year"] == 2025)
                    & (t["age"] == "15")
                    & (t["marital"] == "married")
                    & (t["sex"] == "female")
                )
            ],
            r"no row for \(year, age, sex, marital\) "
            r"\(2025, '15', 'female', 'married'\).* \(1 of 1616 rows missing\)",
        ),
        # Ranges are checked before the integer cast, which would wrap this
        # into a negative age (and the marital reader would drop it).
        (
            lambda t: t.assign(age=t["age"].replace("1", "10000000000000000000")),
            r"numeric ages \['10000000000000000000'\] at or above its open top "
            r"age '100\+'",
        ),
        # "1e19" casts to int64's least value on x86-64 but saturates to its
        # largest on arm64, where a reader that cast before its range checks
        # still refused it as at or above the open age: this case bit only on
        # x86-64. It is now refused as a label, before any parse or cast, on
        # every platform, and "1e1" above fails the old reader everywhere.
        (
            lambda t: t.assign(age=t["age"].replace("1", "1e19")),
            r"ages \['1e19'\] that are not whole numbers written in digits; the "
            r"first is on data row 9\.",
        ),
        (
            lambda t: t.assign(age=t["age"].replace("100+", "1e19+")),
            r"ages \['1e19\+'\] that are not whole numbers written in digits; "
            r"the first is on data row 801\.",
        ),
        (
            lambda t: t.assign(age=t["age"].replace("100+", "200+")),
            r"open top age \['200\+'\], above 150",
        ),
        (
            lambda t: t.assign(year=np.where(t.index == 0, 2400, t["year"])),
            r"years outside 1900 to 2300 \['2400'\]",
        ),
        (
            lambda t: t.assign(year=np.where(t.index == 0, 1e19, t["year"])),
            r"years \['1e\+19'\] that are not whole numbers written in digits; "
            r"the first is on data row 1\.",
        ),
    ],
)
@pytest.mark.parametrize("reader", [cbo_population_projection, cbo_marital_projection])
def test_cbo_reader_refuses_malformed_files(tmp_path, mutate, match, reader) -> None:
    path = tmp_path / "cbo.csv"
    mutate(_cbo_csv(path)).to_csv(path, index=False)
    with pytest.raises(ValueError, match=match):
        reader(path)


def test_cbo_reader_accepts_whole_number_keys_written_as_decimals(tmp_path) -> None:
    """A year or age written as ``2025.0`` or ``15.0`` is that whole number."""
    path = tmp_path / "cbo.csv"
    table = _cbo_csv(path)
    expected = cbo_population_projection(path).counts
    table.assign(
        year=table["year"].astype(float),
        age=table["age"].replace("15", "15.0"),
    ).to_csv(path, index=False)
    pd.testing.assert_frame_equal(cbo_population_projection(path).counts, expected)


def _with_cbo_count(table: pd.DataFrame, cells: dict) -> pd.DataFrame:
    """``table`` with each ``(year, age, sex, marital)`` row's count set to
    its value. The column becomes objects first, so text or a blank can sit
    among the numbers the CSV then writes."""
    table = table.copy()
    table["number_of_people"] = table["number_of_people"].astype(object)
    for (year, age, sex, marital), value in cells.items():
        rows = (
            table["year"].eq(year)
            & table["age"].eq(age)
            & table["sex"].eq(sex)
            & table["marital"].eq(marital)
        )
        assert rows.sum() == 1
        table.loc[rows, "number_of_people"] = value
    return table


def _cbo_count_message(shown: str, key: tuple) -> str:
    """The refusal's pattern: ``shown`` is a pattern, ``key`` literal."""
    return (
        "CBO SS-area population file has "
        + shown
        + re.escape(
            f" for (year, age, sex, marital) {key}; every count a reader sums "
            "must be a finite, non-negative number"
        )
    )


@pytest.mark.parametrize(
    "value, shown",
    [
        # A float cast refused it with pandas' own error, naming no row.
        ("12x", r"count '12x'"),
        # A sum would skip a blank, shrinking its cell. pandas reads NA and
        # null (among its missing-value markers) as blank too.
        ("", "a blank count"),
        ("NA", "a blank count"),
        ("null", "a blank count"),
        ("inf", r"count 'inf'"),
        # Past float64's largest value: pandas keeps the text or reads it as
        # inf, and either is refused.
        ("1e400", r"count '(?:1e400|inf)'"),
        # A sum would let it cancel another row's count in a pooled cell.
        (-5, r"count '-5\.0'"),
    ],
)
@pytest.mark.parametrize("reader", [cbo_population_projection, cbo_marital_projection])
def test_cbo_readers_refuse_a_bad_count_naming_its_row(
    tmp_path, reader, value, shown
) -> None:
    path = tmp_path / "ss_area_population_2026-01.csv"
    table = _cbo_csv(path)
    # The valid fixture loads, every count of the ages the reader keeps.
    result = reader(path)
    marital = reader is cbo_marital_projection
    projection = result.projection if marital else result
    lowest = MARITAL_AGE_BANDS[0] if marital else 0
    kept = table["year"].eq(2025) & table["age"].str.rstrip("+").astype(int).ge(lowest)
    assert projection.total(2025) == pytest.approx(
        table.loc[kept, "number_of_people"].sum()
    )
    key = (2025, "40", "male", "married")
    _with_cbo_count(table, {key: value}).to_csv(path, index=False)
    with pytest.raises(ValueError, match=_cbo_count_message(shown, key)):
        reader(path)


@pytest.mark.parametrize("reader", [cbo_population_projection, cbo_marital_projection])
def test_cbo_readers_refuse_an_all_boolean_count_column(tmp_path, reader) -> None:
    """pandas reads a column of True and False as Booleans, which the old
    float cast read as counts of 1 and 0 without failing."""
    path = tmp_path / "ss_area_population_2026-01.csv"
    table = _cbo_csv(path)
    table.assign(number_of_people=table.index % 2 == 0).to_csv(path, index=False)
    first = (2024, "0", "female", "single")
    with pytest.raises(ValueError, match=_cbo_count_message("count 'True'", first)):
        reader(path)


@pytest.mark.parametrize("reader", [cbo_population_projection, cbo_marital_projection])
def test_cbo_readers_name_the_first_bad_count(tmp_path, reader) -> None:
    """2024's rows come before 2025's, so its negative count is named first."""
    path = tmp_path / "ss_area_population_2026-01.csv"
    table = _cbo_csv(path)
    bad = {
        (2025, "40", "male", "married"): "12x",
        (2024, "99", "female", "divorced"): -1,
    }
    _with_cbo_count(table, bad).to_csv(path, index=False)
    first = (2024, "99", "female", "divorced")
    with pytest.raises(ValueError, match=_cbo_count_message("count '-1'", first)):
        reader(path)


@pytest.mark.parametrize(
    "reader, write, name",
    [
        (cbo_population_projection, _cbo_csv, "ss_area_population_2026-01.csv"),
        (cbo_marital_projection, _cbo_csv, "ss_area_population_2026-01.csv"),
        (ssa_population_projection, _ssa_marital_csv, "SSPopJul_TR2024.csv"),
        (ssa_marital_projection, _ssa_marital_csv, "SSPopJul_TR2024.csv"),
    ],
)
def test_readers_parse_a_buffer_of_the_files_bytes_under_its_label(
    tmp_path, reader, write, name
) -> None:
    """A caller that checked a file's bytes against a pinned digest parses
    those same bytes, never the path again; ``label`` names the file in the
    source. A buffer has no name of its own, so it needs one."""
    path = tmp_path / name
    write(path)
    data = path.read_bytes()

    def projection(result):
        return getattr(result, "projection", result)

    from_path = projection(reader(path))
    from_bytes = projection(reader(io.BytesIO(data), label=name))
    pd.testing.assert_frame_equal(from_bytes.counts, from_path.counts)
    assert from_bytes.source == from_path.source
    assert name in from_bytes.source
    renamed = projection(reader(path, label="pinned.csv"))
    assert "pinned.csv" in renamed.source and name not in renamed.source
    with pytest.raises(ValueError, match="needs label="):
        reader(io.BytesIO(data))


def test_readers_refuse_an_age_cut_above_the_files_open_top_age(tmp_path) -> None:
    """Both files end in an open top age (100 and over); a cut above it would
    leave the frame's oldest persons in no cell."""
    cbo = tmp_path / "ss_area_population_2026-01.csv"
    _cbo_csv(cbo)
    ssa = tmp_path / "SSPopJul_TR2024.csv"
    _ssa_marital_csv(ssa)
    with pytest.raises(ValueError, match="age_top 101 is above the top age 100"):
        cbo_population_projection(cbo, age_top=101)
    with pytest.raises(ValueError, match="age_top 101 is above the top age 100"):
        ssa_population_projection(ssa, age_top=101)
    with pytest.raises(ValueError, match="band edge 105 is above the top age 100"):
        cbo_marital_projection(cbo, age_bands=(15, 65, 105))
    with pytest.raises(ValueError, match="band edge 105 is above the top age 100"):
        ssa_marital_projection(ssa, age_bands=(15, 65, 105))
    # The open top age itself is a valid cut.
    assert (
        cbo_population_projection(cbo, age_top=100).for_year(2025)["age"].max() == 100
    )
    assert (
        ssa_population_projection(ssa, age_top=100).for_year(2025)["age"].max() == 100
    )


# Column groups: members of one national total share one pooled factor.

GROUP_GROWTH = {2025: 1.08, 2026: 1.20}


def _benefit_columns(frame: Frame) -> Frame:
    """Three benefit types on the banded frame: two person columns that
    reweighting moves in opposite directions, one household column."""
    person = frame.person
    old = person["age"] >= 65
    working = (person["age"] >= 25) & (person["age"] < 65)
    household = frame.table("household")
    return frame.with_columns(
        "person",
        retirement=np.where(old, 20_000.0, 0.0),
        disability=np.where(working & (person["person_id"] % 7 == 0), 15_000.0, 0.0),
    ).with_columns(
        "household",
        survivors=np.where(household["household_id"] % 5 == 0, 9_000.0, 0.0),
    )


def _benefit_series(frame: Frame) -> tuple[SeriesProjection, dict[str, str]]:
    series, mapping = _series(frame)
    totals = dict(series.totals)
    totals["ss"] = {
        BASE_YEAR: 1.0e9,
        **{year: 1.0e9 * growth for year, growth in GROUP_GROWTH.items()},
    }
    mapping = {
        **mapping,
        "retirement": "ss",
        "disability": "ss",
        "survivors": "ss",
    }
    return SeriesProjection(totals=totals, indices=series.indices), mapping


def _weighted_total(frame: Frame, column: str) -> float:
    entity = frame.column_entity(column)
    return float(
        np.dot(frame.resolve_weights(entity).values, frame.table(entity)[column])
    )


@pytest.fixture(scope="module")
def grouped():
    frame, projection = _banded()
    frame = _benefit_columns(frame)
    series, mapping = _benefit_series(frame)
    options = dict(
        base_year=BASE_YEAR,
        years=(2025, 2026),
        demographics=projection,
        series=series,
        column_series=mapping,
        method=RAKING,
        min_weight_ratio=0.8,
        max_weight_ratio=1.5,
    )
    per_column = static_aging(frame, **options)
    pooled = static_aging(
        frame,
        **options,
        column_groups={"social_security": ("retirement", "disability", "survivors")},
    )
    return frame, per_column, pooled


def test_a_column_group_grows_its_members_sum_by_the_series(grouped) -> None:
    frame, _, pooled = grouped
    members = ("retirement", "disability", "survivors")
    base_sum = sum(_weighted_total(frame, column) for column in members)
    for projection in pooled.years:
        factors = projection.factors
        assert len({factors[column] for column in members}) == 1
        aged = pooled.frame_for(frame, projection.year)
        year_sum = sum(_weighted_total(aged, column) for column in members)
        assert year_sum == pytest.approx(
            base_sum * GROUP_GROWTH[projection.year], rel=1e-12
        )
        (group,) = projection.column_groups
        assert group.name == "social_security"
        assert group.columns == members
        assert group.series == "ss"
        assert group.growth == pytest.approx(GROUP_GROWTH[projection.year])
        assert group.factor == factors["retirement"]
        assert group.base_positive == pytest.approx(base_sum, rel=1e-12)
        assert group.base_negative == 0.0 and group.aged_negative == 0.0
        assert group.factor == pytest.approx(
            group.growth * group.base_positive / group.aged_positive, rel=1e-15
        )


def test_the_pooled_factor_lies_between_the_members_own_factors(grouped) -> None:
    """The pooled factor is a weighted mediant of the members' own factors:
    it moves money toward the members the reweighting disfavoured."""
    frame, per_column, pooled = grouped
    members = ("retirement", "disability", "survivors")
    for year in (2025, 2026):
        own = [per_column.year(year).factors[column] for column in members]
        shared = pooled.year(year).factors["retirement"]
        assert min(own) <= shared <= max(own)
        # The 65-and-over cells grow, so retirement's own factor is the lowest
        # and the pooled factor sits strictly above it.
        assert own[0] == min(own) < shared
        aged = pooled.frame_for(frame, year)
        growth = _weighted_total(aged, "retirement") / _weighted_total(
            frame, "retirement"
        )
        assert growth > GROUP_GROWTH[year]


def test_a_column_group_leaves_weights_and_other_factors_alone(grouped) -> None:
    _, per_column, pooled = grouped
    assert per_column.year(2026).column_groups == ()
    for year in (2025, 2026):
        assert np.array_equal(
            pooled.year(year).weights.values, per_column.year(year).weights.values
        )
        assert (
            pooled.year(year).factors["employment_income"]
            == per_column.year(year).factors["employment_income"]
        )
        assert (
            pooled.year(year).factors["rent"] == per_column.year(year).factors["rent"]
        )


def test_a_borrower_takes_the_group_factor_and_adds_nothing_to_its_totals(
    grouped,
) -> None:
    """A column that only borrows the series, such as a lagged amount, takes
    the members' factor; the factor and totals are the group's without it."""
    frame, _, pooled = grouped
    frame = frame.with_columns(
        "person", lagged=0.5 * frame.table("person")["retirement"] + 100.0
    )
    series, mapping = _benefit_series(frame)
    members = ("retirement", "disability", "survivors")
    borrowed = static_aging(
        frame,
        base_year=BASE_YEAR,
        years=(2025, 2026),
        demographics=_banded()[1],
        series=series,
        column_series={**mapping, "lagged": "ss"},
        method=RAKING,
        min_weight_ratio=0.8,
        max_weight_ratio=1.5,
        column_groups={"social_security": ColumnGroup(members, ("lagged",))},
    )
    for year in (2025, 2026):
        projection = borrowed.year(year)
        (group,) = projection.column_groups
        (plain,) = pooled.year(year).column_groups
        assert (group.columns, group.borrowers) == (members, ("lagged",))
        assert group.factor == plain.factor
        assert (group.base_positive, group.aged_positive) == (
            plain.base_positive,
            plain.aged_positive,
        )
        assert projection.factors["lagged"] == group.factor
        assert group.to_dict()["borrowers"] == ["lagged"]
        aged = borrowed.frame_for(frame, year)
        np.testing.assert_allclose(
            aged.table("person")["lagged"],
            frame.table("person")["lagged"] * group.factor,
            rtol=1e-15,
        )


def test_group_factor_matches_a_hand_computed_pooled_factor() -> None:
    """Two person columns and one household column, weights by hand."""
    from microcosm.calibrate.static_aging import _group_factor
    from microcosm.frame import MassChange

    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": [1, 2, 3],
                    "person_household_id": [1, 1, 2],
                    "a": [100.0, 0.0, 50.0],
                    "b": [0.0, 30.0, 10.0],
                }
            ),
            "household": pd.DataFrame({"household_id": [1, 2], "c": [20.0, 0.0]}),
        },
        SCHEMA,
        {"household": Weights(np.array([2.0, 4.0]), WeightKind.CALIBRATED)},
    )
    aged = frame.with_weights(
        "household",
        Weights(np.array([3.0, 4.0]), WeightKind.CALIBRATED),
        mass=MassChange(factor=None, reason="test demographic change"),
    )
    series = SeriesProjection(totals={"ss": {2024: 10.0, 2025: 11.0}})
    group = _group_factor("g", ("a", "b", "c"), aged, frame, 2024, 2025, series, "ss")
    # Persons take their household's weight: base 2, 2, 4; year 3, 3, 4.
    base = 2 * 100 + 4 * 50 + 2 * 30 + 4 * 10 + 2 * 20
    year = 3 * 100 + 4 * 50 + 3 * 30 + 4 * 10 + 3 * 20
    assert (group.base_positive, group.aged_positive) == (base, year)
    assert group.factor == pytest.approx(1.1 * base / year, rel=1e-15)
    assert group.to_dict() == {
        "name": "g",
        "columns": ["a", "b", "c"],
        "borrowers": [],
        "series": "ss",
        "growth": pytest.approx(1.1),
        "factor": pytest.approx(1.1 * base / year),
        "base_positive": base,
        "base_negative": 0.0,
        "aged_positive": year,
        "aged_negative": 0.0,
    }


def test_a_mixed_sign_group_scales_each_pooled_sign_by_the_growth() -> None:
    from microcosm.calibrate.static_aging import _group_factor
    from microcosm.frame import MassChange, SignedScale

    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": [1, 2],
                    "person_household_id": [1, 2],
                    "gains": [100.0, 0.0],
                    "net": [40.0, -80.0],
                }
            ),
            "household": pd.DataFrame({"household_id": [1, 2]}),
        },
        SCHEMA,
        {"household": Weights(np.ones(2), WeightKind.CALIBRATED)},
    )
    aged = frame.with_weights(
        "household",
        Weights(np.array([1.0, 3.0]), WeightKind.CALIBRATED),
        mass=MassChange(factor=None, reason="test demographic change"),
    )
    series = SeriesProjection(totals={"total": {2024: 1.0, 2025: 1.25}})
    group = _group_factor(
        "g", ("gains", "net"), aged, frame, 2024, 2025, series, "total"
    )
    assert isinstance(group.factor, SignedScale)
    # Positive amounts: 100 and 40, both on household 1 (weight 1 then 1).
    assert group.factor.positive == pytest.approx(1.25 * 140 / 140)
    # Losses: -80 on household 2 (weight 1 then 3).
    assert group.factor.negative == pytest.approx(1.25 * -80 / -240)
    assert group.to_dict()["factor"] == {
        "positive": group.factor.positive,
        "negative": group.factor.negative,
    }


def _one_member_group(value: float, weight: float, aged: float, growth: float):
    """One person column ``a`` holding ``value`` on one household, weighted
    ``weight`` in 2024 and ``aged`` in 2025, under a series growing by
    ``growth``."""
    from microcosm.frame import MassChange

    frame = Frame(
        {
            "person": pd.DataFrame(
                {"person_id": [1], "person_household_id": [1], "a": [value]}
            ),
            "household": pd.DataFrame({"household_id": [1]}),
        },
        SCHEMA,
        {"household": Weights(np.array([weight]), WeightKind.CALIBRATED)},
    )
    year = frame.with_weights(
        "household",
        Weights(np.array([aged]), WeightKind.CALIBRATED),
        mass=MassChange(factor=None, reason="test demographic change"),
    )
    series = SeriesProjection(totals={"ss": {2024: 1.0, 2025: growth}})
    return year, frame, series


@pytest.mark.parametrize(
    "value, weight, aged, growth, factor, miss",
    [
        # One member amount of 1e20, weights 1 -> 1.5, growth 5e-324: the
        # totals and g B are normal, but g B / A rounds up to 5e-324, which
        # carries the year's total to 7.41e-304 against g B = 4.94e-304.
        (1e20, 1.0, 1.5, 5e-324, "5e-324", "0.5"),
        # B = A = 2 ** -1022 and g the next float above 2 ** -53: g B rounds
        # to 2 ** -1074, so the quotient is 2 ** -52, nearly twice g.
        (
            2.0**-1022,
            1.0,
            1.0,
            float(np.nextafter(2.0**-53, 1.0)),
            "2.220446049250313e-16",
            "1",
        ),
    ],
)
def test_a_group_factor_rounded_into_the_subnormals_is_refused(
    value, weight, aged, growth, factor, miss
) -> None:
    """r2 of microcosm#1965, P0 1: both of the review's inputs."""
    from microcosm.calibrate.static_aging import _group_factor

    year, frame, series = _one_member_group(value, weight, aged, growth)
    with pytest.raises(
        ValueError,
        match=rf"Column group 'g''s positive factor {factor} in 2025 misses by "
        rf"a relative {miss}: times its weighted total",
    ):
        _group_factor("g", ("a",), year, frame, 2024, 2025, series, "ss")


def test_a_group_whose_scaled_amounts_round_to_zero_is_refused() -> None:
    """r2 of microcosm#1965, P0 2: an amount of ``2 ** -1022`` on an
    unchanged weight of ``2 ** 54`` under growth ``2 ** -53``. The totals,
    ``g B`` and the factor ``2 ** -53`` are normal and exact, but the scaled
    amount ``2 ** -1075`` rounds to 0, so the year's weighted total would be
    0 against ``g B = 2 ** -1021``."""
    from microcosm.calibrate.static_aging import _group_factor

    year, frame, series = _one_member_group(2.0**-1022, 2.0**54, 2.0**54, 2.0**-53)
    with pytest.raises(
        ValueError,
        match=r"Column group 'g''s positive members, scaled by its factor "
        r"1\.1102230246251565e-16, total 0\.0 under the 2025 weights",
    ):
        _group_factor("g", ("a",), year, frame, 2024, 2025, series, "ss")


def test_an_all_zero_group_keeps_its_values_and_still_checks_the_series() -> None:
    from microcosm.calibrate.static_aging import _group_factor

    frame = _frame(n_households=3)
    frame = frame.with_columns("person", a=0.0, b=0.0)
    valid = SeriesProjection(totals={"ss": {2024: 1.0, 2025: 1.1}})
    group = _group_factor("g", ("a", "b"), frame, frame, 2024, 2025, valid, "ss")
    assert group.factor == 1.0
    missing = SeriesProjection(totals={"ss": {2024: 1.0}})
    with pytest.raises(KeyError, match="no value for 2025"):
        _group_factor("g", ("a", "b"), frame, frame, 2024, 2025, missing, "ss")


def test_a_group_refuses_borrowers_it_cannot_lend_one_factor_to() -> None:
    from microcosm.calibrate.static_aging import _group_factor

    frame = _frame(n_households=3)
    series = SeriesProjection(totals={"ss": {2024: 1.0, 2025: 1.1}})

    def factor(**columns):
        group = frame.with_columns("person", **columns)
        return _group_factor(
            "g",
            ("a", "b"),
            group,
            group,
            2024,
            2025,
            series,
            "ss",
            borrowers=("lagged",),
        )

    # All-zero members have no factor to lend to a borrower that holds values.
    with pytest.raises(ValueError, match="'g' has no weighted support in 2025"):
        factor(a=0.0, b=0.0, lagged=100.0)
    assert factor(a=0.0, b=0.0, lagged=0.0).factor == 1.0
    # A mixed-sign group's factor has two scales; a borrower takes one.
    with pytest.raises(ValueError, match="both signs in 2025"):
        factor(a=100.0, b=-50.0, lagged=50.0)


def _single_person_frames(
    base: list[float], year: list[float], **person_columns: list[float]
) -> tuple[Frame, Frame]:
    """A frame of one-person households with the base household weights
    ``base``, and the same frame under the year's weights ``year``."""
    from microcosm.frame import MassChange

    ids = list(range(1, len(base) + 1))
    frame = Frame(
        {
            "person": pd.DataFrame(
                {"person_id": ids, "person_household_id": ids, **person_columns}
            ),
            "household": pd.DataFrame({"household_id": ids}),
        },
        SCHEMA,
        {"household": Weights(np.array(base), WeightKind.CALIBRATED)},
    )
    aged = frame.with_weights(
        "household",
        Weights(np.array(year), WeightKind.CALIBRATED),
        mass=MassChange(factor=None, reason="test demographic change"),
    )
    return frame, aged


#: The series every support and range test follows: growth 1.1 to 2025.
_GROWING = SeriesProjection(totals={"ss": {2024: 1.0, 2025: 1.1}})


def test_member_values_on_zero_weights_give_no_factor_to_lend() -> None:
    """Sol review r1 of #1965: members [100, 0], a borrower [0, 100], weights
    [0, 1] then [0, 2]. The member value sits on a zero weight in both years,
    so both pooled totals are 0 and the members have no factor to lend,
    although their raw values are not all zero."""
    from microcosm.calibrate.static_aging import _group_factor

    frame, aged = _single_person_frames(
        [0.0, 1.0], [0.0, 2.0], a=[100.0, 0.0], lagged=[0.0, 100.0]
    )
    with pytest.raises(
        ValueError,
        match=r"Column group 'g' has no weighted support in 2025: .* its "
        r"borrowers \['lagged'\] hold values",
    ):
        _group_factor(
            "g", ("a",), aged, frame, 2024, 2025, _GROWING, "ss", borrowers=("lagged",)
        )
    # With nothing to lend, the members keep factor 1, as one column with no
    # weighted support does: their weighted total is 0 in both years.
    alone = _group_factor("g", ("a",), aged, frame, 2024, 2025, _GROWING, "ss")
    assert alone.factor == 1.0
    assert (alone.base_positive, alone.aged_positive) == (0.0, 0.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_totals_that_underflow_give_a_column_its_factor_and_refuse_a_receipt(
    sign,
) -> None:
    """Sol review r1 of #1965: an amount of 1e-300 on weights 1e-100, then
    2e-100, under growth 1.1. Each weighted amount (1e-400) underflows to 0,
    yet the record has support in both years: a column's factor is
    1.1 * 1e-400 / 2e-400 = 0.55, not 1 [I]. A group's receipt would record
    those totals as 0 beside that factor, and ``g * B / A`` recomputed from
    it would divide by zero (the r1 fix verifiers on #1965), so the group
    raises, naming itself, its totals and the year, as it does on overflow."""
    from microcosm.calibrate.static_aging import (
        _component_factor,
        _factors,
        _group_factor,
    )

    amount = sign * 1e-300
    assert _component_factor(
        np.array([amount]), np.array([1e-100]), np.array([2e-100]), 1.1, "a"
    ) == pytest.approx(0.55, rel=1e-15)
    frame, aged = _single_person_frames([1e-100], [2e-100], a=[amount])
    assert _factors(aged, frame, 2024, 2025, _GROWING, {"a": "ss"})[
        "a"
    ] == pytest.approx(0.55, rel=1e-15)
    held = "positive" if sign > 0 else "negative"
    with pytest.raises(
        ValueError,
        match=rf"Column group 'g''s weighted totals \['aged_{held}', "
        rf"'base_{held}'\] underflow float64 in 2025: each has weighted support",
    ):
        _group_factor("g", ("a",), aged, frame, 2024, 2025, _GROWING, "ss")
    # Support in the base year alone has no positive factor, underflow or not.
    with pytest.raises(ValueError, match=r"Column 'a' .*zero weighted support in 2025"):
        _component_factor(
            np.array([amount]), np.array([1e-100]), np.array([0.0]), 1.1, "a", year=2025
        )


def test_totals_that_overflow_give_a_column_its_factor_and_refuse_a_receipt() -> None:
    """1e200 on weights 1e200, then 2e200: each weighted amount overflows to
    infinity. The shifted totals still give the factor, 1.1 / 2; a group's
    receipt cannot record an infinite total, so the group raises."""
    from microcosm.calibrate.static_aging import _component_factor, _group_factor

    # The plain products overflow by design; numpy's warning says nothing new.
    with np.errstate(over="ignore"):
        assert _component_factor(
            np.array([1e200]), np.array([1e200]), np.array([2e200]), 1.1, "a"
        ) == pytest.approx(0.55, rel=1e-15)
        frame, aged = _single_person_frames([1e200], [2e200], a=[1e200])
        with pytest.raises(
            ValueError,
            match=r"Column group 'g''s weighted totals \['aged_positive', "
            r"'base_positive'\] overflow float64 in 2025",
        ):
            _group_factor("g", ("a",), aged, frame, 2024, 2025, _GROWING, "ss")


def test_peaks_on_different_records_can_leave_the_shift_subnormal_and_raise() -> None:
    """A known refusal that fails closed (docs/static-aging.md, income and
    losses). The weight peak sits on one record and the value peak on the
    other. The true totals are 1e-310 * 1 + 1 * 1e-310 = 2e-310 and
    1e-310 * 2 + 1 * 2e-310 = 4e-310, so a factor exists, 1.1 * 0.5 = 0.55
    [I]. But the one weight shift (2**-2, from the peak 2.0) and the one value
    shift (2**-1, from the peak 1.0) leave every product subnormal: about
    0.25 * 5e-311 = 1.25e-311 in the base year and 2.5e-311 in the year [I].
    A larger shift would bring the totals into range, yet the year raises,
    naming the column and the year, rather than read a factor from totals
    that lost digits; none is lent."""
    from microcosm.calibrate.static_aging import _component_factor

    with pytest.raises(
        ValueError,
        match=r"Column 'a''s weighted totals in 2025 are not normal float64",
    ):
        _component_factor(
            np.array([1e-310, 1.0]),
            np.array([1.0, 1e-310]),
            np.array([2.0, 2e-310]),
            1.1,
            "a",
            year=2025,
        )


@pytest.mark.parametrize("seed", range(4))
def test_ordinary_factors_stay_the_plain_quotient_to_the_bit(seed) -> None:
    """With normal weighted totals the factor is ``growth * base / aged`` on
    the plain float64 sums, bit for bit, one sign at a time and per column:
    the support reading and the rescaling run only when a total is zero,
    subnormal or infinite. A one-member group takes that same factor to the
    bit, and its receipt's range checks pass these normal totals and record
    them unchanged."""
    from microcosm.calibrate.static_aging import (
        _component_factor,
        _factors,
        _group_factor,
    )
    from microcosm.frame import SignedScale

    rng = np.random.default_rng(seed)
    size = 200
    held = rng.choice([0.0, 1.0], size, p=[0.3, 0.7])
    amounts = rng.lognormal(9.0, 1.5, size) * held
    base_w = rng.uniform(0.5, 500.0, size)
    year_w = base_w * rng.uniform(0.5, 1.5, size)
    growth = 1.0 + float(rng.uniform(0.0, 0.3))

    def plain(values: np.ndarray, base: np.ndarray, year: np.ndarray) -> float:
        # The expression the factor was always computed by.
        return growth * float((base * values).sum()) / float((year * values).sum())

    for sign in (1.0, -1.0):
        values = sign * amounts
        factor = _component_factor(values, base_w, year_w, growth, "a", year=2025)
        assert factor == plain(values, base_w, year_w)
    signed = amounts * rng.choice([-1.0, 1.0], size)
    frame, aged = _single_person_frames(
        list(base_w), list(year_w), one_sign=list(amounts), mixed=list(signed)
    )
    series = SeriesProjection(totals={"ss": {2024: 1.0, 2025: growth}})
    factors = _factors(
        aged, frame, 2024, 2025, series, {"one_sign": "ss", "mixed": "ss"}
    )
    assert factors["one_sign"] == plain(amounts, base_w, year_w)
    positive, negative = signed > 0, signed < 0
    assert factors["mixed"] == SignedScale(
        positive=plain(signed[positive], base_w[positive], year_w[positive]),
        negative=plain(signed[negative], base_w[negative], year_w[negative]),
    )
    for column, values in (("one_sign", amounts), ("mixed", signed)):
        group = _group_factor("g", (column,), aged, frame, 2024, 2025, series, "ss")
        assert group.factor == factors[column]
        held = values > 0
        assert group.base_positive == float((base_w[held] * values[held]).sum())
        assert group.aged_positive == float((year_w[held] * values[held]).sum())


@pytest.mark.parametrize(
    "year_weights, stored_sum, factor, sum_total",
    [
        # Sol review r1 of #1965: the sum's extra 100 sits on the record the
        # new weights favour less, so it falls short of the series:
        # 1.2 * 100 / 200 = 0.6, and 0.6 * (2 * 100 + 100) = 180 < 240 [I].
        ([2.0, 1.0], [100.0, 100.0], 0.6, 180.0),
        # verify-R1a-contract on #1965: the same sum, its extra 100 on the
        # record the new weights favour more, overshoots the series:
        # 1.2 * 100 / 100 = 1.2, and 1.2 * (100 + 2 * 100) = 360 > 240 [I].
        ([1.0, 2.0], [100.0, 100.0], 1.2, 360.0),
        # An ordinary sum that holds exactly the member grows by the series:
        # 1.2 * 100 = 120 [I].
        ([1.0, 2.0], [100.0, 0.0], 1.2, 120.0),
    ],
)
def test_a_borrowed_sum_grows_by_its_own_ratio_over_the_members(
    year_weights, stored_sum, factor, sum_total
) -> None:
    """A borrower's weighted total grows by ``g * (A_b / B_b) / (A / B)``:
    by ``g`` when it holds exactly the members' sum, and above or below
    ``g`` when it also holds a part no member stores. The factor is the
    members' plain quotient to the bit; the borrower never enters it."""
    from microcosm.calibrate.static_aging import _group_factor

    member = np.array([100.0, 0.0])
    held = np.array(stored_sum)
    base_w, year_w = np.array([1.0, 1.0]), np.array(year_weights)
    frame, aged = _single_person_frames(
        list(base_w), year_weights, a=list(member), total=stored_sum
    )
    series = SeriesProjection(totals={"ss": {2024: 1.0, 2025: 1.2}})
    group = _group_factor(
        "g", ("a",), aged, frame, 2024, 2025, series, "ss", borrowers=("total",)
    )
    base_m, aged_m = float(base_w @ member), float(year_w @ member)
    assert group.factor == 1.2 * base_m / aged_m
    assert group.factor == pytest.approx(factor, rel=1e-15)
    base_s, aged_s = float(base_w @ held), float(year_w @ held)
    grown = group.factor * aged_s
    assert grown == pytest.approx(sum_total, rel=1e-15)
    assert grown / base_s == pytest.approx(
        1.2 * (aged_s / base_s) / (aged_m / base_m), rel=1e-15
    )
    # Of these three, only the sum that holds exactly the member grows by the
    # series; the other two miss it, one below and one above.
    exact = list(held) == list(member)
    assert (grown == pytest.approx(1.2 * base_s, rel=1e-15)) == exact


@pytest.mark.parametrize(
    "groups, match",
    [
        ({"": ("retirement",)}, "non-empty string name"),
        ({"g": "retirement"}, "not a single string"),
        ({"g": ()}, "no member columns"),
        ({"g": ("retirement", "retirement")}, "lists a column twice"),
        ({"g": ("retirement", "benefit")}, "without a mapped series"),
        (
            {"g": ("retirement",), "h": ("retirement", "disability")},
            "one group only",
        ),
        ({"g": ("retirement", "employment_income")}, "different series"),
        ({"g": ("rent",)}, "follows index"),
        (
            {"g": ColumnGroup(("retirement", "disability"), "survivors")},
            "its borrowers, not a single string",
        ),
        (
            {"g": ColumnGroup(("retirement", "disability"), ("disability",))},
            "lists a column twice",
        ),
        (
            {
                "g": ColumnGroup(
                    ("retirement", "disability", "survivors"), ("employment_income",)
                )
            },
            r"borrowers \['employment_income'\] do not follow its series 'ss'",
        ),
        (
            {"g": ("retirement", "disability"), "h": ("survivors",)},
            "a series has one group",
        ),
        (
            {"g": ("retirement", "disability")},
            r"Columns \['survivors'\] follow 'ss'.*member or a borrower",
        ),
    ],
)
def test_column_groups_are_checked_before_any_work(groups, match, monkeypatch) -> None:
    module = importlib.import_module("microcosm.calibrate.static_aging")

    def no_calibration(*args, **kwargs):
        raise AssertionError("calibration ran before the column groups were checked")

    monkeypatch.setattr(module, "bounded_raking", no_calibration)
    monkeypatch.setattr(module, "calibrate", no_calibration)
    frame, projection = _banded()
    frame = _benefit_columns(frame)
    series, mapping = _benefit_series(frame)
    with pytest.raises(ValueError, match=match):
        static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(2025,),
            demographics=projection,
            series=series,
            column_series=mapping,
            method=RAKING,
            column_groups=groups,
        )
