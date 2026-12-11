"""Behavioral contracts for the static-aging backcast harness.

Synthetic frames only. Each case builds actuals whose true growth is known,
so the scorecard's verdict can be checked against arithmetic:

* a demographic shift that uniform growth misses and reweighting recovers;
* recipient growth within demographic cells, which a demographics-only
  reweight leaves to the amount factor (right total, low count, high
  average), and which an added recipient margin recovers;
* targeting tied to the series a method fits, so a benchmark from another
  series stays evidence;
* a survey-to-survey backcast, where a known-wrong method must lose;
* fail-closed refusals: a missing or non-positive actual, a year mismatch, a
  period-type or series mismatch, a method that does not stamp its year, a
  person outside every fitted cell, a filter column with missing values.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from microcosm.calibrate.backcast import (
    AMOUNT,
    AVERAGE,
    COUNT,
    DEMOGRAPHICS_INPUT,
    FORECAST,
    HELD_OUT,
    MEASUREMENT_RTOL,
    MIXED,
    OUTTURN,
    POPULATION_INPUT,
    PROJECTION,
    REALIZED,
    SAME_SERIES_GROWTH_RTOL,
    TARGETED,
    Actual,
    ActualSet,
    BackcastInputError,
    Filter,
    MethodOutput,
    ProjectionInputs,
    ProjectionMethod,
    Quantity,
    Source,
    _log_growth,
    _shows_fit,
    actuals_from_frame,
    backcast,
    backcast_markdown,
    backcast_report,
    measure_quantity,
    static_aging_method,
    uniform_growth,
)
from microcosm.calibrate.static_aging import DemographicProjection, SeriesProjection
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

BASE, TARGET = 2023, 2024
SCHEMA = EntitySchema(group_entities=("household",))
SOURCE = Source(
    url="https://example.gov/actuals.html",
    retrieved="2026-12-07",
    sha256="0" * 64,
    locator="synthetic table 1",
    publisher="synthetic",
)
BENEFIT = 12_000.0
#: The one series every synthetic actual and input comes from, unless a test
#: sets another to check that targeting follows the series.
SYNTHETIC = "synthetic.series"


def _frame(seed: int = 3, metadata: dict | None = None) -> Frame:
    """Single-person households: young (age 30) and old (age 70), both sexes.

    Seventy percent of old people receive a benefit, with dollar amounts
    varying by person. ``receives_benefit`` flags them.
    """
    rng = np.random.default_rng(seed)
    n = 400
    age = np.where(np.arange(n) < 240, 30, 70)
    is_female = rng.random(n) < 0.5
    receives = (age == 70) & (rng.random(n) < 0.7)
    benefit = np.where(receives, BENEFIT * rng.uniform(0.6, 1.4, size=n), 0.0)
    person = pd.DataFrame(
        {
            "person_id": np.arange(n, dtype="int64"),
            "person_household_id": np.arange(n, dtype="int64"),
            "age": age,
            "is_female": is_female,
            "receives_benefit": receives,
            "benefit": benefit,
        }
    )
    household = pd.DataFrame({"household_id": np.arange(n, dtype="int64")})
    weights = rng.uniform(800, 1_200, size=n)
    return Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=weights, kind=WeightKind.CALIBRATED)},
        metadata=metadata,
    )


def _cells(frame: Frame, columns: tuple[str, ...]) -> pd.DataFrame:
    person = frame.person.copy()
    person["count"] = frame.resolve_weights("person").values
    return person.groupby(list(columns), as_index=False)["count"].sum()


def _demographics(
    frame: Frame,
    growth: dict,
    columns: tuple[str, ...] = ("age", "is_female"),
) -> DemographicProjection:
    """Base cells at the frame's own counts; target cells grown by ``growth``.

    ``growth`` maps a predicate over a cell row to a factor; the first match
    wins, and unmatched cells stay flat.
    """
    base = _cells(frame, columns)
    target = base.copy()
    factors = []
    for row in target.itertuples(index=False):
        record = row._asdict()
        factor = 1.0
        for predicate, value in growth.items():
            if predicate(record):
                factor = value
                break
        factors.append(factor)
    target["count"] = target["count"] * np.array(factors)
    base["year"], target["year"] = BASE, TARGET
    return DemographicProjection(
        counts=pd.concat([base, target]), cells=columns, source="synthetic"
    )


def _inputs(
    frame: Frame,
    demographics: DemographicProjection,
    *,
    population_growth: float,
    benefit_growth: float,
) -> ProjectionInputs:
    total = float(
        (frame.resolve_weights("person").values * frame.person["benefit"]).sum()
    )
    return ProjectionInputs(
        demographics=demographics,
        population={BASE: 1_000.0, TARGET: 1_000.0 * population_growth},
        series=SeriesProjection(
            totals={"benefit_total": {BASE: total, TARGET: total * benefit_growth}}
        ),
        column_series={"benefit": "benefit_total"},
        vintage=REALIZED,
        source="synthetic",
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids={"benefit_total": SYNTHETIC},
    )


RECIPIENTS = Quantity(
    name="benefit_recipients",
    family="synthetic",
    entity="person",
    metrics=(COUNT, AMOUNT, AVERAGE),
    amount_columns=("benefit",),
)
OLD = Quantity(
    name="people_65_plus",
    family="synthetic",
    entity="person",
    metrics=(COUNT,),
    filters=(Filter("age", low=65),),
    count_margin=("age", "is_female"),
)
#: One fitted cell (70, female): held out, like a count of several cells.
OLD_WOMEN = Quantity(
    name="women_65_plus",
    family="synthetic",
    entity="person",
    metrics=(COUNT,),
    filters=(Filter("age", low=65), Filter("is_female", values=(True,))),
    count_margin=("age", "is_female"),
)


def _actuals(
    frame: Frame,
    quantities,
    growth: dict[tuple[str, str], float],
    *,
    level: float = 1.1,
    period: str = "calendar_year",
    series: str = SYNTHETIC,
):
    """Base actuals at ``level`` times the frame's own values (a base error),
    target actuals at base actuals times the true growth per metric."""
    records = []
    for quantity in quantities:
        base = measure_quantity(frame, quantity)
        base_values = {m: base[m] * level for m in quantity.metrics}
        target_values = {
            m: base_values[m] * growth[(quantity.name, m)] for m in quantity.metrics
        }
        records.append(
            Actual(
                quantity.name,
                BASE,
                period,
                base_values,
                SOURCE,
                series=series,
                kind=OUTTURN,
            )
        )
        records.append(
            Actual(
                quantity.name,
                TARGET,
                period,
                target_values,
                SOURCE,
                series=series,
                kind=OUTTURN,
            )
        )
    return ActualSet(records)


def _row(result, method: str, quantity: str, metric: str) -> dict:
    table = result.table
    match = table[
        (table["method"] == method)
        & (table["quantity"] == quantity)
        & (table["metric"] == metric)
    ]
    assert len(match) == 1
    return match.iloc[0].to_dict()


STATIC = static_aging_method(epochs=600, max_weight_ratio=3.0)


@pytest.fixture(scope="module")
def demographic_shift():
    """Old cells grow 30%, young cells stay flat. Every old recipient keeps
    receiving and benefits rise 2% per recipient, so recipients grow 30%
    and the total grows 1.30 x 1.02."""
    frame = _frame()
    old_share = float(
        (frame.resolve_weights("person").values * (frame.person["age"] == 70)).sum()
        / frame.resolve_weights("person").values.sum()
    )
    population_growth = 1.0 + 0.30 * old_share
    demographics = _demographics(frame, {lambda r: r["age"] == 70: 1.30})
    inputs = _inputs(
        frame, demographics, population_growth=population_growth, benefit_growth=1.326
    )
    growth = {
        ("benefit_recipients", COUNT): 1.30,
        ("benefit_recipients", AMOUNT): 1.326,
        ("benefit_recipients", AVERAGE): 1.02,
        ("people_65_plus", COUNT): 1.30,
        ("women_65_plus", COUNT): 1.30,
    }
    actuals = _actuals(frame, (RECIPIENTS, OLD, OLD_WOMEN), growth)
    result = backcast(
        frame,
        base_year=BASE,
        target_year=TARGET,
        methods=(uniform_growth(), uniform_growth(per_capita=False), STATIC),
        inputs=inputs,
        quantities=(RECIPIENTS, OLD, OLD_WOMEN),
        actuals=actuals,
    )
    return result, population_growth


def test_uniform_growth_misses_a_demographic_shift(demographic_shift):
    result, population_growth = demographic_shift
    count = _row(result, "uniform_per_capita", "benefit_recipients", COUNT)
    # Every weight grows with total population, so recipients grow by it too.
    assert count["predicted_growth"] == pytest.approx(population_growth)
    assert count["growth_ratio"] == pytest.approx(population_growth / 1.30)
    assert count["role"] == HELD_OUT
    average = _row(result, "uniform_per_capita", "benefit_recipients", AVERAGE)
    # The per-capita factor carries the missed recipient growth into amounts.
    assert average["growth_ratio"] == pytest.approx(1.326 / population_growth / 1.02)
    assert average["growth_ratio"] > 1.05


def test_reweighting_recovers_a_demographic_shift(demographic_shift):
    result, _ = demographic_shift
    count = _row(result, "static_aging", "benefit_recipients", COUNT)
    average = _row(result, "static_aging", "benefit_recipients", AVERAGE)
    assert abs(count["log_growth_error"]) < 0.01
    assert abs(average["log_growth_error"]) < 0.01
    summary = result.summary().set_index(["method", "metric"])
    for metric in (COUNT, AVERAGE):
        assert (
            summary.loc[("static_aging", metric), "mean_abs_log_growth_error"]
            < summary.loc[("uniform_per_capita", metric), "mean_abs_log_growth_error"]
        )


def test_growth_scoring_separates_base_error_from_projection(demographic_shift):
    result, _ = demographic_shift
    row = _row(result, "static_aging", "people_65_plus", COUNT)
    # Actuals sit 10% above the frame in both years: a base error the level
    # ratio shows and the growth ratio ignores.
    assert row["level_ratio_base"] == pytest.approx(1 / 1.1)
    assert row["level_ratio"] == pytest.approx(1 / 1.1, rel=0.01)
    assert row["growth_ratio"] == pytest.approx(1.0, abs=0.01)


def test_rows_a_method_fits_are_tagged_targeted(demographic_shift):
    result, _ = demographic_shift
    # The 65+ women's count is one fitted cell and the 65+ count sums two.
    # Neither is targeted: a sum grows with the frame's composition, and a
    # cell's count is the count fitted only if the method keeps its persons,
    # which the frames cannot show. Both are marked.
    for quantity in ("people_65_plus", "women_65_plus"):
        row = _row(result, "static_aging", quantity, COUNT)
        assert row["role"] == HELD_OUT
        assert row["constituents_fitted"]
    for quantity in ("people_65_plus", "women_65_plus"):
        row = _row(result, "uniform_per_capita", quantity, COUNT)
        assert row["role"] == HELD_OUT
        assert not row["constituents_fitted"]
    # Totals are hit by construction under per-capita growth and static aging,
    # but not under full aggregate growth, which counts population twice.
    for method in ("uniform_per_capita", "static_aging"):
        row = _row(result, method, "benefit_recipients", AMOUNT)
        assert row["role"] == TARGETED
        assert row["growth_ratio"] == pytest.approx(1.0, abs=1e-6)
    aggregate = _row(result, "uniform_aggregate", "benefit_recipients", AMOUNT)
    assert aggregate["role"] == HELD_OUT
    assert aggregate["predicted_growth"] == pytest.approx(
        1.326
        * _row(result, "uniform_aggregate", "benefit_recipients", COUNT)[
            "predicted_growth"
        ]
    )
    summary = result.summary().set_index(["method", "metric"])
    assert summary.loc[("static_aging", COUNT), "n_targeted"] == 0
    assert summary.loc[("static_aging", COUNT), "n_held_out"] == 3
    # Two of the three held-out counts are of cells the method fits; the
    # summary says so, and uniform growth fits no cells.
    assert summary.loc[("static_aging", COUNT), "n_constituents_fitted"] == 2
    assert summary.loc[("uniform_per_capita", COUNT), "n_constituents_fitted"] == 0


def test_uniform_growth_targets_the_unfiltered_person_count():
    """Uniform growth scales every weight by the population input, so the
    total person count is fitted, not predicted; filtered counts are not."""
    frame, inputs, _ = _small_case()
    everyone = Quantity(
        name="people", family="synthetic", entity="person", metrics=(COUNT,)
    )
    actuals = _actuals(
        frame, (everyone, OLD), {(everyone.name, COUNT): 1.04, (OLD.name, COUNT): 1.1}
    )
    result = _run(frame, inputs, actuals, quantities=(everyone, OLD))
    row = _row(result, "uniform_per_capita", "people", COUNT)
    assert row["role"] == TARGETED
    assert row["growth_ratio"] == pytest.approx(1.0)
    assert _row(result, "uniform_per_capita", OLD.name, COUNT)["role"] == HELD_OUT


def test_a_shared_series_targets_only_the_sum_of_its_columns():
    """Two benefit types follow one total. Each type's growth is the total's
    by construction, not fitted to the type's own actual, so only the sum is
    targeted."""
    frame = _frame()
    person = frame.person.copy()
    person["benefit_b"] = 0.5 * person["benefit"]
    frame = Frame(
        {"person": person, "household": frame.table("household")},
        SCHEMA,
        {"household": frame.weights_for("household")},
    )
    demographics = _demographics(frame, {lambda r: r["age"] == 70: 1.1})
    total = float(
        (
            frame.resolve_weights("person").values
            * (person["benefit"] + person["benefit_b"])
        ).sum()
    )
    inputs = ProjectionInputs(
        demographics=demographics,
        population={BASE: 1_000.0, TARGET: 1_040.0},
        series=SeriesProjection(totals={"all": {BASE: total, TARGET: total * 1.1}}),
        column_series={"benefit": "all", "benefit_b": "all"},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids={"all": SYNTHETIC},
    )
    type_a = Quantity("type_a", "synthetic", "person", (AMOUNT,), ("benefit",))
    both = Quantity("both", "synthetic", "person", (AMOUNT,), ("benefit", "benefit_b"))
    actuals = _actuals(
        frame, (type_a, both), {("type_a", AMOUNT): 1.02, ("both", AMOUNT): 1.1}
    )
    result = _run(
        frame,
        inputs,
        actuals,
        methods=(uniform_growth(), static_aging_method()),
        quantities=(type_a, both),
    )
    for method in ("uniform_per_capita", "static_aging"):
        assert _row(result, method, "both", AMOUNT)["role"] == TARGETED
        alone = _row(result, method, "type_a", AMOUNT)
        assert alone["role"] == HELD_OUT
        assert alone["growth_ratio"] == pytest.approx(1.1 / 1.02, rel=1e-3)


def _two_column_case():
    """Two benefit columns, ``benefit`` and ``benefit_b``, both following one
    total ``all`` that grows 1.1."""
    frame = _frame()
    person = frame.person.copy()
    person["benefit_b"] = 0.5 * person["benefit"]
    frame = Frame(
        {"person": person, "household": frame.table("household")},
        SCHEMA,
        {"household": frame.weights_for("household")},
    )
    demographics = _demographics(frame, {lambda r: r["age"] == 70: 1.1})
    total = float(
        (
            frame.resolve_weights("person").values
            * (person["benefit"] + person["benefit_b"])
        ).sum()
    )
    inputs = ProjectionInputs(
        demographics=demographics,
        population={BASE: 1_000.0, TARGET: 1_040.0},
        series=SeriesProjection(totals={"all": {BASE: total, TARGET: total * 1.1}}),
        column_series={"benefit": "all", "benefit_b": "all"},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids={"all": SYNTHETIC},
    )
    return frame, inputs


def test_part_of_a_total_is_held_out_whatever_its_growth():
    """A series identifier names a table, which can hold several statistics.
    Part of a total is another statistic, so it is held out even when its
    actual grows exactly as the total and its error is zero: a row's role
    never depends on the outcome it is scored on. Such a row is flagged,
    under a method that grows each column by the total, for its total's
    declaration to be checked; the role does not change."""
    frame, inputs = _two_column_case()
    type_a = Quantity("type_a", "synthetic", "person", (AMOUNT,), ("benefit",))
    type_b = Quantity("type_b", "synthetic", "person", (AMOUNT,), ("benefit_b",))
    growth = {("type_a", AMOUNT): 1.02, ("type_b", AMOUNT): 1.1}
    actuals = _actuals(frame, (type_a, type_b), growth)
    methods = (
        uniform_growth(),
        uniform_growth(per_capita=False),
        static_aging_method(),
    )
    result = _run(frame, inputs, actuals, methods=methods, quantities=(type_a, type_b))
    for method in ("uniform_per_capita", "uniform_aggregate", "static_aging"):
        for quantity in ("type_a", "type_b"):
            row = _row(result, method, quantity, AMOUNT)
            assert row["role"] == HELD_OUT
            assert not row["same_growth_other_kind"]
    for method in ("uniform_per_capita", "static_aging"):
        exact = _row(result, method, "type_b", AMOUNT)
        assert exact["log_growth_error"] == pytest.approx(0.0, abs=1e-9)
        assert exact["same_growth_part_of_total"]
        assert not _row(result, method, "type_a", AMOUNT)["same_growth_part_of_total"]
    # Aggregate growth does not grow each column by the total: no flag.
    for quantity in ("type_a", "type_b"):
        row = _row(result, "uniform_aggregate", quantity, AMOUNT)
        assert not row["same_growth_part_of_total"]
    markdown = backcast_markdown(result)
    section = markdown.split("## Held out, part of a total growing as the total", 1)[1]
    assert "| type_b |" in section.split("\n## ")[0]
    assert "| type_a |" not in section.split("\n## ")[0]
    # Declared to measure type_b alone, the total fits it: targeted, unflagged.
    declared = _run(
        frame,
        replace(inputs, total_columns={"all": ("benefit_b",)}),
        actuals,
        methods=methods[:1],
        quantities=(type_b,),
    )
    row = _row(declared, "uniform_per_capita", "type_b", AMOUNT)
    assert row["role"] == TARGETED
    assert not row["same_growth_part_of_total"]
    assert "part of a total growing as the total" not in backcast_markdown(declared)
    # A part that grows 2e-9 in log away from the total is not flagged.
    near = _actuals(frame, (type_b,), {("type_b", AMOUNT): 1.1 * (1 + 2e-9)})
    row = _row(
        _run(frame, inputs, near, methods=methods[:1], quantities=(type_b,)),
        "uniform_per_capita",
        "type_b",
        AMOUNT,
    )
    assert not row["same_growth_part_of_total"]
    assert inputs.statistic_columns("all") == {"benefit", "benefit_b"}
    assert inputs.described()["total_columns"] == {"all": ["benefit", "benefit_b"]}


def test_four_types_of_one_total_keep_every_type_held_out():
    """Four benefit types follow one total that grows 1.10: retirement 1.10,
    disability 1.20, survivors 1.00, dependents 1.10, equal in the base. Both
    methods predict every type at 1.10, so two types are exactly right by
    coincidence. Only the sum of the four is the total's statistic and
    targeted; the four types are held out, and the mean error over them is
    the mean over all four, (0 + log 1.2/1.1 + log 1.1 + 0) / 4."""
    frame = _frame()
    person = frame.person.copy()
    types = {
        "retirement": 1.10,
        "disability": 1.20,
        "survivors": 1.00,
        "dependents": 1.10,
    }
    for name in types:
        person[name] = person["benefit"]
    frame = Frame(
        {"person": person, "household": frame.table("household")},
        SCHEMA,
        {"household": frame.weights_for("household")},
    )
    base_total = 4 * float(
        (frame.resolve_weights("person").values * person["benefit"]).sum()
    )
    inputs = ProjectionInputs(
        demographics=_demographics(frame, {lambda r: r["age"] == 70: 1.1}),
        population={BASE: 1_000.0, TARGET: 1_040.0},
        series=SeriesProjection(
            totals={"all": {BASE: base_total, TARGET: base_total * 1.10}}
        ),
        column_series=dict.fromkeys(types, "all"),
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids={"all": SYNTHETIC},
    )
    quantities = [
        Quantity(name, "synthetic", "person", (AMOUNT,), (name,)) for name in types
    ]
    everything = Quantity("all_types", "synthetic", "person", (AMOUNT,), tuple(types))
    growth = {(name, AMOUNT): value for name, value in types.items()}
    growth[("all_types", AMOUNT)] = 1.10
    actuals = _actuals(frame, (*quantities, everything), growth)
    result = _run(
        frame,
        inputs,
        actuals,
        methods=(uniform_growth(), static_aging_method()),
        quantities=(*quantities, everything),
    )
    expected = (math.log(1.2 / 1.1) + math.log(1.1)) / 4
    summary = result.summary().set_index(["method", "metric"])
    for method in ("uniform_per_capita", "static_aging"):
        assert _row(result, method, "all_types", AMOUNT)["role"] == TARGETED
        for name in types:
            assert _row(result, method, name, AMOUNT)["role"] == HELD_OUT
        assert summary.loc[(method, AMOUNT), "n_held_out"] == 4
        assert summary.loc[(method, AMOUNT), "n_targeted"] == 1
        assert summary.loc[(method, AMOUNT), "mean_abs_log_growth_error"] == (
            pytest.approx(expected, rel=1e-6)
        )
    assert expected == pytest.approx(0.04558, abs=5e-6)
    common = result.common_summary().set_index(["method", "metric"])
    assert common.loc[("static_aging", AMOUNT), "n_held_out"] == 4
    # The two types predicted exactly are flagged for their total's
    # declaration, which here is right: they stay held out, and the
    # summaries above are unchanged by the flag.
    for method in ("uniform_per_capita", "static_aging"):
        flagged = {
            name
            for name in types
            if _row(result, method, name, AMOUNT)["same_growth_part_of_total"]
        }
        assert flagged == {"retirement", "dependents"}


def test_a_total_measures_the_columns_it_declares():
    """SOI's wage total measures wages, though the engine grows other
    wage-like columns by it. Declared in ``total_columns``, that one column
    is the total's statistic: targeted under a method that grows each column
    by its total, and refused when its actual grows otherwise, since growth
    then contradicts the declared identity. Its sum with the other column,
    and the other column alone, are other statistics, held out."""
    frame, inputs = _two_column_case()
    declared = replace(inputs, total_columns={"all": ("benefit_b",)})
    assert declared.statistic_columns("all") == {"benefit_b"}
    assert declared.described()["total_columns"] == {"all": ["benefit_b"]}
    type_a = Quantity("type_a", "synthetic", "person", (AMOUNT,), ("benefit",))
    type_b = Quantity("type_b", "synthetic", "person", (AMOUNT,), ("benefit_b",))
    both = Quantity("both", "synthetic", "person", (AMOUNT,), ("benefit", "benefit_b"))
    quantities = (type_a, type_b, both)
    growth = {("type_a", AMOUNT): 1.02, ("type_b", AMOUNT): 1.1, ("both", AMOUNT): 1.1}
    actuals = _actuals(frame, quantities, growth)
    methods = (
        uniform_growth(),
        uniform_growth(per_capita=False),
        static_aging_method(),
    )
    result = _run(frame, declared, actuals, methods=methods, quantities=quantities)
    for method in ("uniform_per_capita", "static_aging"):
        fitted = _row(result, method, "type_b", AMOUNT)
        assert fitted["role"] == TARGETED
        assert fitted["log_growth_error"] == pytest.approx(0.0, abs=1e-9)
        assert _row(result, method, "type_a", AMOUNT)["role"] == HELD_OUT
        assert _row(result, method, "both", AMOUNT)["role"] == HELD_OUT
    # Aggregate growth keeps no column's total, so it fits none of them.
    for quantity in ("type_a", "type_b", "both"):
        assert _row(result, "uniform_aggregate", quantity, AMOUNT)["role"] == HELD_OUT
    # Growth corroborates the declared identity: an actual of the declared
    # statistic that grows otherwise is refused, not held out.
    revised = _actuals(frame, (type_b,), {("type_b", AMOUNT): 1.05})
    with pytest.raises(BackcastInputError, match="grows by"):
        _run(frame, declared, revised, methods=methods[:1], quantities=(type_b,))
    # Under another identifier the declared column is evidence.
    other = _actuals(frame, (type_b,), growth, series="synthetic.other")
    row = _row(
        _run(frame, declared, other, methods=methods[:1], quantities=(type_b,)),
        "uniform_per_capita",
        "type_b",
        AMOUNT,
    )
    assert row["role"] == HELD_OUT
    # A method that keeps each total but not each column's share fits the
    # sum of every column that follows the total, never one declared column.
    totals_only = replace(
        uniform_growth(), name="totals_only", preserves_each_column=False
    )
    assert totals_only.preserves_series_totals
    for case, quantity, role in (
        (declared, type_b, HELD_OUT),
        (inputs, both, TARGETED),
    ):
        ran = _run(frame, case, actuals, methods=(totals_only,), quantities=(quantity,))
        assert _row(ran, "totals_only", quantity.name, AMOUNT)["role"] == role
    for bad, message in (
        ({"none": ("benefit",)}, "not a total in series"),
        ({"all": ("age",)}, "does not map to 'all'"),
        ({"all": ()}, "is empty"),
        ({"all": "benefit_b"}, "not one string"),
        ({"all": None}, "is a sequence, not None"),
        ({"all": 3}, "is a sequence, not 3"),
        ({"all": (None,)}, "not a column name"),
        ({"all": {"benefit_b": False}}, "not a mapping"),
        (None, "maps total names"),
    ):
        with pytest.raises(BackcastInputError, match=message):
            replace(inputs, total_columns=bad)


def test_factor_absorbs_recipient_growth_within_cells():
    """No demographic change; recipients grow 20% by take-up and the average
    benefit grows 5%. A demographics-only reweight hits the total, but its
    factor carries the 20% into every benefit: count low, average high."""
    frame = _frame(seed=11)
    demographics = _demographics(frame, {})
    inputs = _inputs(frame, demographics, population_growth=1.0, benefit_growth=1.26)
    growth = {
        ("benefit_recipients", COUNT): 1.20,
        ("benefit_recipients", AMOUNT): 1.26,
        ("benefit_recipients", AVERAGE): 1.05,
        ("recipient_cells", COUNT): 1.20,
    }
    recipients = RECIPIENTS
    # The recipient count as a sum of cells, which the margin decides.
    recipient_cells = Quantity(
        name="recipient_cells",
        family="synthetic",
        entity="person",
        metrics=(COUNT,),
        filters=(Filter("receives_benefit", values=(True,)),),
        count_margin=("receives_benefit",),
    )
    margin = _demographics(
        frame,
        {lambda r: bool(r["receives_benefit"]): 1.20},
        columns=("age", "is_female", "receives_benefit"),
    )
    with_margin = static_aging_method(
        "static_aging_recipient_margin",
        demographics=margin,
        demographics_series=SYNTHETIC,
        demographics_projected=False,
        epochs=600,
        max_weight_ratio=3.0,
    )
    result = backcast(
        frame,
        base_year=BASE,
        target_year=TARGET,
        methods=(STATIC, with_margin),
        inputs=inputs,
        quantities=(recipients, recipient_cells),
        actuals=_actuals(frame, (recipients, recipient_cells), growth),
    )
    amount = _row(result, "static_aging", "benefit_recipients", AMOUNT)
    count = _row(result, "static_aging", "benefit_recipients", COUNT)
    average = _row(result, "static_aging", "benefit_recipients", AVERAGE)
    assert amount["growth_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert count["growth_ratio"] == pytest.approx(1 / 1.20, abs=0.01)
    assert average["growth_ratio"] == pytest.approx(1.20, abs=0.01)
    assert count["role"] == average["role"] == HELD_OUT

    # The margin set passed in recovers both. The recipient count sums many
    # fitted cells, so it stays evidence, marked as having fitted
    # constituents; the count of positive benefits is held out, since no
    # cell decides "amount > 0".
    count = _row(result, "static_aging_recipient_margin", "benefit_recipients", COUNT)
    average = _row(
        result, "static_aging_recipient_margin", "benefit_recipients", AVERAGE
    )
    assert abs(count["log_growth_error"]) < 0.01
    assert abs(average["log_growth_error"]) < 0.01
    assert count["role"] == HELD_OUT
    cells = _row(result, "static_aging_recipient_margin", "recipient_cells", COUNT)
    assert cells["role"] == HELD_OUT
    assert cells["constituents_fitted"]
    assert abs(cells["log_growth_error"]) < 0.01
    plain = _row(result, "static_aging", "recipient_cells", COUNT)
    assert plain["role"] == HELD_OUT
    assert not plain["constituents_fitted"]


def test_group_quantities_sum_person_amounts():
    frame = _frame()
    quantity = Quantity(
        name="households_with_benefit",
        family="synthetic",
        entity="household",
        metrics=(COUNT, AMOUNT),
        amount_columns=("benefit",),
    )
    values = measure_quantity(frame, quantity)
    weights = frame.weights_for("household").values
    benefit = frame.person["benefit"].to_numpy()
    assert values[COUNT] == pytest.approx(float(weights[benefit > 0].sum()))
    assert values[AMOUNT] == pytest.approx(float((weights * benefit).sum()))


def test_report_is_strict_json_and_markdown(demographic_shift):
    result, _ = demographic_shift
    report = backcast_report(result)
    text = json.dumps(report, allow_nan=False)
    assert json.loads(text)["vintage"] == REALIZED
    assert report["base_year"] == BASE and report["target_year"] == TARGET
    assert {row["method"] for row in report["summary"]} == {
        "uniform_per_capita",
        "uniform_aggregate",
        "static_aging",
    }
    assert "weight_ratio_quantiles" in report["diagnostics"]["static_aging"]
    assert report["actuals"][0]["source"]["sha256"] == "0" * 64
    assert report["actuals"][0]["series"] == SYNTHETIC
    assert report["schema_version"] == 4
    assert report["input_series"]["totals"] == {"benefit_total": SYNTHETIC}
    assert {row["method"] for row in report["common_summary"]} == {
        "uniform_per_capita",
        "uniform_aggregate",
        "static_aging",
    }
    assert {row["series"] for row in report["rows"]} == {SYNTHETIC}
    markdown = backcast_markdown(result)
    assert "## Summary (held-out rows against outturns)" in markdown
    assert "## Common summary (outturn rows every method holds out)" in markdown
    assert "| static_aging | count |" in markdown


def test_common_summary_compares_methods_on_the_same_rows():
    """Uniform growth fits the total person count, so its own summary drops
    that row while static aging, which fits cells but not the population,
    keeps it. The common summary drops it for both."""
    frame, inputs, _ = _small_case()
    people = Quantity("people", "synthetic", "person", (COUNT,))
    growth = {("people", COUNT): 1.04, (OLD.name, COUNT): 1.2}
    result = _run(
        frame,
        inputs,
        _actuals(frame, (people, OLD), growth),
        methods=(uniform_growth(), STATIC),
        quantities=(people, OLD),
    )
    assert _row(result, "uniform_per_capita", "people", COUNT)["role"] == TARGETED
    assert _row(result, "static_aging", "people", COUNT)["role"] == HELD_OUT
    own = result.summary().set_index(["method", "metric"])
    common = result.common_summary().set_index(["method", "metric"])
    assert own.loc[("uniform_per_capita", COUNT), "n_held_out"] == 1
    assert own.loc[("static_aging", COUNT), "n_held_out"] == 2
    for method in ("uniform_per_capita", "static_aging"):
        assert common.loc[(method, COUNT), "n_held_out"] == 1
        assert bool(common.loc[(method, COUNT), "complete"])
        assert common.loc[(method, COUNT), "mean_abs_log_growth_error"] == (
            pytest.approx(
                abs(_row(result, method, OLD.name, COUNT)["log_growth_error"])
            )
        )


# --------------------------------------------------------------------------
# Fail-closed checks
# --------------------------------------------------------------------------


def _small_case():
    frame = _frame()
    demographics = _demographics(frame, {lambda r: r["age"] == 70: 1.1})
    inputs = _inputs(frame, demographics, population_growth=1.04, benefit_growth=1.1)
    growth = {(OLD.name, COUNT): 1.1}
    return frame, inputs, _actuals(frame, (OLD,), growth)


def _run(frame, inputs, actuals, **overrides):
    arguments = {
        "base_year": BASE,
        "target_year": TARGET,
        "methods": (uniform_growth(),),
        "inputs": inputs,
        "quantities": (OLD,),
        "actuals": actuals,
    }
    arguments.update(overrides)
    result = backcast(frame, **arguments)
    # A targeted row's predicted log growth is within the tolerance of its
    # input's, and its input's of its actual's: its error is at most twice
    # the tolerance, plus the rounding of four logs.
    # A targeted row is never flagged or marked: flags and marks describe
    # held-out rows.
    table = result.table
    for row in table[table["role"] == TARGETED].itertuples(index=False):
        assert abs(row.log_growth_error) <= 2 * SAME_SERIES_GROWTH_RTOL + 1e-12, row
        assert not (
            row.constituents_fitted
            or row.same_growth_other_kind
            or row.same_growth_part_of_total
        ), row
    return result


def test_refuses_a_missing_target_year_actual():
    frame, inputs, actuals = _small_case()
    only_base = ActualSet(a for a in actuals if a.year == BASE)
    with pytest.raises(
        BackcastInputError, match="No actual for 'people_65_plus' in 2024"
    ):
        _run(frame, inputs, only_base)


def test_refuses_a_missing_base_year_actual():
    frame, inputs, actuals = _small_case()
    only_target = [a for a in actuals if a.year == TARGET]
    with pytest.raises(BackcastInputError, match="in 2023"):
        _run(frame, inputs, only_target)


def test_refuses_an_actual_missing_a_scored_metric():
    frame, inputs, _ = _small_case()
    actuals = [
        Actual(
            RECIPIENTS.name,
            year,
            "calendar_year",
            {COUNT: 1.0},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
        for year in (BASE, TARGET)
    ]
    with pytest.raises(BackcastInputError, match="lacks"):
        _run(frame, inputs, actuals, quantities=(RECIPIENTS,))


def test_refuses_a_period_type_that_changes_between_years():
    frame, inputs, actuals = _small_case()
    mixed = [
        a
        if a.year == BASE
        else Actual(
            a.quantity,
            a.year,
            "fiscal_year",
            a.values,
            a.source,
            series=a.series,
            kind=OUTTURN,
        )
        for a in actuals
    ]
    with pytest.raises(BackcastInputError, match="mix period types"):
        _run(frame, inputs, mixed)


def test_refuses_a_base_frame_for_another_year():
    _, inputs, actuals = _small_case()
    frame = _frame(metadata={"time_period": 2022})
    with pytest.raises(BackcastInputError, match="describes 2022, not base year 2023"):
        _run(frame, inputs, actuals)


def test_refuses_a_target_year_that_does_not_follow_the_base():
    frame, inputs, actuals = _small_case()
    with pytest.raises(BackcastInputError, match="must follow"):
        _run(frame, inputs, actuals, target_year=BASE)


def test_refuses_inputs_without_the_target_year():
    frame, inputs, actuals = _small_case()
    short = ProjectionInputs(
        demographics=inputs.demographics,
        population={BASE: 1.0},
        series=inputs.series,
        column_series=inputs.column_series,
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids=inputs.series_ids,
    )
    with pytest.raises(BackcastInputError, match="population series has no year 2024"):
        _run(frame, short, actuals)


def test_refuses_a_method_frame_for_the_wrong_year():
    frame, inputs, actuals = _small_case()
    uniform = uniform_growth()

    def wrong_year(base, base_year, target_year, projection_inputs):
        output = uniform.project(base, base_year, target_year, projection_inputs)
        stamped = output.frame
        return MethodOutput(
            frame=Frame(
                {e: stamped.table(e) for e in stamped.entities},
                stamped.schema,
                {"household": stamped.weights_for("household")},
                metadata={"projection_year": target_year + 1},
            )
        )

    def unstamped(base, base_year, target_year, projection_inputs):
        return base

    for project, message in ((wrong_year, "not 2024"), (unstamped, "declares no")):
        method = ProjectionMethod(name="bad", project=project)
        with pytest.raises(BackcastInputError, match=message):
            _run(frame, inputs, actuals, methods=(method,))


def test_refuses_a_quantity_column_the_frame_lacks():
    frame, inputs, actuals = _small_case()
    snap = Quantity(
        name=OLD.name,
        family="synthetic",
        entity="person",
        metrics=(COUNT,),
        amount_columns=("snap",),
    )
    with pytest.raises(BackcastInputError, match="needs column 'snap'"):
        _run(frame, inputs, actuals, quantities=(snap,))


def test_refuses_duplicate_actuals_and_bad_provenance():
    actual = Actual(
        OLD.name,
        BASE,
        "calendar_year",
        {COUNT: 1.0},
        SOURCE,
        series=SYNTHETIC,
        kind=OUTTURN,
    )
    with pytest.raises(BackcastInputError, match="Two actuals"):
        ActualSet([actual, actual])
    with pytest.raises(BackcastInputError, match="sha256"):
        Source(url=SOURCE.url, retrieved="2026-12-07", sha256="abc", locator="t")
    with pytest.raises(BackcastInputError, match="https"):
        Source(url="http://x.gov", retrieved="2026-12-07", sha256="0" * 64, locator="t")
    with pytest.raises(BackcastInputError, match="ISO date"):
        Source(url=SOURCE.url, retrieved="Dec 7", sha256="0" * 64, locator="t")
    with pytest.raises(BackcastInputError, match="non-finite"):
        Actual(
            OLD.name,
            BASE,
            "calendar_year",
            {COUNT: math.nan},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
    with pytest.raises(BackcastInputError, match="no series identifier"):
        Actual(
            OLD.name,
            BASE,
            "calendar_year",
            {COUNT: 1.0},
            SOURCE,
            series=" ",
            kind=OUTTURN,
        )


def test_actual_derives_an_average_from_amount_and_count():
    actual = Actual(
        "q",
        BASE,
        "calendar_year",
        {COUNT: 4.0, AMOUNT: 10.0},
        SOURCE,
        series=SYNTHETIC,
        kind=OUTTURN,
    )
    assert actual.values[AVERAGE] == pytest.approx(2.5)


def test_static_aging_method_passes_settings_and_refuses_reserved_ones():
    with pytest.raises(ValueError, match="sets \\['years'\\] itself"):
        static_aging_method(years=(2030,))
    frame, inputs, actuals = _small_case()
    chi_square = static_aging_method(
        "static_aging_chi_square", epochs=200, l2_lambda=1.0, l2_basis="chi_square"
    )
    result = _run(frame, inputs, actuals, methods=(chi_square,))
    assert set(result.table["method"]) == {"static_aging_chi_square"}
    assert "l2_basis=chi_square" in result.methods["static_aging_chi_square"]
    # Static aging refuses Adam's own settings under raking: a variant that
    # starts from them sets them to None, as the US command line's null does.
    adam = {"epochs": 300, "learning_rate": 0.02, "l2_lambda": 0.0, "seed": 0}
    raking = static_aging_method(
        "static_aging_raking",
        method="raking",
        anchor="frame",
        max_weight_ratio=5.0,
        **dict.fromkeys(adam),
    )
    result = _run(frame, inputs, actuals, methods=(raking,))
    assert set(result.table["method"]) == {"static_aging_raking"}
    assert "method=raking" in result.methods["static_aging_raking"]
    kept = static_aging_method("kept", method="raking", **adam)
    with pytest.raises(ValueError, match="apply only to method='adam'"):
        _run(frame, inputs, actuals, methods=(kept,))


# --------------------------------------------------------------------------
# Targeting follows the series a method fits
# --------------------------------------------------------------------------

EVERYONE = Quantity(
    name="people", family="synthetic", entity="person", metrics=(COUNT,)
)


def test_targeting_follows_the_series_a_method_fits():
    """A method fits the statistics it is given, not every statistic of the
    same quantity. Scored against another series (Census estimates against
    a projection's cells, fiscal-year outlays against calendar-year
    payments), the same rows are evidence. A count of a fitted cell is never
    targeted; it is marked as fitted only against the cells' own series."""
    frame, inputs, _ = _small_case()
    quantities = (EVERYONE, OLD_WOMEN, RECIPIENTS)
    growth = {
        (EVERYONE.name, COUNT): 1.04,
        (OLD_WOMEN.name, COUNT): 1.1,
        (RECIPIENTS.name, COUNT): 1.1,
        (RECIPIENTS.name, AMOUNT): 1.1,
        (RECIPIENTS.name, AVERAGE): 1.0,
    }
    fitted = [
        ("uniform_per_capita", EVERYONE.name, COUNT),
        ("uniform_per_capita", RECIPIENTS.name, AMOUNT),
        ("static_aging", RECIPIENTS.name, AMOUNT),
    ]
    methods = (uniform_growth(), STATIC)
    same = _run(
        frame,
        inputs,
        _actuals(frame, quantities, growth),
        methods=methods,
        quantities=quantities,
    )
    other = _run(
        frame,
        inputs,
        _actuals(frame, quantities, growth, series="another.series"),
        methods=methods,
        quantities=quantities,
    )
    for method, quantity, metric in fitted:
        assert _row(same, method, quantity, metric)["role"] == TARGETED
        assert _row(other, method, quantity, metric)["role"] == HELD_OUT
    assert set(other.table["role"]) == {HELD_OUT}
    cell = _row(same, "static_aging", OLD_WOMEN.name, COUNT)
    assert cell["role"] == HELD_OUT
    assert cell["constituents_fitted"]
    assert not _row(other, "static_aging", OLD_WOMEN.name, COUNT)["constituents_fitted"]


def test_two_benchmarks_of_one_column_split_by_series():
    """Calendar-year payments are the series the method uprates with; fiscal-
    year outlays of the same benefit are another series, so they stay held
    out and score the growth the method imposed."""
    frame, inputs, _ = _small_case()
    payments = Quantity("payments", "synthetic", "person", (AMOUNT,), ("benefit",))
    outlays = Quantity("outlays", "synthetic", "person", (AMOUNT,), ("benefit",))
    actuals = ActualSet(
        [
            *_actuals(frame, (payments,), {("payments", AMOUNT): 1.1}),
            *_actuals(
                frame,
                (outlays,),
                {("outlays", AMOUNT): 1.07},
                period="fiscal_year",
                series="synthetic.outlays",
            ),
        ]
    )
    result = _run(frame, inputs, actuals, quantities=(payments, outlays))
    assert _row(result, "uniform_per_capita", "payments", AMOUNT)["role"] == TARGETED
    held = _row(result, "uniform_per_capita", "outlays", AMOUNT)
    assert held["role"] == HELD_OUT
    assert held["series"] == "synthetic.outlays"
    assert held["growth_ratio"] == pytest.approx(1.1 / 1.07)


def _household_frame(sizes) -> Frame:
    """Households of the given sizes, each with a household benefit; every
    person carries their household's weight."""
    rng = np.random.default_rng(5)
    sizes = np.asarray(sizes)
    n_households = len(sizes)
    membership = np.repeat(np.arange(n_households), sizes)
    head_age = np.where(np.arange(n_households) < 0.6 * n_households, 30, 70)
    person = pd.DataFrame(
        {
            "person_id": np.arange(len(membership), dtype="int64"),
            "person_household_id": membership.astype("int64"),
            "age": head_age[membership],
            "is_female": rng.random(len(membership)) < 0.5,
            "benefit": np.zeros(len(membership)),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": np.arange(n_households, dtype="int64"),
            "household_benefit": np.where(
                head_age == 70, BENEFIT * rng.uniform(0.6, 1.4, n_households), 0.0
            ),
        }
    )
    return Frame(
        {"person": person, "household": household},
        SCHEMA,
        {
            "household": Weights(
                values=rng.uniform(800, 1_200, n_households),
                kind=WeightKind.CALIBRATED,
            )
        },
    )


@pytest.mark.parametrize(
    ("sizes", "fitted"),
    [
        (np.ones(400, dtype=int), True),
        (np.full(200, 2), True),
        (np.tile([1, 2, 3], 100), False),
    ],
    ids=["single_person", "all_pairs", "varying_sizes"],
)
def test_a_group_total_broadcast_to_persons_is_fitted_when_group_sizes_agree(
    sizes, fitted
):
    """Static aging preserves a household column's total over household
    weights. Broadcast to persons, each household counts once per member, so
    the person total is a fixed multiple of the household total only when
    every household has the same summed person weight relative to its own
    (equal sizes). Uniform growth scales every weight by one factor and
    preserves both whatever the sizes."""
    from microcosm.calibrate.backcast import _member_weight_logs

    frame = _household_frame(sizes)
    household = frame.table("household")
    total = float(
        (frame.weights_for("household").values * household["household_benefit"]).sum()
    )
    inputs = ProjectionInputs(
        demographics=_demographics(frame, {lambda r: r["age"] == 70: 1.1}),
        population={BASE: 1_000.0, TARGET: 1_040.0},
        series=SeriesProjection(totals={"hh": {BASE: total, TARGET: total * 1.1}}),
        column_series={"household_benefit": "hh"},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids={"hh": SYNTHETIC},
    )
    per_person = Quantity(
        "per_person", "synthetic", "person", (AMOUNT,), ("household_benefit",)
    )
    per_household = Quantity(
        "per_household", "synthetic", "household", (AMOUNT,), ("household_benefit",)
    )
    actuals = _actuals(
        frame,
        (per_person, per_household),
        {("per_person", AMOUNT): 1.1, ("per_household", AMOUNT): 1.1},
    )
    found = _member_weight_logs(frame, "household")
    if fitted:
        logs, error = found
        assert logs == pytest.approx(np.full(len(sizes), math.log(sizes[0])), abs=1e-12)
        assert error < 1e-11
    else:
        assert found is None
    result = _run(
        frame,
        inputs,
        actuals,
        methods=(uniform_growth(), static_aging_method()),
        quantities=(per_person, per_household),
    )
    assert _row(result, "static_aging", "per_household", AMOUNT)["role"] == TARGETED
    person_row = _row(result, "static_aging", "per_person", AMOUNT)
    assert person_row["role"] == (TARGETED if fitted else HELD_OUT)
    if fitted:
        assert person_row["growth_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert _row(result, "uniform_per_capita", "per_household", AMOUNT)["role"] == (
        TARGETED
    )
    # Uniform growth scales every weight by one factor and every column by
    # one factor on every record, so the broadcast amount keeps the total's
    # growth whatever the sizes.
    uniform = _row(result, "uniform_per_capita", "per_person", AMOUNT)
    assert uniform["role"] == TARGETED
    assert uniform["log_growth_error"] == pytest.approx(0.0, abs=1e-9)


def _project_household_benefit(values, person_factor=1.0):
    """A method that keeps every weight and sets the household benefit to
    ``values``, scaling the person benefit by ``person_factor``."""

    def project(frame, base_year, target_year, inputs):  # noqa: ARG001
        household = frame.table("household").copy()
        household["household_benefit"] = values(household["household_benefit"])
        person = frame.person.copy()
        person["benefit"] = person["benefit"] * person_factor
        return Frame(
            {"person": person, "household": household},
            frame.schema,
            {"household": frame.weights_for("household")},
            metadata={**frame.metadata, "projection_year": target_year},
        )

    return project


def _broadcast_case(sizes, benefits, person_benefit=0.0):
    frame = _household_frame(sizes)
    household = frame.table("household").copy()
    household["household_benefit"] = np.asarray(benefits, dtype=float)
    person = frame.person.copy()
    person["benefit"] = person_benefit
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {
            "household": Weights(
                values=np.ones(len(household)), kind=WeightKind.CALIBRATED
            )
        },
    )
    return frame


def test_uniform_weights_alone_do_not_keep_a_broadcast_amount():
    """Round six's counterexample. Two households, of one and two persons,
    each get 100; a method keeps every weight and moves the second
    household's benefit to the first. The household total stays 200, so the
    method preserves it, and its weights grow by one factor (1). Broadcast
    to persons, the amount falls from 300 to 200: a real prediction error,
    which only a method that also scales each column by one factor on every
    record rules out. So the row is held out unless the method says it
    does, and the error is scored."""
    frame = _broadcast_case([1, 2], [100.0, 100.0])
    inputs = ProjectionInputs(
        demographics=_demographics(frame, {}),
        population={BASE: 1_000.0, TARGET: 1_000.0},
        series=SeriesProjection(totals={"hh": {BASE: 200.0, TARGET: 200.0}}),
        column_series={"household_benefit": "hh"},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids={"hh": SYNTHETIC},
    )
    per_person = Quantity(
        "per_person", "synthetic", "person", (AMOUNT,), ("household_benefit",)
    )
    per_household = Quantity(
        "per_household", "synthetic", "household", (AMOUNT,), ("household_benefit",)
    )
    moves = ProjectionMethod(
        name="moves",
        project=_project_household_benefit(lambda b: pd.Series([200.0, 0.0])),
        preserves_series_totals=True,
        preserves_each_column=True,
        scales_weights_uniformly=True,
    )
    actuals = _actuals(
        frame,
        (per_person, per_household),
        {("per_person", AMOUNT): 1.0, ("per_household", AMOUNT): 1.0},
    )
    result = _run(
        frame,
        inputs,
        actuals,
        methods=(moves, uniform_growth()),
        quantities=(per_person, per_household),
    )
    held = _row(result, "moves", "per_person", AMOUNT)
    assert held["role"] == HELD_OUT
    assert held["predicted_growth"] == pytest.approx(2 / 3)
    assert held["log_growth_error"] == pytest.approx(math.log(2 / 3))
    assert not held["same_growth_part_of_total"]
    assert _row(result, "moves", "per_household", AMOUNT)["role"] == TARGETED
    # Uniform growth scales each column on every record: targeted.
    assert _row(result, "uniform_per_capita", "per_person", AMOUNT)["role"] == (
        TARGETED
    )
    assert uniform_growth().scales_columns_uniformly
    assert not static_aging_method().scales_columns_uniformly


def _moved_case():
    """Households of one and two persons with household benefits 50 and
    100, both in one total ``hh``; unit household weights."""
    frame = _broadcast_case([1, 2], [50.0, 100.0])
    inputs = ProjectionInputs(
        demographics=_demographics(frame, {}),
        population={BASE: 1_000.0, TARGET: 1_000.0},
        series=SeriesProjection(totals={"hh": {BASE: 150.0, TARGET: 150.0}}),
        column_series={"household_benefit": "hh"},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids={"hh": SYNTHETIC},
    )
    return frame, inputs


def _claims_uniform(name, project):
    return ProjectionMethod(
        name=name,
        project=project,
        preserves_series_totals=True,
        preserves_each_column=True,
        scales_weights_uniformly=True,
        scales_columns_uniformly=True,
    )


def test_the_uniform_scaling_shortcut_is_checked_against_the_frames():
    """Where the weights fix no aggregation multiplier, the harness relies
    on a method's word that it scales every weight and every column by one
    factor, and checks it: a method that keeps every weight and every
    household's benefit but moves a person into the other household, one
    that grows person and household weights by different factors, keeps
    its own-entity total and still changes the aggregated amount; each row
    is held out with its real error. A method that moves the column to
    another entity happens to keep the aggregated amount, but nothing in it
    fixed that, so its row is held out too. Uniform growth passes the check
    and stays targeted; without its word that it scales each column, the
    weights fix no multiplier across household sizes and the row is held
    out, though uniform growth predicts it exactly: a matching prediction
    never targets a row by itself."""
    frame, inputs = _moved_case()
    per_person = Quantity(
        "per_person", "synthetic", "person", (AMOUNT,), ("household_benefit",)
    )
    per_household = Quantity(
        "per_household", "synthetic", "household", (AMOUNT,), ("household_benefit",)
    )

    def moves_person(frame, base_year, target_year, inputs):  # noqa: ARG001
        person = frame.person.copy()
        person.loc[2, "person_household_id"] = 0
        return Frame(
            {"person": person, "household": frame.table("household")},
            frame.schema,
            {"household": frame.weights_for("household")},
            metadata={**frame.metadata, "projection_year": target_year},
        )

    def weights_by_entity(frame, base_year, target_year, inputs):  # noqa: ARG001
        return Frame(
            {entity: frame.table(entity) for entity in frame.entities},
            frame.schema,
            {
                "household": frame.weights_for("household"),
                "person": Weights(
                    values=1.5 * frame.resolve_weights("person").values,
                    kind=WeightKind.CALIBRATED,
                ),
            },
            metadata={**frame.metadata, "projection_year": target_year},
        )

    def moves_column(frame, base_year, target_year, inputs):  # noqa: ARG001
        person = frame.person.copy()
        person["household_benefit"] = [50.0, 50.0, 50.0]
        household = frame.table("household").drop(columns="household_benefit")
        return Frame(
            {"person": person, "household": household},
            frame.schema,
            {"household": frame.weights_for("household")},
            metadata={**frame.metadata, "projection_year": target_year},
        )

    two_weights = Frame(
        {entity: frame.table(entity) for entity in frame.entities},
        frame.schema,
        {
            "household": frame.weights_for("household"),
            "person": frame.resolve_weights("person"),
        },
    )
    for base, method, quantity, growth in (
        (frame, _claims_uniform("moves_person", moves_person), per_person, 200 / 250),
        (
            two_weights,
            _claims_uniform("weights_by_entity", weights_by_entity),
            per_person,
            1.5,
        ),
        # Moved to persons, the column sums back to 50 + 100 per household,
        # as before: no error this time, but nothing in the method fixed it.
        (frame, _claims_uniform("moves_column", moves_column), per_household, 1.0),
    ):
        ran = _run(
            base,
            inputs,
            _actuals(base, (quantity,), {(quantity.name, AMOUNT): 1.0}),
            methods=(method, uniform_growth()),
            quantities=(quantity,),
        )
        row = _row(ran, method.name, quantity.name, AMOUNT)
        assert row["role"] == HELD_OUT, method.name
        assert row["predicted_growth"] == pytest.approx(growth)
        assert _row(ran, "uniform_per_capita", quantity.name, AMOUNT)["role"] == (
            TARGETED
        )
    unsaid = replace(uniform_growth(), name="unsaid", scales_columns_uniformly=False)
    ran = _run(
        frame,
        inputs,
        _actuals(frame, (per_person,), {(per_person.name, AMOUNT): 1.0}),
        methods=(unsaid,),
        quantities=(per_person,),
    )
    row = _row(ran, "unsaid", per_person.name, AMOUNT)
    assert row["role"] == HELD_OUT
    assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-12)


def test_a_cell_count_takes_in_no_person_outside_the_cell():
    """A count whose filters select one projection cell is marked as a count
    of fitted cells only when every person it counts is in that cell. Here
    the cells are ages 30 and 70 and the frame also holds persons aged 50,
    whom the filter "40 and over" counts; a method that fits each cell's
    growth from the frame's own count and doubles the 50-year-olds' weights
    predicts the count to grow by (4 + 3.9) / 5 = 1.58, not the cell's 1.3,
    and the row is unmarked. "60 and over" counts only the cell: marked,
    with an error of zero. Neither is targeted."""
    ages = np.array([30, 30, 50, 50, 70, 70, 70])
    person = pd.DataFrame(
        {
            "person_id": np.arange(len(ages), dtype="int64"),
            "person_household_id": np.arange(len(ages), dtype="int64"),
            "age": ages,
            "is_female": np.zeros(len(ages), dtype=bool),
            "benefit": np.zeros(len(ages)),
        }
    )
    household = pd.DataFrame({"household_id": np.arange(len(ages), dtype="int64")})
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.ones(len(ages)), kind=WeightKind.CALIBRATED)},
    )
    counts = pd.DataFrame(
        {
            "age": [30, 70, 30, 70],
            "count": [2.0, 3.0, 2.0, 3.9],
            "year": [BASE, BASE, TARGET, TARGET],
        }
    )
    projection = DemographicProjection(
        counts=counts, cells=("age",), source="synthetic"
    )
    inputs = ProjectionInputs(
        demographics=projection,
        population={BASE: 1_000.0, TARGET: 1_000.0},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
    )

    def fits_cells(frame, base_year, target_year, inputs):  # noqa: ARG001
        factor = np.select([ages == 70, ages == 50], [1.3, 2.0], 1.0)
        return Frame(
            {entity: frame.table(entity) for entity in frame.entities},
            frame.schema,
            {
                "household": Weights(
                    values=frame.weights_for("household").values * factor,
                    kind=WeightKind.CALIBRATED,
                )
            },
            metadata={**frame.metadata, "projection_year": target_year},
        )

    method = ProjectionMethod(name="fits_cells", project=fits_cells, reweights_to=None)
    over_40 = Quantity(
        "over_40",
        "synthetic",
        "person",
        (COUNT,),
        filters=(Filter("age", low=40),),
        count_margin=("age",),
    )
    over_60 = replace(over_40, name="over_60", filters=(Filter("age", low=60),))
    quantities = (over_40, over_60)
    actuals = _actuals(
        frame, quantities, {("over_40", COUNT): 1.3, ("over_60", COUNT): 1.3}
    )
    result = _run(frame, inputs, actuals, methods=(method,), quantities=quantities)
    held = _row(result, "fits_cells", "over_40", COUNT)
    assert held["role"] == HELD_OUT
    assert held["predicted_growth"] == pytest.approx((4 + 3.9) / 5)
    assert not held["constituents_fitted"]
    fitted = _row(result, "fits_cells", "over_60", COUNT)
    assert fitted["role"] == HELD_OUT
    assert fitted["constituents_fitted"]
    assert fitted["log_growth_error"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("sizes", "role"),
    [([1, 1, 1, 1], TARGETED), ([2, 2, 2, 2], HELD_OUT)],
    ids=["single_person", "all_pairs"],
)
def test_a_totals_only_method_needs_one_multiplier_across_columns(sizes, role):
    """A method that keeps only a total's combined growth can grow its
    columns at different rates. Summed on one entity, a person column counts
    once and a household column broadcast to persons once per member, so
    the aggregation reweights the columns and the sum's growth moves away
    from the total's unless every column carries the same multiplier (single
    persons). With pairs the row is held out, and its error is real."""
    frame = _broadcast_case(sizes, [100.0, 100.0, 100.0, 100.0], person_benefit=50.0)
    person_total = 50.0 * sum(sizes)
    household_total = 400.0
    total = person_total + household_total
    # Persons grow 1.2; households so that the total grows 1.1.
    household_factor = (1.1 * total - 1.2 * person_total) / household_total
    inputs = ProjectionInputs(
        demographics=_demographics(frame, {}),
        population={BASE: 1_000.0, TARGET: 1_000.0},
        series=SeriesProjection(totals={"all": {BASE: total, TARGET: 1.1 * total}}),
        column_series={"benefit": "all", "household_benefit": "all"},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids={"all": SYNTHETIC},
    )
    both = Quantity(
        "both", "synthetic", "person", (AMOUNT,), ("benefit", "household_benefit")
    )
    totals_only = ProjectionMethod(
        name="totals_only",
        project=_project_household_benefit(
            lambda b: b * household_factor, person_factor=1.2
        ),
        preserves_series_totals=True,
        scales_weights_uniformly=True,
        scales_columns_uniformly=True,
    )
    actuals = _actuals(frame, (both,), {("both", AMOUNT): 1.1})
    row = _row(
        _run(frame, inputs, actuals, methods=(totals_only,), quantities=(both,)),
        "totals_only",
        "both",
        AMOUNT,
    )
    assert row["role"] == role
    if role == TARGETED:
        assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-9)
    else:
        assert abs(row["log_growth_error"]) > 1e-3
    # Growing each column by the total, the same method keeps the sum's
    # growth under any multipliers.
    each = replace(
        totals_only,
        name="each",
        preserves_each_column=True,
        project=_project_household_benefit(lambda b: b * 1.1, person_factor=1.1),
    )
    fitted = _row(
        _run(frame, inputs, actuals, methods=(each,), quantities=(both,)),
        "each",
        "both",
        AMOUNT,
    )
    assert fitted["role"] == TARGETED
    assert fitted["log_growth_error"] == pytest.approx(0.0, abs=1e-9)


def test_inputs_and_methods_must_name_their_series():
    frame, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="name no series identifier"):
        ProjectionInputs(
            demographics=inputs.demographics,
            population=inputs.population,
            series=inputs.series,
            column_series=inputs.column_series,
            vintage=REALIZED,
            demographics_series=SYNTHETIC,
            population_series=SYNTHETIC,
        )
    with pytest.raises(BackcastInputError, match="population_series is empty"):
        ProjectionInputs(
            demographics=inputs.demographics,
            population=inputs.population,
            vintage=REALIZED,
            demographics_series=SYNTHETIC,
            population_series="",
        )
    # A padded identifier would be another series, silently, wherever it
    # is named: an input, an actual or a method's own cells.
    padded = f" {SYNTHETIC}"
    for label in ("demographics_series", "population_series"):
        with pytest.raises(BackcastInputError, match="not a series identifier"):
            replace(inputs, **{label: padded})
    with pytest.raises(BackcastInputError, match="names no series identifier"):
        Actual(
            "people",
            BASE,
            "calendar_year",
            {COUNT: 1.0},
            SOURCE,
            series=padded,
            kind=OUTTURN,
        )
    for cell_series in (padded, {("age",): padded}):
        with pytest.raises(ValueError, match="surrounding spaces"):
            ProjectionMethod(
                name="own",
                project=lambda *a: a[0],
                reweights_to=("age",),
                cell_series=cell_series,
                cells_projected=False,
            )
    with pytest.raises(ValueError, match="together, or none of them"):
        static_aging_method("margin", demographics=inputs.demographics)
    with pytest.raises(ValueError, match="together, or none of them"):
        static_aging_method(
            "margin", demographics=inputs.demographics, demographics_series=SYNTHETIC
        )
    with pytest.raises(ValueError, match="name their series in cell_series"):
        ProjectionMethod(name="own", project=lambda *a: a[0], reweights_to=("age",))
    with pytest.raises(ValueError, match="say in cells_projected"):
        ProjectionMethod(
            name="own",
            project=lambda *a: a[0],
            reweights_to=("age",),
            cell_series=SYNTHETIC,
        )
    # Without the projection behind its cells, no count can be shown to be
    # a count of fitted cells, so none could be marked.
    with pytest.raises(ValueError, match="pass the projection behind them"):
        ProjectionMethod(
            name="own",
            project=lambda *a: a[0],
            reweights_to=("age",),
            cell_series=SYNTHETIC,
            cells_projected=False,
        )
    with pytest.raises(ValueError, match="each column's total but not"):
        ProjectionMethod(
            name="each", project=lambda *a: a[0], preserves_each_column=True
        )
    assert uniform_growth().preserves_each_column
    assert not uniform_growth(per_capita=False).preserves_each_column
    assert static_aging_method().preserves_each_column


def test_declarations_are_read_once_and_never_by_truthiness():
    """A one-shot iterable is validated as what is stored, not consumed by
    the check and stored empty; a flag is True or False, never a truthy
    string; and a margin named twice ("age" and ("age",)) is refused, not
    overwritten."""
    frame, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="Realized inputs are outturns"):
        replace(inputs, projected_inputs=iter([DEMOGRAPHICS_INPUT]))
    with pytest.raises(BackcastInputError, match="leaves out"):
        replace(inputs, vintage=FORECAST, projected_inputs=iter([DEMOGRAPHICS_INPUT]))
    mixed = replace(inputs, vintage=MIXED, projected_inputs=iter([DEMOGRAPHICS_INPUT]))
    assert mixed.projected_inputs == {DEMOGRAPHICS_INPUT}
    declared = replace(inputs, total_columns={"benefit_total": iter(["benefit"])})
    assert declared.statistic_columns("benefit_total") == {"benefit"}
    with pytest.raises(BackcastInputError, match="more than once"):
        replace(inputs, total_columns={"benefit_total": ["benefit", "benefit"]})
    for year in (2023.0, "2023", True):
        with pytest.raises(BackcastInputError, match="must be integers"):
            replace(inputs, population={year: 1_000.0, TARGET: 1_000.0})
    with pytest.raises(BackcastInputError, match="level_comparable"):
        Actual(
            "people",
            BASE,
            "calendar_year",
            {COUNT: 1.0},
            SOURCE,
            level_comparable="false",
            series=SYNTHETIC,
            kind=OUTTURN,
        )
    for flag in (
        "preserves_series_totals",
        "targets_population",
        "scales_weights_uniformly",
        "fits_cell_growth",
        "preserves_each_column",
        "scales_columns_uniformly",
    ):
        for value in ("false", 1, None):
            with pytest.raises(ValueError, match="not True or False"):
                ProjectionMethod(name="flag", project=lambda *a: a[0], **{flag: value})
    cells = _demographics(frame, {}, ("age",))
    own = {
        "name": "own",
        "project": lambda *a: a[0],
        "reweights_to": ("age",),
        "cell_projection": cells,
    }
    for bad, message in (
        ({"cell_series": SYNTHETIC, "cells_projected": "false"}, "True, False or"),
        (
            {"cell_series": {("age",): SYNTHETIC}, "cells_projected": {"age": "no"}},
            "not True or False",
        ),
        (
            {
                "cell_series": {"age": SYNTHETIC, ("age",): "synthetic.other"},
                "cells_projected": {"age": False},
            },
            "margin \\('age',\\) twice",
        ),
        (
            {
                "cell_series": {("age",): SYNTHETIC},
                "cells_projected": {"age": False, ("age",): True},
            },
            "margin \\('age',\\) twice",
        ),
        (
            {"cell_series": {("age", "age"): SYNTHETIC}, "cells_projected": True},
            "repeats a column",
        ),
        (
            {
                "reweights_to": ("age", "age"),
                "cell_series": SYNTHETIC,
                "cells_projected": False,
            },
            "more than once",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            ProjectionMethod(**{**own, **bad})
    method = ProjectionMethod(
        **{
            **own,
            "reweights_to": iter(["age"]),
            "cell_series": SYNTHETIC,
            "cells_projected": False,
        }
    )
    assert method.reweights_to == ("age",)
    assert method.fitted_cells(inputs, ("age",)) == (SYNTHETIC, False)


def test_a_repeated_column_is_another_statistic_and_refused():
    """A quantity summing ("benefit", "benefit_b", "benefit_b") counts
    ``benefit_b`` twice, while the total's statistic is the set of its
    columns: compared as sets the two would look alike, and the repeat could
    be targeted, or refused for disagreeing with the total. Repeats are
    refused in every collection of column names, iterators included."""
    for columns in (
        ("benefit", "benefit_b", "benefit_b"),
        iter(["benefit", "benefit_b", "benefit_b"]),
    ):
        with pytest.raises(
            ValueError, match=r"amount_columns names \['benefit_b'\] more than once"
        ):
            Quantity("twice", "synthetic", "person", (AMOUNT,), columns)
    with pytest.raises(
        ValueError, match=r"count_margin names \['age'\] more than once"
    ):
        Quantity("twice", "synthetic", "person", (COUNT,), count_margin=("age", "age"))
    with pytest.raises(ValueError, match="names no amount columns"):
        Quantity("empty", "synthetic", "person", (AMOUNT,), iter([]))
    assert Quantity(
        "once", "synthetic", "person", (AMOUNT,), iter(["benefit", "benefit_b"])
    ).amount_columns == ("benefit", "benefit_b")
    # A bare string would read as its characters.
    for label in ("amount_columns", "metrics"):
        given = {"amount_columns": ("benefit",), "metrics": (AMOUNT,), label: "ab"}
        with pytest.raises(ValueError, match=f"{label} is a sequence, not one"):
            Quantity("bare", "synthetic", "person", **given)
    with pytest.raises(ValueError, match="count_margin is a sequence, not one"):
        Quantity("bare", "synthetic", "person", (COUNT,), count_margin="age")
    with pytest.raises(ValueError, match="not a column name"):
        Quantity("odd", "synthetic", "person", (AMOUNT,), ("benefit", 3))
    with pytest.raises(ValueError, match="not one string"):
        Filter("state", values="CA")
    assert Filter("state", values=iter(["CA"])).values == ("CA",)


def test_margins_are_sets_of_columns_in_any_order():
    """A method's margin is a set of columns: ("age", "is_female") and
    ("is_female", "age") name one margin, so naming both is refused, and a
    flag keyed in the other order is matched to the margin its cell_series
    names. A flag mapping needs a series mapping, and a margin key must be
    column names."""
    frame, inputs, _ = _small_case()
    cells = ("age", "is_female")
    own = {
        "name": "own",
        "project": lambda *a: a[0],
        "reweights_to": cells,
        "cell_projection": _demographics(frame, {}, cells),
    }
    with pytest.raises(ValueError, match="twice"):
        ProjectionMethod(
            **own,
            cell_series={cells: SYNTHETIC, ("is_female", "age"): "synthetic.other"},
            cells_projected=True,
        )
    with pytest.raises(ValueError, match="twice"):
        ProjectionMethod(
            **own,
            cell_series={cells: SYNTHETIC},
            cells_projected={cells: True, ("is_female", "age"): False},
        )
    method = ProjectionMethod(
        **own,
        cell_series={cells: SYNTHETIC},
        cells_projected={("is_female", "age"): True},
    )
    assert dict(method.cells_projected) == {cells: True}
    assert method.fitted_cells(inputs, ("age",)) == (SYNTHETIC, True)
    with pytest.raises(ValueError, match="cells_projected by margin"):
        ProjectionMethod(**own, cell_series=SYNTHETIC, cells_projected={cells: True})
    with pytest.raises(ValueError, match="not a tuple of column names"):
        ProjectionMethod(**own, cell_series={5: SYNTHETIC}, cells_projected=True)
    with pytest.raises(ValueError, match="reweights_to is a sequence, not one string"):
        ProjectionMethod(
            **{**own, "reweights_to": "age"},
            cell_series=SYNTHETIC,
            cells_projected=False,
        )


def test_inputs_actuals_and_years_are_typed_not_coerced():
    """A string, a boolean or a float is not read as a number or a year: a
    total of "1000" or True, a year of 2023.9, a mapping of flags where a set
    of slots belongs, or a list where a mapping belongs is refused, not
    coerced. One-shot iterables of methods and quantities are scored as
    given."""
    frame, inputs, actuals = _small_case()
    for slots in ({DEMOGRAPHICS_INPUT: True}, DEMOGRAPHICS_INPUT, 3):
        with pytest.raises(BackcastInputError, match="set of input slots"):
            replace(inputs, projected_inputs=slots)
    for total in ("1000", True):
        with pytest.raises(BackcastInputError, match="must be real numbers"):
            replace(inputs, population={BASE: total, TARGET: 1_000.0})
    with pytest.raises(BackcastInputError, match="series_ids maps totals"):
        replace(inputs, series_ids=[("benefit_total", SYNTHETIC)])
    with pytest.raises(BackcastInputError, match="column_series maps columns"):
        replace(inputs, column_series=[("benefit", "benefit_total")])
    actual = {
        "quantity": "people",
        "year": BASE,
        "period": "calendar_year",
        "source": SOURCE,
        "series": SYNTHETIC,
        "kind": OUTTURN,
    }
    for values in ({COUNT: "1"}, {COUNT: True}):
        with pytest.raises(BackcastInputError, match="not a real number"):
            Actual(**actual, values=values)
    with pytest.raises(BackcastInputError, match="maps metrics to numbers"):
        Actual(**actual, values=[1.0])
    for year in (2023.9, True, "2023"):
        with pytest.raises(BackcastInputError, match="must be an integer"):
            actuals_from_frame(
                frame,
                (OLD,),
                year=year,
                period="calendar_year",
                series=SYNTHETIC,
                source=SOURCE,
            )
        with pytest.raises(BackcastInputError, match="must be integers"):
            _run(frame, inputs, actuals, base_year=year)
    given = _run(frame, inputs, actuals)
    once = _run(
        frame,
        inputs,
        actuals,
        methods=iter([uniform_growth()]),
        quantities=iter([OLD]),
    )
    pd.testing.assert_frame_equal(once.table, given.table)


# --------------------------------------------------------------------------
# Survey-to-survey backcast
# --------------------------------------------------------------------------


def _carry_forward(frame, base_year, target_year, inputs):  # noqa: ARG001
    """A known-wrong method: the base frame, relabelled as the target year."""
    return Frame(
        {entity: frame.table(entity) for entity in frame.entities},
        frame.schema,
        {"household": frame.weights_for("household")},
        metadata={**frame.metadata, "projection_year": target_year},
    )


def _later_survey(base: Frame) -> Frame:
    """The next survey year: old households 30% more numerous, every benefit
    2% higher."""
    person = base.person.copy()
    person["benefit"] = person["benefit"] * 1.02
    weights = base.weights_for("household").values * np.where(
        base.person["age"].to_numpy() == 70, 1.30, 1.0
    )
    return Frame(
        {"person": person, "household": base.table("household")},
        SCHEMA,
        {"household": Weights(values=weights, kind=WeightKind.CALIBRATED)},
        metadata={"time_period": TARGET},
    )


def test_survey_to_survey_backcast_scores_a_known_wrong_method_worst():
    """Project one survey year and score it against the next year of the
    same survey, measured with :func:`actuals_from_frame`. Static aging to
    the later survey's cells recovers the shift; uniform growth misses part
    of it; carrying the base forward unchanged misses all of it and must
    score worst on counts."""
    survey = "synthetic.survey"
    base = _frame(metadata={"time_period": BASE})
    later = _later_survey(base)
    columns = ("age", "is_female")
    cells = pd.concat(
        [
            _cells(base, columns).assign(year=BASE),
            _cells(later, columns).assign(year=TARGET),
        ]
    )

    def benefit_total(frame):
        return float(
            (frame.resolve_weights("person").values * frame.person["benefit"]).sum()
        )

    inputs = ProjectionInputs(
        demographics=DemographicProjection(counts=cells, cells=columns),
        population={
            year: float(frame.resolve_weights("person").values.sum())
            for year, frame in ((BASE, base), (TARGET, later))
        },
        series=SeriesProjection(
            totals={
                "benefit_total": {
                    BASE: benefit_total(base),
                    TARGET: benefit_total(later),
                }
            }
        ),
        column_series={"benefit": "benefit_total"},
        vintage=REALIZED,
        demographics_series=survey,
        population_series=survey,
        series_ids={"benefit_total": survey},
    )
    quantities = (RECIPIENTS, OLD)
    actuals = [
        *actuals_from_frame(
            base,
            quantities,
            year=BASE,
            period="calendar_year",
            series=survey,
            source=SOURCE,
        ),
        *actuals_from_frame(
            later,
            quantities,
            year=TARGET,
            period="calendar_year",
            series=survey,
            source=SOURCE,
        ),
    ]
    result = backcast(
        base,
        base_year=BASE,
        target_year=TARGET,
        methods=(
            uniform_growth(),
            STATIC,
            ProjectionMethod(name="carry_forward", project=_carry_forward),
        ),
        inputs=inputs,
        quantities=quantities,
        actuals=actuals,
    )
    actual = _row(result, "carry_forward", RECIPIENTS.name, COUNT)
    assert actual["actual_growth"] == pytest.approx(1.30)
    assert actual["level_ratio_base"] == pytest.approx(1.0)
    common = result.common_summary().set_index(["method", "metric"])
    error = common["mean_abs_log_growth_error"]
    assert (
        error[("static_aging", COUNT)]
        < error[("uniform_per_capita", COUNT)]
        < error[("carry_forward", COUNT)]
    )
    assert error[("carry_forward", COUNT)] == pytest.approx(math.log(1.30))
    assert error[("static_aging", COUNT)] < 0.01
    # The cells came from the same survey, so static aging fitted each 65+
    # cell; their sum stays evidence, marked as having fitted constituents.
    old = _row(result, "static_aging", OLD.name, COUNT)
    assert old["role"] == HELD_OUT
    assert old["constituents_fitted"]


def test_actuals_from_frame_refuses_a_frame_for_another_year():
    frame = _frame(metadata={"time_period": BASE})
    with pytest.raises(BackcastInputError, match="describes 2023, not 2024"):
        actuals_from_frame(
            frame,
            (OLD,),
            year=TARGET,
            period="calendar_year",
            series=SYNTHETIC,
            source=SOURCE,
        )


def test_actuals_from_frame_reads_its_quantities_as_a_collection():
    """A mapping of quantities would read as its keys; one is refused, as
    by every other declaration that takes a collection."""
    frame = _frame(metadata={"time_period": BASE})
    with pytest.raises(BackcastInputError, match="quantities is a sequence, not a"):
        actuals_from_frame(
            frame,
            {OLD: False},
            year=BASE,
            period="calendar_year",
            series=SYNTHETIC,
            source=SOURCE,
        )
    once = actuals_from_frame(
        frame,
        iter((OLD,)),
        year=BASE,
        period="calendar_year",
        series=SYNTHETIC,
        source=SOURCE,
    )
    assert [actual.quantity for actual in once] == [OLD.name]


def test_mixed_vintage_inputs_are_labelled():
    frame, inputs, actuals = _small_case()
    mixed = ProjectionInputs(
        demographics=inputs.demographics,
        population=inputs.population,
        series=inputs.series,
        column_series=inputs.column_series,
        vintage=MIXED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids=inputs.series_ids,
        projected_inputs=frozenset({"benefit_total"}),
    )
    result = _run(frame, mixed, actuals)
    assert result.vintage == MIXED
    assert "neither the method alone nor a real-time forecast" in backcast_markdown(
        result
    )


# --------------------------------------------------------------------------
# More fail-closed checks
# --------------------------------------------------------------------------


def test_refuses_actuals_from_two_series_across_years():
    frame, inputs, actuals = _small_case()
    switched = [
        a
        if a.year == BASE
        else Actual(
            a.quantity,
            a.year,
            a.period,
            a.values,
            a.source,
            series="other",
            kind=OUTTURN,
        )
        for a in actuals
    ]
    with pytest.raises(BackcastInputError, match="different series"):
        _run(frame, inputs, switched)


def test_refuses_a_non_positive_actual():
    frame, inputs, actuals = _small_case()
    zero = [
        a
        if a.year == BASE
        else Actual(
            a.quantity,
            a.year,
            a.period,
            {COUNT: 0.0},
            a.source,
            series=a.series,
            kind=OUTTURN,
        )
        for a in actuals
    ]
    with pytest.raises(BackcastInputError, match="non-positive"):
        _run(frame, inputs, zero)


#: The unfiltered person count: targeted under uniform growth.
PEOPLE = Quantity(name="people", family="synthetic", entity="person", metrics=(COUNT,))


def _one_person(
    weight: float, metadata: dict | None = None, *, benefit: float = 0.0
) -> Frame:
    person = pd.DataFrame(
        {
            "person_id": np.array([0], dtype="int64"),
            "person_household_id": np.array([0], dtype="int64"),
            "age": [30],
            "is_female": [False],
            "receives_benefit": [False],
            "benefit": [benefit],
        }
    )
    household = pd.DataFrame({"household_id": np.array([0], dtype="int64")})
    return Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.array([weight]), kind=WeightKind.CALIBRATED)},
        metadata=metadata,
    )


#: An unfiltered amount over the one benefit column, targeted by a method
#: that preserves the column's total.
BENEFITS = Quantity(
    name="benefits",
    family="synthetic",
    entity="person",
    metrics=(AMOUNT,),
    amount_columns=("benefit",),
)


def _people_actuals(quantity: Quantity, metric: str, levels) -> ActualSet:
    return ActualSet(
        Actual(
            quantity.name,
            year,
            "calendar_year",
            {metric: value},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
        for year, value in zip((BASE, TARGET), levels, strict=True)
    )


def _returns(name: str, frame: Frame, **declarations) -> ProjectionMethod:
    return ProjectionMethod(name=name, project=lambda *_: frame, **declarations)


@pytest.mark.parametrize(
    ("base", "target"), [(1e200, 1e-200), (1e-200, 1e200)], ids=["under", "over"]
)
def test_refuses_an_input_whose_growth_is_not_a_finite_positive_factor(base, target):
    """A series total, mapped to a column, that grows from 1e200 to 1e-200,
    or the reverse. Every method that preserves a total applies it to its
    columns as a factor, and this one underflows to zero or overflows, so
    the run is refused before any method runs. The round-12 review's case:
    the population, which static aging does not read, is refused only by
    uniform growth, which applies it."""
    frame, inputs, actuals = _small_case()
    total = replace(
        inputs,
        series=SeriesProjection(totals={"benefit_total": {BASE: base, TARGET: target}}),
    )
    with pytest.raises(BackcastInputError, match="the harness refuses it"):
        total.require_years(BASE, TARGET)
    with pytest.raises(BackcastInputError, match="Input 'benefit_total' grows"):
        _run(
            _one_person(1.0),
            total,
            _people_actuals(PEOPLE, COUNT, (1.0, 1.0)),
            quantities=(PEOPLE,),
        )
    # A total no column maps to is applied by no method: not refused.
    unmapped = replace(
        inputs,
        series=SeriesProjection(
            totals={**inputs.series.totals, "other": {BASE: base, TARGET: target}}
        ),
        series_ids={**inputs.series_ids, "other": SYNTHETIC},
    )
    unmapped.require_years(BASE, TARGET)
    population = replace(inputs, population={BASE: base, TARGET: target})
    population.require_years(BASE, TARGET)
    aged = _row(
        _run(frame, population, actuals, methods=(static_aging_method(),)),
        "static_aging",
        OLD.name,
        COUNT,
    )
    assert math.isfinite(aged["log_growth_error"])
    with pytest.raises(
        BackcastInputError, match="Uniform growth would scale every weight by"
    ):
        _run(frame, population, actuals)
    for levels in ((1.0, 0.0), (1.0, -1.0), (0.0, 1.0)):
        sign = replace(
            inputs,
            series=SeriesProjection(
                totals={"benefit_total": dict(zip((BASE, TARGET), levels, strict=True))}
            ),
        )
        with pytest.raises(BackcastInputError, match="the harness refuses it"):
            sign.require_years(BASE, TARGET)


def test_uniform_growth_refuses_a_per_capita_factor_out_of_range():
    """A population factor that is finite and positive but so small that the
    total's per-capita factor overflows is refused by name, not by the
    scaling's own error."""
    frame, inputs, actuals = _small_case()
    tiny = replace(
        inputs,
        population={BASE: 1e200, TARGET: 1e-100},
        series=SeriesProjection(totals={"benefit_total": {BASE: 1.0, TARGET: 1e10}}),
    )
    with pytest.raises(
        BackcastInputError,
        match="Uniform growth would scale column 'benefit' .*, its growth over "
        "the population's growth of 1e-300",
    ):
        _run(frame, tiny, actuals)
    # A finite population growth that takes a weight past a float's range is
    # refused by name too, not by the weights' own check.
    huge = replace(inputs, population={BASE: 1e-100, TARGET: 1e206})
    with pytest.raises(
        BackcastInputError, match="weights by the population's growth, .* past a"
    ):
        _run(frame, huge, actuals)


@pytest.mark.parametrize(
    ("base", "target"), [(1e200, 1e-200), (1e-200, 1e200)], ids=["under", "over"]
)
def test_scores_a_growth_whose_factor_is_beyond_a_float(base, target):
    """An actual that grows by a factor a float cannot hold (1e-400, 1e400)
    is still scored: growth is a difference of logs of the levels. A method
    that predicts the actual's levels exactly scores an error of zero and a
    complete summary."""
    _, inputs, _ = _small_case()
    later = _one_person(target, {"projection_year": TARGET})
    result = _run(
        _one_person(base),
        inputs,
        _people_actuals(PEOPLE, COUNT, (base, target)),
        methods=(_returns("returns_the_target", later),),
        quantities=(PEOPLE,),
    )
    row = _row(result, "returns_the_target", PEOPLE.name, COUNT)
    assert row["role"] == HELD_OUT
    assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-12)
    # The shown factors are what a float holds: zero below its range and
    # infinite above it (null in the JSON report), never the other.
    shown = 0.0 if target < base else math.inf
    assert row["predicted_growth"] == row["actual_growth"] == shown
    # Their ratio is read from the log error, not divided: 0/0 and inf/inf
    # would be NaN.
    assert row["growth_ratio"] == pytest.approx(1.0, abs=1e-12)
    summary = result.summary().iloc[0]
    assert bool(summary["complete"])
    assert summary["mean_abs_log_growth_error"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("predicted", "actual"), [(1e250, 1e-250), (1e-250, 1e250)], ids=["high", "low"]
)
def test_scores_a_log_error_whose_ratio_is_beyond_a_float(predicted, actual):
    """The round-11 review's case: a held-out prediction that grows by
    1e250 against an actual that grows by 1e-250, or the reverse. Both
    factors are finite and positive; their quotient is not, but the log
    error, about plus or minus 1151.29, is, and it is scored."""
    _, inputs, _ = _small_case()
    later = _one_person(predicted, {"projection_year": TARGET})
    result = _run(
        _one_person(1.0),
        inputs,
        _people_actuals(PEOPLE, COUNT, (1.0, actual)),
        methods=(_returns("extreme", later),),
        quantities=(PEOPLE,),
    )
    row = _row(result, "extreme", PEOPLE.name, COUNT)
    expected = math.log(predicted) - math.log(actual)
    assert abs(expected) == pytest.approx(1000 * math.log(10) / 2)
    assert row["role"] == HELD_OUT
    assert row["log_growth_error"] == pytest.approx(expected, rel=1e-12)
    summary = result.summary().iloc[0]
    assert bool(summary["complete"])
    assert summary["max_abs_log_growth_error"] == pytest.approx(
        abs(expected), rel=1e-12
    )
    # The Markdown row shows both factors compactly and the scored log error
    # beside a ratio no float holds.
    ratio = "n/a" if expected > 0 else "0.0000"
    assert (
        f"| {predicted:.4g} | {actual:.4g} | {ratio} | {expected:.4f} |"
        in backcast_markdown(result)
    )


#: Target-year levels from a base of 1e100: growth factors from 5e-324 (the
#: smallest subnormal float, where division keeps about one digit) through
#: 1e200.
_SCALES = (5e-224, 1e-150, 1.0, 1e150, 1e300)
#: (prediction, input, actual) multipliers on a scale's target level.
_SPREADS = {
    "alike": (1.0, 1.0, 1.0),
    "within_both": (1 + 8e-10, 1.0, 1 - 8e-10),
    "prediction_off": (0.6, 1.0, 1.0),
    "prediction_just_off": (1 + 1.5e-9, 1.0, 1.0),
    "actual_off": (1.0, 1.0, 1.4),
    "actual_just_off": (1.0, 1.0, 1 + 1.5e-9),
}


def _branch_case(branch: str, base: float, levels):
    """The base frame, inputs, actuals, method and quantity for one
    targeting branch: the unfiltered person count under a method that
    targets the population, or an unfiltered amount over one column under a
    method that preserves the column's total. Prediction, input and actual
    all start at ``base``."""
    predicted, given, actual = levels
    _, inputs, _ = _small_case()
    later = {"projection_year": TARGET}
    if branch == "population":
        inputs = replace(inputs, population={BASE: base, TARGET: given})
        return (
            _one_person(base),
            inputs,
            _people_actuals(PEOPLE, COUNT, (base, actual)),
            _returns("fits", _one_person(predicted, later), targets_population=True),
            PEOPLE,
            COUNT,
        )
    inputs = replace(
        inputs,
        series=SeriesProjection(totals={"benefit_total": {BASE: base, TARGET: given}}),
    )
    return (
        _one_person(1.0, benefit=base),
        inputs,
        _people_actuals(BENEFITS, AMOUNT, (base, actual)),
        _returns(
            "fits",
            _one_person(1.0, later, benefit=predicted),
            preserves_series_totals=True,
        ),
        BENEFITS,
        AMOUNT,
    )


@pytest.mark.parametrize("branch", ["population", "amount"])
@pytest.mark.parametrize("scale", _SCALES, ids=lambda x: f"{x:g}")
@pytest.mark.parametrize("spread", list(_SPREADS), ids=str)
def test_growth_compares_in_logs_on_both_targeting_branches(branch, scale, spread):
    """The round-11 review's case and its neighbours, on both branches that
    target a row. Prediction, input and actual start at 1e100 and end at a
    scale times a spread. Divided, growth to 3e-224, 5e-224 and 7e-224
    rounds to one subnormal factor, so a 0.6-times growth rate passed both
    checks and scored zero. In logs of the levels: an input and an actual
    of one kind that grow apart are refused; a prediction more than the
    tolerance from its input is held out and scores its exact error; a
    targeted row scores at most twice the tolerance. On the amount branch, a
    total that grows by a factor below a float's normal range (the 5e-224
    scale) is refused before any method runs, since a float holds that
    factor with fewer than 53 bits (round 13); the population, which this
    method does not read, is not."""
    base = 1e100
    levels = tuple(scale * m for m in _SPREADS[spread])
    frame, inputs, actuals, method, quantity, metric = _branch_case(
        branch, base, levels
    )
    predicted, given, actual = (math.log(level) - math.log(base) for level in levels)
    run = {"methods": (method,), "quantities": (quantity,)}
    if branch == "amount" and levels[1] / base < 2.0**-1022:
        with pytest.raises(BackcastInputError, match="above the least normal float"):
            _run(frame, inputs, actuals, **run)
        return
    if abs(given - actual) > SAME_SERIES_GROWTH_RTOL:
        with pytest.raises(BackcastInputError, match="grows by"):
            _run(frame, inputs, actuals, **run)
        return
    row = _row(_run(frame, inputs, actuals, **run), "fits", quantity.name, metric)
    assert row["log_growth_error"] == pytest.approx(predicted - actual, abs=1e-12)
    if abs(predicted - given) <= SAME_SERIES_GROWTH_RTOL:
        assert row["role"] == TARGETED
        assert abs(row["log_growth_error"]) <= 2 * SAME_SERIES_GROWTH_RTOL + 1e-12
    else:
        assert row["role"] == HELD_OUT


def test_log_growth_reads_levels_of_one_sign():
    """Growth is ``log(target) - log(base)``: exact where a quotient would
    round to a subnormal, the magnitudes' ratio for two negative levels, and
    undefined across zero or a sign change."""
    assert _log_growth(1e100, 3e-224) == pytest.approx(
        math.log(3e-224) - math.log(1e100)
    )
    assert _log_growth(1e100, 3e-224) != _log_growth(1e100, 5e-224)
    assert _log_growth(-2.0, -4.0) == pytest.approx(math.log(2.0))
    for base, target in (
        (1.0, -1.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (1.0, math.inf),
        (math.nan, 1.0),
    ):
        assert math.isnan(_log_growth(base, target))


def test_a_prediction_matches_its_input_only_within_the_tolerance():
    """Log growths match within the tolerance, less a bound on their
    rounding, so a difference of exactly 1e-9 does not; NaN, from a level
    that is not finite and positive, never matches, and no prediction is no
    match."""
    assert _shows_fit(0.04, 0.04)
    assert _shows_fit(0.0, 0.9e-9)
    assert not _shows_fit(0.0, SAME_SERIES_GROWTH_RTOL)
    assert not _shows_fit(0.0, 1.1e-9)
    assert not _shows_fit(math.nan, math.nan)
    assert not _shows_fit(math.nan, 0.04)
    assert not _shows_fit(None, 0.04)


@pytest.mark.parametrize(
    ("count", "amount"),
    [(1e-300, 1e300), (1e-300, -1e300), (1e300, 1e-300)],
    ids=["over", "negative_over", "under"],
)
def test_refuses_an_average_a_float_cannot_hold(count, amount):
    """An amount per count that overflows, either way, or that a positive
    amount underflows below a float's full precision would score a rounded
    growth or none."""
    with pytest.raises(BackcastInputError, match="amount per count"):
        Actual(
            "q",
            BASE,
            "calendar_year",
            {COUNT: count, AMOUNT: amount},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )


def test_refuses_a_number_a_float_cannot_hold():
    """An integer too large for a float is refused as a number, not raised
    as an ``OverflowError``."""

    def actual(value):
        return Actual(
            "q",
            BASE,
            "calendar_year",
            {COUNT: value},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )

    with pytest.raises(BackcastInputError, match="not a real number a float can"):
        actual(10**400)
    from decimal import Decimal

    # A decimal or a fraction is a real number a float holds to one rounding.
    assert actual(Decimal("2.5")).values[COUNT] == 2.5
    assert actual(Fraction(1, 3)).values[COUNT] == pytest.approx(1 / 3)
    _, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="real numbers a float can.*2024: 1"):
        replace(inputs, population={BASE: 1.0, TARGET: 10**400})
    # A population value or year whose repr fails is named by its type.
    broken = _NotIterable()
    with pytest.raises(BackcastInputError, match="2023: a _NotIterable"):
        replace(inputs, population={BASE: broken, TARGET: 1.0})
    with pytest.raises(BackcastInputError, match="a _NotIterable: '1'"):
        replace(inputs, population={broken: "1", TARGET: 1.0})
    # A series value that is not a real number is refused by name and year,
    # in a total or an index, mapped to a column or not: a string or a
    # boolean, which float() would read, a complex number, whose imaginary
    # part it would drop, None, a large integer, and a value whose repr
    # fails, named by its type.
    for value, shown in (
        (10**400, "1" * 1),
        ("1000", "'1000'"),
        (True, "True"),
        (None, "None"),
        (np.complex128(2.0), r"np\.complex128"),
        (broken, "a _NotIterable"),
    ):
        indexed = SeriesProjection(
            totals={"benefit_total": {BASE: 1.0, TARGET: 1.1}},
            indices={"idx": {BASE: 1.0, TARGET: value}},
        )
        for series, column_series in (
            (
                SeriesProjection(totals={"benefit_total": {BASE: 1.0, TARGET: value}}),
                inputs.column_series,
            ),
            (indexed, inputs.column_series),
            (indexed, {**inputs.column_series, "rent": "idx"}),
            (
                SeriesProjection(
                    totals={
                        "benefit_total": {BASE: 1.0, TARGET: 1.1},
                        "unmapped": {BASE: 1.0, TARGET: value},
                    }
                ),
                inputs.column_series,
            ),
        ):
            name = next(
                name
                for table in (series.totals, series.indices)
                for name, values in table.items()
                if values[TARGET] is value
            )
            with pytest.raises(
                BackcastInputError,
                match=f"Series '{name}' in 2024 is {shown}.*, not a real number a "
                "float can hold",
            ):
                replace(
                    inputs,
                    series=series,
                    column_series=column_series,
                    series_ids={name: SYNTHETIC for name in series.totals},
                ).require_years(BASE, TARGET)
    # A decimal series value is read.
    replace(
        inputs,
        series=SeriesProjection(
            totals={"benefit_total": {BASE: Decimal("1"), TARGET: Fraction(11, 10)}}
        ),
    ).require_years(BASE, TARGET)


#: The average of the one benefit column.
AVERAGE_BENEFIT = Quantity(
    name="average_benefit",
    family="synthetic",
    entity="person",
    metrics=(AVERAGE,),
    amount_columns=("benefit",),
)


def _cancelling_frame(
    benefits, metadata: dict | None = None, heavy: float = 2.0**1000
) -> Frame:
    """Three one-person households weighted ``heavy``, ``heavy`` and 1."""
    person = pd.DataFrame(
        {
            "person_id": np.arange(3, dtype="int64"),
            "person_household_id": np.arange(3, dtype="int64"),
            "age": [30, 30, 30],
            "is_female": [False, False, False],
            "receives_benefit": [False, False, False],
            "benefit": np.asarray(benefits, dtype=float),
        }
    )
    household = pd.DataFrame({"household_id": np.arange(3, dtype="int64")})
    return Frame(
        {"person": person, "household": household},
        SCHEMA,
        {
            "household": Weights(
                values=np.array([heavy, heavy, 1.0]),
                kind=WeightKind.CALIBRATED,
            )
        },
        metadata=metadata,
    )


def test_an_average_grows_as_its_amount_less_its_count():
    """The round-12 review's case. The recipient count stays 2**1000 (the
    third person's weight of 1 rounds away) and the weighted amount grows by
    exactly 4/3, from 3 * 2**-75 to 4 * 2**-75, as the first two persons'
    amounts of 1 and -1 cancel: normal amounts and weights. Both averages
    round to one subnormal, 2**-1073, so growth read from the averages is
    zero; read from the amount and the count it is log(4/3), and that is the
    error against an actual average that does not grow. A survey average
    measured as an actual is refused below a float's full precision."""
    tiny = 2.0**-75
    base = _cancelling_frame([1.0, -1.0, 3 * tiny])
    later = _cancelling_frame([1.0, -1.0, 4 * tiny], {"projection_year": TARGET})
    before, after = (measure_quantity(each, AVERAGE_BENEFIT) for each in (base, later))
    assert before[AVERAGE] == after[AVERAGE] == 2.0**-1073
    assert before[COUNT] == after[COUNT] == 2.0**1000
    assert after[AMOUNT] / before[AMOUNT] == 4 / 3
    _, inputs, _ = _small_case()
    result = _run(
        base,
        inputs,
        _people_actuals(AVERAGE_BENEFIT, AVERAGE, (1.0, 1.0)),
        methods=(_returns("rounds", later),),
        quantities=(AVERAGE_BENEFIT,),
    )
    row = _row(result, "rounds", AVERAGE_BENEFIT.name, AVERAGE)
    assert row["role"] == HELD_OUT
    assert row["log_growth_error"] == pytest.approx(math.log(4 / 3), rel=1e-12)
    assert row["predicted_growth"] == pytest.approx(4 / 3, rel=1e-12)
    # Weighted 2**1023, both averages round to zero. The base frame's
    # average is checked by its amount and count, the levels its growth
    # reads, so it scores the same error rather than being refused.
    heavy = 2.0**1023
    base_zero = _cancelling_frame([1.0, -1.0, 3 * tiny], heavy=heavy)
    later_zero = _cancelling_frame(
        [1.0, -1.0, 4 * tiny], {"projection_year": TARGET}, heavy=heavy
    )
    assert measure_quantity(base_zero, AVERAGE_BENEFIT)[AVERAGE] == 0.0
    zero_row = _row(
        _run(
            base_zero,
            inputs,
            _people_actuals(AVERAGE_BENEFIT, AVERAGE, (1.0, 1.0)),
            methods=(_returns("rounds", later_zero),),
            quantities=(AVERAGE_BENEFIT,),
        ),
        "rounds",
        AVERAGE_BENEFIT.name,
        AVERAGE,
    )
    assert zero_row["log_growth_error"] == pytest.approx(math.log(4 / 3), rel=1e-12)
    with pytest.raises(BackcastInputError, match="amount per count"):
        actuals_from_frame(
            base,
            (AVERAGE_BENEFIT,),
            year=BASE,
            period="calendar_year",
            series=SYNTHETIC,
            source=SOURCE,
        )
    # A normal survey average is derived from the measured amount and count.
    (measured,) = actuals_from_frame(
        _frame(),
        (AVERAGE_BENEFIT,),
        year=BASE,
        period="calendar_year",
        series=SYNTHETIC,
        source=SOURCE,
    )
    expected = measure_quantity(_frame(), AVERAGE_BENEFIT)
    assert dict(measured.values) == {
        COUNT: expected[COUNT],
        AMOUNT: expected[AMOUNT],
        AVERAGE: expected[AVERAGE],
    }


def _households_frame(
    weights, benefits, households, metadata=None, dtype=float
) -> Frame:
    """Persons with ``benefits`` (of ``dtype``), in ``households`` (one id
    per person), each household weighted by ``weights``."""
    n = len(benefits)
    person = pd.DataFrame(
        {
            "person_id": np.arange(n, dtype="int64"),
            "person_household_id": np.asarray(households, dtype="int64"),
            "age": [30] * n,
            "is_female": [False] * n,
            "receives_benefit": [False] * n,
            "benefit": np.asarray(benefits, dtype=dtype),
        }
    )
    household = pd.DataFrame({"household_id": np.arange(len(weights), dtype="int64")})
    return Frame(
        {"person": person, "household": household},
        SCHEMA,
        {
            "household": Weights(
                values=np.asarray(weights, dtype=float), kind=WeightKind.CALIBRATED
            )
        },
        metadata=metadata,
    )


def test_a_frame_amount_is_its_exact_weighted_sum():
    """Values of both signs that cancel keep their precision: three persons
    with 2**60, 1 and -2**60 sum to 1, where adding in turn loses the 1. A
    household whose members cancel that way receives 1, so it is counted.
    Over random weights and values that cancel, the amount is the exact
    weighted sum, rounded once."""
    persons = _households_frame([1.0, 1.0, 1.0], [2.0**60, 1.0, -(2.0**60)], [0, 1, 2])
    measured = measure_quantity(persons, AVERAGE_BENEFIT)
    assert (measured[AMOUNT], measured[COUNT]) == (1.0, 2.0)
    one_household = _households_frame([3.0], [2.0**60, 1.0, -(2.0**60)], [0, 0, 0])
    per_household = Quantity(
        "per_household", "synthetic", "household", (COUNT, AMOUNT), ("benefit",)
    )
    measured = measure_quantity(one_household, per_household)
    assert (measured[AMOUNT], measured[COUNT]) == (3.0, 3.0)
    from microcosm.calibrate.backcast import _weighted_sum

    rng = np.random.default_rng(7)
    for _ in range(100):
        weights = rng.uniform(0.1, 10.0, 12)
        values = rng.standard_normal(12) * 10.0 ** rng.integers(-5, 16, 12)
        values[-1] = -float(np.sum(weights[:-1] * values[:-1])) / weights[-1]
        total, precise = _weighted_sum(weights, values)
        exact = sum(
            Fraction(w) * Fraction(v) for w, v in zip(weights, values, strict=True)
        )
        assert total == float(exact)
        assert precise


def test_an_amount_a_float_cannot_measure_is_not_scored():
    """The round-12 verify's case. A person weighted 0.8 with a benefit of
    1e-323 (twice the smallest subnormal) has a weighted amount of 8e-324,
    which rounds to 1e-323, so a prediction that grows 0.8 times as fast as
    its input passed for a fit and was targeted with an error of zero. Such
    an amount is not measured to full precision: the prediction is held out
    and unscorable, a base frame with one is refused, and so is a survey
    actual."""
    tiny = 2 * 5e-324
    _, inputs, _ = _small_case()
    inputs = replace(
        inputs,
        series=SeriesProjection(totals={"benefit_total": {BASE: 1e-300, TARGET: tiny}}),
    )
    later = _one_person(0.8, {"projection_year": TARGET}, benefit=tiny)
    result = _run(
        _one_person(1.0, benefit=1e-300),
        inputs,
        _people_actuals(BENEFITS, AMOUNT, (1e-300, tiny)),
        methods=(_returns("fits", later, preserves_series_totals=True),),
        quantities=(BENEFITS,),
    )
    row = _row(result, "fits", BENEFITS.name, AMOUNT)
    assert row["role"] == HELD_OUT
    assert math.isnan(row["log_growth_error"])
    assert not bool(result.summary().iloc[0]["complete"])
    assert math.isnan(measure_quantity(later, BENEFITS)[AMOUNT])
    with pytest.raises(BackcastInputError, match="not measured to 1e-12"):
        _run(
            _one_person(0.8, benefit=tiny),
            inputs,
            _people_actuals(BENEFITS, AMOUNT, (tiny, tiny)),
            quantities=(BENEFITS,),
        )
    with pytest.raises(BackcastInputError, match="cannot stand as an actual"):
        actuals_from_frame(
            _one_person(0.8, benefit=tiny),
            (BENEFITS,),
            year=BASE,
            period="calendar_year",
            series=SYNTHETIC,
            source=SOURCE,
        )
    # A subnormal amount whose products are exact is measured in full.
    assert MEASUREMENT_RTOL == 1e-12
    assert measure_quantity(_one_person(1.0, benefit=tiny), BENEFITS)[AMOUNT] == tiny
    # Each product is its own weight times its own value: past a zero value
    # and a zero weight, 3 and 1.6 smallest subnormals sum to 4.6, which
    # rounds to 5, a fifth too much.
    from microcosm.calibrate.backcast import _weighted_sum

    assert _weighted_sum(
        np.array([5.0, 0.0, 1.0, 0.8]), np.array([0.0, 7.0, 3 * 5e-324, tiny])
    ) == (5 * 5e-324, False)


def test_a_negative_total_never_fits_a_positive_amount():
    """The round-12 verify's case: a total negative in both years grows, in
    magnitude, as the positive amount it is mapped to, so their log growths
    agree. The row's amount and its actuals are positive, so the total
    measures another statistic: the row is held out, and scores its error."""
    _, inputs, _ = _small_case()
    inputs = replace(
        inputs,
        series=SeriesProjection(totals={"benefit_total": {BASE: -1.0, TARGET: -1.1}}),
    )
    later = _one_person(1.0, {"projection_year": TARGET}, benefit=1.1)
    result = _run(
        _one_person(1.0, benefit=1.0),
        inputs,
        _people_actuals(BENEFITS, AMOUNT, (1.0, 1.1)),
        methods=(_returns("fits", later, preserves_series_totals=True),),
        quantities=(BENEFITS,),
    )
    row = _row(result, "fits", BENEFITS.name, AMOUNT)
    assert row["role"] == HELD_OUT
    assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-12)


def test_aggregation_ratios_a_float_cannot_hold_fix_no_multiplier():
    """The round-12 review's case: three one-person households weighted
    1e-300, whose persons weigh 1e10, 2e10 and 3e10. Each household's summed
    person weight over its own is 1e310, 2e310 or 3e310, three ratios that
    all divide to infinity, so they passed for one multiplier and the
    broadcast amount was targeted. As logs they differ: the weights fix no
    multiplier and the row is held out, though the method's prediction
    happens to double as the total does."""

    def frame(amounts, metadata=None):
        return Frame(
            {
                "person": pd.DataFrame(
                    {
                        "person_id": np.arange(3, dtype="int64"),
                        "person_household_id": np.arange(3, dtype="int64"),
                        "age": [30, 30, 30],
                    }
                ),
                "household": pd.DataFrame(
                    {
                        "household_id": np.arange(3, dtype="int64"),
                        "household_benefit": np.asarray(amounts) * 1e100,
                    }
                ),
            },
            SCHEMA,
            {
                "household": Weights(
                    values=np.full(3, 1e-300), kind=WeightKind.CALIBRATED
                ),
                "person": Weights(
                    values=np.array([1e10, 2e10, 3e10]), kind=WeightKind.CALIBRATED
                ),
            },
            metadata=metadata,
        )

    from microcosm.calibrate.backcast import _member_weight_logs, _one_factor_logs

    base = frame([1.0, 1.0, 1.0])
    later = frame([1.0, 4.0, 1.0], {"projection_year": TARGET})
    per_person = Quantity(
        "per_person", "synthetic", "person", (AMOUNT,), ("household_benefit",)
    )
    total = 3e100 * 1e-300
    inputs = _one_total_inputs(
        _age_projection({30: 6e10}, {30: 6e10}),
        {"household_benefit": "hh"},
        {"hh": {BASE: total, TARGET: 2 * total}},
    )
    result = _run(
        base,
        inputs,
        _people_actuals(per_person, AMOUNT, (6e110, 1.2e111)),
        methods=(_returns("broadcasts", later, preserves_series_totals=True),),
        quantities=(per_person,),
    )
    row = _row(result, "broadcasts", "per_person", AMOUNT)
    assert row["role"] == HELD_OUT
    assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-12)
    assert _member_weight_logs(base, "household") is None
    # Row factors that overflow, or underflow, are not one factor either.
    assert _one_factor_logs(np.array([1e-300, 2e-300]), np.array([1e10, 3e10])) is None
    assert _one_factor_logs(np.array([1.0, -1.0]), np.array([2.0, 2.0])) is None
    # A factor a float cannot hold (1e310), the same on every row, is one.
    assert _one_factor_logs(
        np.array([1e-300, 2e-300]), np.array([1e10, 2e10])
    ) == pytest.approx(np.full(2, math.log(1e10) - math.log(1e-300)), rel=1e-12)


def test_a_column_a_float_does_not_hold_is_refused():
    """The round-13 review's case: three persons weighted 1 with int64
    benefits 2**53, -2**53 and 1 in the base year, and 2**53 + 1, -2**53 and
    1 in the target year, have amounts 1 and 2. A float holds 2**53 + 1 only
    as 2**53, so the target amount measured 1, and a prediction whose amount
    doubled was targeted with no error against a constant total. A column
    holding a value a float does not hold exactly is refused by name;
    integers a float holds are measured exactly."""
    base = _households_frame([1.0] * 3, [2**53, -(2**53), 1], [0, 1, 2], dtype="int64")
    later = _households_frame(
        [1.0] * 3,
        [2**53 + 1, -(2**53), 1],
        [0, 1, 2],
        {"projection_year": TARGET},
        dtype="int64",
    )
    assert later.person["benefit"].dtype == np.int64
    _, inputs, _ = _small_case()
    inputs = replace(
        inputs,
        series=SeriesProjection(totals={"benefit_total": {BASE: 1.0, TARGET: 1.0}}),
    )
    with pytest.raises(
        BackcastInputError,
        match=r"Column 'benefit' holds 9007199254740993, which a float holds only "
        r"as 9007199254740992\.0",
    ):
        _run(
            base,
            inputs,
            _people_actuals(BENEFITS, AMOUNT, (1.0, 1.0)),
            methods=(_returns("fits", later, preserves_series_totals=True),),
            quantities=(BENEFITS,),
        )
    assert measure_quantity(base, BENEFITS)[AMOUNT] == 1.0
    from decimal import Decimal

    from microcosm.calibrate.backcast import _float_values

    held = _float_values(np.array([2**53, -(2**53), 3], dtype="int64"), "c")
    assert held.dtype == np.float64
    assert held.tolist() == [2.0**53, -(2.0**53), 3.0]
    exact = np.array([Decimal("0.5"), Fraction(1, 4), 3, True], dtype=object)
    assert _float_values(exact, "c").tolist() == [0.5, 0.25, 3.0, 1.0]
    for values, match in (
        (np.array([2**64 - 1], dtype="uint64"), "holds 18446744073709551615, "),
        (np.array([10**20 + 1], dtype=object), "holds 100000000000000000001, "),
        (np.array([Decimal("0.1")], dtype=object), r"holds Decimal\('0.1'\), "),
        (np.array(["1.5"], dtype=object), "holds '1.5', "),
        (
            np.array(["1.5"]),
            "holds a value that is not a real number a float can hold: its values are <U3",
        ),
        (
            np.array([10**400], dtype=object),
            "holds a value that is not a real number a",
        ),
        (
            np.array([1, pd.NA], dtype=object),
            "holds a value that is not a real number a",
        ),
        (np.array([1 + 2j]), "holds a value that is not a real number a"),
        (np.array([1.0, np.inf]), "has non-finite values"),
    ):
        with pytest.raises(BackcastInputError, match=f"Column 'c' {match}"):
            _float_values(values, "c")


def test_an_amount_is_summed_exactly_past_a_floats_range():
    """The round-13 review's case: a household weighted 0.5 whose two
    persons each receive 1e308. Its amount, 2e308, is past a float's range,
    but its weighted amount, 1e308, is not: the household is a recipient
    and the amount is 1e308, where summing its members raised
    ``OverflowError``. Terms that overflow as they are added, or as products,
    and then cancel are summed exactly."""
    per_household = Quantity(
        "per_household", "synthetic", "household", (COUNT, AMOUNT), ("benefit",)
    )
    pair = _households_frame([0.5], [1e308, 1e308], [0, 0])
    measured = measure_quantity(pair, per_household)
    assert (measured[AMOUNT], measured[COUNT]) == (1e308, 0.5)
    cancelling = _households_frame(
        [1.0], [1e308, 1e308, -1e308, -1e308, 5.0], [0, 0, 0, 0, 0]
    )
    measured = measure_quantity(cancelling, per_household)
    assert (measured[AMOUNT], measured[COUNT]) == (5.0, 1.0)
    products = _households_frame([4.0, 4.0, 4.0], [1e308, -1e308, 1.0], [0, 1, 2])
    measured = measure_quantity(products, AVERAGE_BENEFIT)
    assert (measured[AMOUNT], measured[COUNT], measured[AVERAGE]) == (4.0, 8.0, 0.5)
    from microcosm.calibrate.backcast import _exact_sum

    assert _exact_sum(np.array([1e308, 1e308, -1e308])) == 1e308
    assert _exact_sum(np.array([1e308, 1e308])) == math.inf
    assert _exact_sum(np.array([-1e308, -1e308])) == -math.inf


def test_every_weighted_sum_is_the_exact_sum_rounded_once():
    """The round-13 review's case: weights 1, 1 and 0.5 times values 1,
    2**-53 and the smallest subnormal sum to 1 + 2**-53 + 2**-1075, just
    above halfway between 1 and the next float, so the sum rounds to
    1 + 2**-52; the third product's lost rounding made it 1. Over random
    weights and values from the smallest subnormal to near a float's
    largest (half of them below 2**-1000), some cancelling, each sum is the exact sum rounded once
    (infinite past a float's range), and is flagged as imprecise exactly
    when that rounding moves it by more than MEASUREMENT_RTOL of it."""
    from microcosm.calibrate.backcast import _weighted_sum

    assert _weighted_sum(
        np.array([1.0, 1.0, 0.5]), np.array([1.0, 2.0**-53, 2.0**-1074])
    ) == (1.0000000000000002, True)
    rng = np.random.default_rng(13)
    flagged = 0
    for _ in range(300):
        n = int(rng.integers(1, 7))
        top = -1000 if rng.random() < 0.5 else 1000
        weights = rng.uniform(0.1, 4.0, n) * 2.0 ** rng.integers(-60, 61, n)
        values = rng.standard_normal(n) * 2.0 ** rng.integers(-1074, top, n)
        if rng.random() < 0.5:
            weights = np.append(weights, weights[0])
            values = np.append(values, -values[0] * (1 + 2.0**-52))
        total, precise = _weighted_sum(weights, values)
        exact = sum(
            (Fraction(w) * Fraction(v) for w, v in zip(weights, values, strict=True)),
            Fraction(0),
        )
        try:
            expected = float(exact)
        except OverflowError:
            expected = math.copysign(math.inf, exact)
        assert total == expected
        moved = math.isfinite(total) and abs(Fraction(total) - exact) > Fraction(
            MEASUREMENT_RTOL
        ) * abs(exact)
        assert precise == (not moved)
        flagged += moved
    assert flagged > 0


def test_aggregation_logs_agree_in_any_order():
    """The round-13 review's case: one-person households weighted 1 whose
    persons weigh 1, exp(9e-10) and exp(-9e-10). The logs of their ratios,
    0, 9e-10 and -9e-10, are each within 1e-9 of the first but 1.8e-9
    apart, so in that order the broadcast amount was targeted, with an
    error of 4.5e-10, and held out in others. The greatest log less the
    least is compared: the weights fix no multiplier in any order, and the
    row is held out and scored."""
    import itertools

    logs = np.array([0.0, 9e-10, -9e-10])
    amounts = np.array([1.0, 4.0, 1.0])

    def frame(order, values, metadata=None):
        return Frame(
            {
                "person": pd.DataFrame(
                    {
                        "person_id": np.arange(3, dtype="int64"),
                        "person_household_id": np.arange(3, dtype="int64"),
                        "age": [30, 30, 30],
                    }
                ),
                "household": pd.DataFrame(
                    {
                        "household_id": np.arange(3, dtype="int64"),
                        "household_benefit": values[order],
                    }
                ),
            },
            SCHEMA,
            {
                "household": Weights(values=np.ones(3), kind=WeightKind.CALIBRATED),
                "person": Weights(
                    values=np.exp(logs[order]), kind=WeightKind.CALIBRATED
                ),
            },
            metadata=metadata,
        )

    per_person = Quantity(
        "per_person", "synthetic", "person", (AMOUNT,), ("household_benefit",)
    )
    people = float(np.exp(logs).sum())
    inputs = _one_total_inputs(
        _age_projection({30: people}, {30: people}),
        {"household_benefit": "hh"},
        {"hh": {BASE: 3.0, TARGET: 6.0}},
    )
    for order in map(list, itertools.permutations(range(3))):
        result = _run(
            frame(order, np.ones(3)),
            inputs,
            _people_actuals(per_person, AMOUNT, (3.0, 6.0)),
            methods=(
                _returns(
                    "broadcasts",
                    frame(order, amounts, {"projection_year": TARGET}),
                    preserves_series_totals=True,
                ),
            ),
            quantities=(per_person,),
        )
        row = _row(result, "broadcasts", "per_person", AMOUNT)
        assert row["role"] == HELD_OUT
        assert row["log_growth_error"] == pytest.approx(4.5e-10, rel=1e-3)
    from microcosm.calibrate.backcast import _within_tolerance

    assert not _within_tolerance(logs)
    assert _within_tolerance(np.array([0.0, 9e-10]))
    assert _within_tolerance(np.zeros(0))
    assert not _within_tolerance(np.array([0.0, math.inf]))


def test_boxed_numpy_integers_and_temporal_columns_are_refused():
    """The round-14 review's cases. An object column holding NumPy integers
    2**53 + 1, -2**53 and 1 was compared with floats as NumPy compares them,
    after rounding the integer to a float, so the doubling of the earlier
    review's case was targeted with no error; each value is now read as a
    Python integer, and the column is refused by name. A column of dates or
    durations, which NumPy stores as integers, was read as those integers;
    it is refused whole, and so is a duration inside an object column."""
    _, inputs, _ = _small_case()
    inputs = replace(
        inputs,
        series=SeriesProjection(totals={"benefit_total": {BASE: 1.0, TARGET: 1.0}}),
    )
    # The signed case cancels as the review's did; NumPy's unsigned integers
    # cannot, so their case only rounds 2**53 + 1.
    for box, second in ((np.int64, -(2**53)), (np.uint64, 1)):
        base_values = [box(2**53), box(second), box(1)]
        later_values = [box(2**53 + 1), box(second), box(1)]
        base = _households_frame([1.0] * 3, base_values, [0, 1, 2], dtype=object)
        later = _households_frame(
            [1.0] * 3,
            later_values,
            [0, 1, 2],
            {"projection_year": TARGET},
            dtype=object,
        )
        column = later.person["benefit"]
        assert column.dtype == object
        assert type(column.to_numpy()[0]) is box
        with pytest.raises(
            BackcastInputError,
            match=r"holds np\.u?int64\(9007199254740993\), which a float holds "
            r"only as 9007199254740992\.0",
        ):
            _run(
                base,
                inputs,
                _people_actuals(BENEFITS, AMOUNT, (1.0, 1.0)),
                methods=(_returns("fits", later, preserves_series_totals=True),),
                quantities=(BENEFITS,),
            )
    from microcosm.calibrate.backcast import _exact, _float_values

    for values in (
        np.array([1], dtype="datetime64[ns]"),
        np.array([1], dtype="timedelta64[ns]"),
    ):
        with pytest.raises(BackcastInputError, match="its values are (date|time)"):
            _float_values(values, "c")
    with pytest.raises(BackcastInputError, match="not a real number a float"):
        _float_values(np.array([np.timedelta64(1, "ns")], dtype=object), "c")
    held = _float_values(
        np.array([np.int64(3), np.uint64(2**53), 0.5], dtype=object), "c"
    )
    assert held.tolist() == [3.0, 2.0**53, 0.5]
    assert _exact(np.int64(2**53 + 1)) == 2**53 + 1
    assert _exact(np.float32(0.1)) == Fraction(float(np.float32(0.1)))
    assert (_exact(np.timedelta64(1, "ns")), _exact(math.nan), _exact("1")) == (
        None,
        None,
        None,
    )


def test_a_scalar_a_float_rounds_below_its_normal_range_is_refused():
    """The round-14 review's case: decimals 3e-324 and 7e-324 both read as
    5e-324, the smallest subnormal, so their growth of 7/3 read as 1, and a
    row whose actual, population or mapped total grew so was targeted with
    no error. Below a float's normal range rounding is not relative, so a
    value there passes only when the float holds it exactly; a finite value
    past a float's range is refused too. A series value that is not finite
    is refused by name whether or not a column maps to it."""
    from decimal import Decimal

    from microcosm.calibrate.backcast import _is_number

    for value, accepted in (
        (Decimal("3e-324"), False),
        (Decimal("5e-324"), False),
        (Decimal("1e-400"), False),
        (Decimal("1e400"), False),
        (Fraction(1, 2**1074), True),
        (Fraction(3, 2**1075), False),
        (Decimal("0"), True),
        (Decimal("0.1"), True),
        (Decimal("2.5e-308"), True),
        (5e-324, True),
        (np.float32(1e-40), True),
        (math.nan, True),
    ):
        assert _is_number(value) is accepted, value
    frame, inputs, _ = _small_case()
    low, high = Decimal("3e-324"), Decimal("7e-324")
    with pytest.raises(BackcastInputError, match="a value that is not a real number"):
        _people_actuals(PEOPLE, COUNT, (low, high))
    with pytest.raises(BackcastInputError, match="rounded below its normal range"):
        replace(inputs, population={BASE: low, TARGET: high})
    mapped = replace(
        inputs,
        series=SeriesProjection(totals={"benefit_total": {BASE: low, TARGET: high}}),
    )
    with pytest.raises(BackcastInputError, match=r"Series 'benefit_total' in 2023 is"):
        mapped.require_years(BASE, TARGET)
    for kind, table in (("totals", "unmapped"), ("indices", "unused")):
        for year, value in ((BASE, math.nan), (TARGET, math.inf)):
            levels = {BASE: 1.0, TARGET: 1.0, year: value}
            added = {table: levels}
            series = SeriesProjection(
                totals={**inputs.series.totals, **(added if kind == "totals" else {})},
                indices={
                    **inputs.series.indices,
                    **(added if kind == "indices" else {}),
                },
            )
            ids = dict(inputs.series_ids)
            if kind == "totals":
                ids[table] = SYNTHETIC
            unmapped = replace(inputs, series=series, series_ids=ids)
            with pytest.raises(
                BackcastInputError, match=rf"Series '{table}' in {year} is .*not finite"
            ):
                unmapped.require_years(BASE, TARGET)


def test_filter_bounds_compare_exactly_and_uniform_amounts_stay_normal():
    """The round-14 verify pass's roles lens. A filter bound of 2**53 + 1
    was compared with a float column as the float 2**53, so a unit of
    2**53 passed a bound it is below; a bound must be a number a float
    holds exactly, and an integer column is compared with the bound's
    integer edge in its own type. An allowed value 2**53.0 matched an int64
    2**53 + 1; an integer column now matches whole numbers only, exactly. Uniform growth refused weights it would
    scale below a float's normal range but not amounts: an amount of
    1e-300 grown by 1e-10 became a subnormal whose rounding the method
    carried into its prediction; it is refused, as is one scaled past a
    float's range."""
    from decimal import Decimal

    with pytest.raises(ValueError, match="low 9007199254740993, not a finite"):
        Filter("n", low=2**53 + 1)
    for bound in (math.inf, math.nan, "1", True, Decimal("0.1"), 10**400):
        with pytest.raises(ValueError, match="not a finite number a float holds"):
            Filter("n", high=bound)
    integers = np.array([2**53 - 1, 2**53, 2**53 + 1], dtype="int64")
    assert Filter("n", low=2**53).mask(integers).tolist() == [False, True, True]
    assert Filter("n", high=2**53).mask(integers).tolist() == [True, True, False]
    assert Filter("n", low=2.0**64).mask(integers).tolist() == [False] * 3
    assert Filter("n", high=-(2.0**64)).mask(integers).tolist() == [False] * 3
    assert Filter("n", low=-(2.0**64)).mask(integers).tolist() == [True] * 3
    small = np.array([0, 1, 255], dtype="uint8")
    assert Filter("n", low=0.5, high=254.5).mask(small).tolist() == [False, True, False]
    assert Filter("x", low=0.5).mask(np.array([0.25, 0.5])).tolist() == [False, True]
    floats = np.array([2.0**53, 0.1, 3.0])
    assert Filter("x", values=(np.int64(2**53 + 1), 2**53 + 1, 3)).mask(
        floats
    ).tolist() == [False, False, True]
    # An object column of NumPy integers is compared exactly too: NumPy
    # rounds np.int64(2**53 + 1) to 2**53.0 before comparing it with a float.
    boxed = np.array([np.int64(2**53), np.int64(2**53 + 1), 2.5, "x"], dtype=object)
    numbers_only = boxed[:3]
    # 2.5 is at most 2**53; np.int64(2**53 + 1) is not, though NumPy rounds it to 2**53.0.
    assert Filter("n", high=2.0**53).mask(numbers_only).tolist() == [True, False, True]
    assert Filter("n", low=2.0**53 + 2).mask(numbers_only).tolist() == [False] * 3
    assert Filter("n", low=2.5).mask(numbers_only).tolist() == [True, True, True]
    assert Filter("n", values=(2.0**53, "x")).mask(boxed).tolist() == [
        True,
        False,
        False,
        True,
    ]
    assert Filter("n", low=Decimal("2.5")).low == 2.5
    # Allowed values: an integer column matches only whole numbers, read as
    # integers in its own type (the verify pass's 2**53 + 1 against 2**53.0).
    late = np.array([2**53, 2**53 + 1, 3], dtype="int64")
    assert Filter("n", values=(float(2**53),)).mask(late).tolist() == [
        True,
        False,
        False,
    ]
    assert Filter("n", values=(2**53 + 1, 3.0, 3.5, 2**70, "3")).mask(
        late
    ).tolist() == [False, True, True]
    assert Filter("n", values=(np.uint64(3), True)).mask(
        np.array([3, 1], dtype="uint8")
    ).tolist() == [True, True]
    assert Filter("s", values=("a",)).mask(
        np.array(["a", "b"], dtype=object)
    ).tolist() == [True, False]
    _, inputs, _ = _small_case()
    for benefit, level in ((1e-300, 1e-10), (1e300, 1e10)):
        moved = replace(
            inputs,
            series=SeriesProjection(
                totals={"benefit_total": {BASE: 1.0, TARGET: level}}
            ),
        )
        with pytest.raises(BackcastInputError, match="taking a value past a float"):
            uniform_growth(per_capita=False).project(
                _one_person(1.0, benefit=benefit), BASE, TARGET, moved
            )
    exact = replace(
        inputs,
        series=SeriesProjection(
            totals={"benefit_total": {BASE: 1.0, TARGET: 2.0**-10}}
        ),
    )
    output = uniform_growth(per_capita=False).project(
        _one_person(1.0, benefit=2.0**-1060), BASE, TARGET, exact
    )
    assert output.frame.person["benefit"].tolist() == [2.0**-1070]


def test_scaled_columns_and_narrow_float_filters_are_read_exactly():
    """The round-15 review's first two leads. Uniform growth read a column
    it scales as floats, so an int64 column holding 2**53 + 1 became 2**53
    even at a growth factor of 1, and a filter on the column then kept
    another set of units. A factor of 1 now leaves the column as stored;
    under any other factor the column is refused by name, and a scaled
    column with a NaN is refused as one, not with a bare ``ValueError``.
    NumPy compared a float32 column with a float bound in float32, so a
    bound of 1 + 2**-40 rounded to 1 and kept a unit of 1.0; a narrower
    float column is compared as float64, for bounds and allowed values."""
    _, inputs, _ = _small_case()
    flat, doubled = (
        replace(
            inputs,
            series=SeriesProjection(
                totals={"benefit_total": {BASE: 1.0, TARGET: factor}}
            ),
        )
        for factor in (1.0, 2.0)
    )
    late = _one_person(1.0, benefit=2**53 + 1)
    assert late.person["benefit"].dtype == np.int64
    column = late.person["benefit"].to_numpy()
    assert Filter("benefit", high=2.0**53).mask(column).tolist() == [False]
    kept = uniform_growth(per_capita=False).project(late, BASE, TARGET, flat)
    assert kept.frame.person["benefit"].dtype == np.int64
    assert kept.frame.person["benefit"].tolist() == [2**53 + 1]
    assert Filter("benefit", high=2.0**53).mask(
        kept.frame.person["benefit"].to_numpy()
    ).tolist() == [False]
    with pytest.raises(
        BackcastInputError,
        match=r"Column 'benefit' holds 9007199254740993, which a float holds only "
        r"as 9007199254740992\.0; uniform growth would scale the rounded value",
    ):
        uniform_growth(per_capita=False).project(late, BASE, TARGET, doubled)
    with pytest.raises(BackcastInputError, match="Column 'benefit' has non-finite"):
        uniform_growth(per_capita=False).project(
            _one_person(1.0, benefit=math.nan), BASE, TARGET, doubled
        )
    output = uniform_growth(per_capita=False).project(
        _one_person(1.0, benefit=2**53), BASE, TARGET, doubled
    )
    assert output.frame.person["benefit"].tolist() == [2.0**54]
    for narrow in (np.float32, np.float16):
        one = np.array([1.0], dtype=narrow)
        assert Filter("x", low=1 + 2.0**-40).mask(one).tolist() == [False]
        assert Filter("x", high=1 - 2.0**-40).mask(one).tolist() == [False]
        assert Filter("x", values=(1 + 2.0**-40,)).mask(one).tolist() == [False]
        assert Filter("x", low=1.0, high=1.0).mask(one).tolist() == [True]
        assert Filter("x", values=(1,)).mask(one).tolist() == [True]


def test_durations_and_unknown_real_types_are_not_read_as_numbers():
    """The round-15 verify pass. NumPy's timedelta64 is an integer type whose
    float is its count of ticks, so a duration passed the number check as an
    actual, a population or a series level with its unit dropped, and passed
    the year checks: actuals of 6000 ns and 6600 ps were targeted as growing
    by 1.1. A real type whose exact value the harness cannot read (here a
    decimal wrapper registered as a real number) passed below the normal
    range, where its float may round it: 3e-324 and 7e-324 read as 5e-324.
    Both are refused; NaN and infinity still pass to the checks that name
    them."""
    import numbers
    from decimal import Decimal

    td = np.timedelta64
    _, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="not a real number"):
        _people_actuals(PEOPLE, COUNT, (td(6000, "ns"), td(6600, "ps")))
    from microcosm.calibrate.backcast import _is_integer, _is_number

    for value in (td(5, "ns"), td(5, "ps"), td(5, "Y"), td(5, "M"), td(5)):
        assert not _is_number(value), value
        assert not _is_integer(value), value

    class Wrapped:
        def __init__(self, text):
            self.value = Decimal(text)

        def __float__(self):
            return float(self.value)

    numbers.Real.register(Wrapped)
    for text in ("3e-324", "7e-324", "1e-400", "0.5"):
        assert not _is_number(Wrapped(text)), text
    assert all(_is_number(each) for each in (math.nan, math.inf, Decimal("NaN")))
    assert _is_integer(np.int64(2023)) and _is_integer(2023)
    assert not any(_is_integer(each) for each in (True, np.bool_(True), 2023.0))
    with pytest.raises(BackcastInputError, match="Population totals must be"):
        replace(inputs, population={BASE: td(100, "ns"), TARGET: td(110, "ns")})
    with pytest.raises(BackcastInputError, match="Population years must be integers"):
        replace(inputs, population={td(BASE, "Y"): 1.0, TARGET: 1.0})
    with pytest.raises(BackcastInputError, match="year"):
        Actual(
            OLD.name,
            td(BASE, "Y"),
            "calendar_year",
            {COUNT: 1.0},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )


def test_member_order_metric_names_and_unreadable_filter_columns():
    """The round-15 verify pass. A group's summed person weights were added
    in row order, so whether a group column broadcast to persons was
    targeted could change with the order of person rows (a household of
    persons weighted 0.1, 0.2 and 0.3 sums to 0.6000000000000001 in that
    order and to 0.6 in reverse); each group's weights are now added in
    ascending order, so every order gives the same logs. An actual's metric
    named by a string subclass was filed under its own ``__str__``. A
    filter whose column holds a string or a date raised a bare
    ``TypeError``; it is refused by name. A missing value was refused only
    where a quantity is measured; the filter itself now refuses it, so the
    cell selection and the cell-coverage check, which read filter columns
    without that check, refuse it too (pandas 3 reads an ``Int64`` NA as a
    float NaN, which passes no bound and so was dropped)."""
    from microcosm.calibrate.backcast import _member_weight_logs

    assert 0.1 + 0.2 + 0.3 != 0.3 + 0.2 + 0.1
    persons = [(0, 1.0), (1, 0.1), (1, 0.2), (1, 0.3)]

    def member_frame(order):
        rows = [persons[i] for i in order]
        n = len(rows)
        person = pd.DataFrame(
            {
                "person_id": np.arange(n, dtype="int64"),
                "person_household_id": np.array([h for h, _ in rows], dtype="int64"),
                "age": [30] * n,
                "is_female": [False] * n,
                "receives_benefit": [False] * n,
                "benefit": [0.0] * n,
            }
        )
        household = pd.DataFrame({"household_id": np.arange(2, dtype="int64")})
        return Frame(
            {"person": person, "household": household},
            SCHEMA,
            {
                "household": Weights(
                    values=np.array([1.0, 0.6]), kind=WeightKind.CALIBRATED
                ),
                "person": Weights(
                    values=np.array([w for _, w in rows]), kind=WeightKind.CALIBRATED
                ),
            },
        )

    found = [
        _member_weight_logs(member_frame(order), "household")
        for order in ((0, 1, 2, 3), (0, 3, 2, 1), (3, 2, 0, 1))
    ]
    assert all(each is not None for each in found)
    logs = [each[0] for each in found]
    assert all(np.array_equal(each, logs[0]) for each in logs)

    class Relabelled(str):
        def __str__(self):
            return AMOUNT

    actual = Actual(
        OLD.name,
        BASE,
        "calendar_year",
        {Relabelled(COUNT): 1.0},
        SOURCE,
        series=SYNTHETIC,
        kind=OUTTURN,
    )
    assert set(actual.values) == {COUNT}
    with pytest.raises(BackcastInputError, match="metric name that is not a string"):
        Actual(
            OLD.name,
            BASE,
            "calendar_year",
            {1: 1.0},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
    for column in (
        np.array(["a", 1.0], dtype=object),
        np.array(["a", "b"]),
        np.array(["2023-01-01"], dtype="datetime64[D]"),
    ):
        with pytest.raises(BackcastInputError, match="Filter on 'c' cannot compare"):
            Filter("c", low=0.0).mask(column)
    for column in (
        pd.array([1, None], dtype="Int64").to_numpy(),
        np.asarray(pd.array([1, None], dtype="Int64"), dtype=object),
        np.array([1.0, np.nan]),
        np.array([1, None], dtype=object),
        np.array(["2023-01-01", "NaT"], dtype="datetime64[D]"),
    ):
        for condition in (Filter("c", low=0.0), Filter("c", values=(1,))):
            with pytest.raises(BackcastInputError, match="Filter on 'c' has 1 missing"):
                condition.mask(column)
    assert Filter("c", low=0.0).mask(np.array([1.0, -1.0])).tolist() == [True, False]


def test_values_rounded_up_to_the_least_normal_float_are_refused():
    """The round-15 review: a value just below the least normal float,
    2**-1022, can round up to it, by a relative 1 / (2**53 - 1), more than
    one part in 2**53; the checks read the rounded float and passed it. They
    now decide on the exact value: an input or actual, an actual's amount
    per count, and a weight or amount uniform growth scales, each exactly
    2**-1022 - 2**-1075 and rounded to 2**-1022, are refused. An input or
    actual passes when its float is within one part in 2**53 of it: 2**-1022,
    a value just above it, and the decimal 2.2250738585072013e-308, just
    below it, which rounds up by about 4e-17 of itself. The verify pass's
    mutation lens: uniform growth checks every value it scales, not the
    first; a complex column is refused by its type (a long double column,
    where it is wider than a float, is read value by value: see
    ``test_a_long_double_column_is_read_exactly``)."""
    import sys
    from decimal import Decimal

    least = Fraction(sys.float_info.min)
    midpoint = least - Fraction(1, 2**1075)
    assert float(midpoint) == sys.float_info.min
    with pytest.raises(BackcastInputError, match="not a real number"):
        _people_actuals(PEOPLE, COUNT, (midpoint, 1.0))
    amount = (2**53 - 1) * 2.0**-1022
    assert amount / 2.0**53 == sys.float_info.min
    with pytest.raises(BackcastInputError, match="amount per count"):
        Actual(
            OLD.name,
            BASE,
            "calendar_year",
            {COUNT: 2.0**53, AMOUNT: amount},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
    _, inputs, _ = _small_case()
    shrink = replace(
        inputs,
        series=SeriesProjection(
            totals={"benefit_total": {BASE: 1.0, TARGET: 2.0**-53}}
        ),
    )
    with pytest.raises(BackcastInputError, match="rounding one below its normal"):
        uniform_growth(per_capita=False).project(
            _one_person(1.0, benefit=amount), BASE, TARGET, shrink
        )
    output = uniform_growth(per_capita=False).project(
        _one_person(1.0, benefit=2.0**-969), BASE, TARGET, shrink
    )
    assert output.frame.person["benefit"].tolist() == [sys.float_info.min]
    fewer = replace(inputs, population={BASE: 2.0**53, TARGET: 1.0})
    with pytest.raises(BackcastInputError, match="scale the household weights"):
        uniform_growth(per_capita=False).project(
            _one_person(amount, benefit=1.0), BASE, TARGET, fewer
        )
    from microcosm.calibrate.backcast import _is_number

    assert _is_number(least) and _is_number(sys.float_info.min)
    assert _is_number(least + Fraction(1, 2**1076))
    assert _is_number(least - Fraction(1, 2**1080))
    assert _is_number(Decimal("2.2250738585072013e-308"))
    assert float(Decimal("2.2250738585072013e-308")) == sys.float_info.min
    assert not _is_number(midpoint) and not _is_number(-midpoint)
    two = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(2, dtype="int64"),
                    "person_household_id": np.arange(2, dtype="int64"),
                    "age": [30, 30],
                    "is_female": [False, False],
                    "receives_benefit": [False, False],
                    "benefit": [1.0, 1e-300],
                }
            ),
            "household": pd.DataFrame({"household_id": np.arange(2, dtype="int64")}),
        },
        SCHEMA,
        {"household": Weights(values=np.ones(2), kind=WeightKind.CALIBRATED)},
    )
    tenth = replace(
        inputs,
        series=SeriesProjection(totals={"benefit_total": {BASE: 1.0, TARGET: 1e-10}}),
    )
    with pytest.raises(BackcastInputError, match="rounding one below its normal"):
        uniform_growth(per_capita=False).project(two, BASE, TARGET, tenth)
    from microcosm.calibrate.backcast import _float_values

    with pytest.raises(BackcastInputError, match="its values are complex128"):
        _float_values(np.array([1 + 0j]), "benefit")


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= 52,
    reason="a long double is a float on this platform",
)
def test_a_long_double_column_is_read_exactly():
    """The round-15 verify pass's mutation lens: where a long double is wider
    than a float (x86-64 Linux, where CI runs), a column of them is read
    value by value, so 1 + 2**-60, which a float holds only as 1.0, is
    refused rather than summed as 1.0."""
    from microcosm.calibrate.backcast import _float_values

    wide = np.array([1.0, 1.0], dtype=np.longdouble)
    wide[1] += np.longdouble(2.0) ** -60
    assert wide[1] != wide[0]
    with pytest.raises(BackcastInputError, match="which a float holds only as 1.0"):
        _float_values(wide, "benefit")
    assert _float_values(wide[:1], "benefit").tolist() == [1.0]
    # The round-16 review's second finding: membership too. An allowed
    # value the column holds exactly matches it, and a count filtered by
    # it counts the one person who holds it.
    assert Filter("x", values=(wide[1],)).mask(wide).tolist() == [False, True]
    assert Filter("x", values=(1.0,)).mask(wide).tolist() == [True, False]
    frame = _one_person(1.0)
    two = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(2, dtype="int64"),
                    "person_household_id": np.arange(2, dtype="int64"),
                    "x": wide,
                }
            ),
            "household": pd.DataFrame({"household_id": np.arange(2, dtype="int64")}),
        },
        frame.schema,
        {"household": Weights(values=np.array([1.0, 3.0]), kind=WeightKind.CALIBRATED)},
    )
    wide_count = Quantity(
        "wide",
        "synthetic",
        "person",
        (COUNT,),
        filters=(Filter("x", values=(wide[1],)),),
    )
    assert measure_quantity(two, wide_count)[COUNT] == 3.0


@pytest.mark.parametrize("branch", ["population", "amount"])
def test_growth_gaps_at_the_tolerance_hold_in_exact_arithmetic(branch):
    """The round-15 review's case: from 1e100, a level of 1.000000001e100
    is 9.99989e-10 in computed logs from flat growth, within 1e-9, though
    the exact log of the two floats' ratio is 1.00000008e-9, past it. A
    prediction that far from its input was targeted, and an actual that far
    from its input of one kind was not refused. A comparison now passes
    only when the computed difference plus a bound on its rounding is within
    the tolerance; a flag is raised when the difference could be within
    it."""
    from decimal import Decimal, localcontext

    edge = 1.000000001e100
    with localcontext() as context:
        context.prec = 40
        exact = (Decimal(edge) / Decimal(1e100)).ln()
    assert exact > Decimal(SAME_SERIES_GROWTH_RTOL)
    assert math.log(edge) - math.log(1e100) <= SAME_SERIES_GROWTH_RTOL
    frame, inputs, actuals, method, quantity, metric = _branch_case(
        branch, 1e100, (edge, 1e100, 1e100)
    )
    run = {"methods": (method,), "quantities": (quantity,)}
    row = _row(_run(frame, inputs, actuals, **run), "fits", quantity.name, metric)
    assert row["role"] == HELD_OUT
    frame, inputs, actuals, method, quantity, _ = _branch_case(
        branch, 1e100, (1e100, 1e100, edge)
    )
    run = {"methods": (method,), "quantities": (quantity,)}
    with pytest.raises(BackcastInputError, match="grows by"):
        _run(frame, inputs, actuals, **run)
    from microcosm.calibrate.backcast import (
        _GROWTH_ERROR,
        _LOG_ERROR,
        _same_growth,
        _within_tolerance,
    )

    rtol = SAME_SERIES_GROWTH_RTOL
    assert not _same_growth(0.0, rtol)
    assert _same_growth(0.0, rtol - _GROWTH_ERROR)
    assert _same_growth(0.0, rtol + _GROWTH_ERROR, possibly=True)
    assert not _same_growth(0.0, rtol + 2 * _GROWTH_ERROR, possibly=True)
    assert not _same_growth(math.nan, 0.0, possibly=True)
    assert not _within_tolerance(np.array([0.0, rtol]))
    assert _within_tolerance(np.array([0.0, rtol - 3 * _LOG_ERROR]))
    assert not _within_tolerance(np.array([0.0, 0.5e-9]), error=0.3e-9)


def test_columns_of_pandas_own_types_are_read_value_by_value():
    """The round-15 verify pass's measurement lens: pandas converts a sparse
    uint64 column whose fill value is a Python integer to floats as a whole,
    so 2**53 + 1 was rounded before the exact check saw it: the amount was
    measured, and a filter at 2**53 kept the unit. A column of a type pandas
    defines (sparse, nullable, categorical, Arrow) is now read as an object
    array of its values, each checked exactly."""
    late = pd.Series(pd.arrays.SparseArray(np.array([2**53 + 1, 0, 1], dtype="uint64")))
    person = pd.DataFrame(
        {
            "person_id": np.arange(3, dtype="int64"),
            "person_household_id": np.arange(3, dtype="int64"),
            "age": [30, 30, 30],
            "is_female": [False] * 3,
            "receives_benefit": [False] * 3,
            "benefit": late,
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": np.arange(3, dtype="int64")}),
        },
        SCHEMA,
        {
            "household": Weights(
                values=np.array([1.0, 2.0, 4.0]), kind=WeightKind.CALIBRATED
            )
        },
    )
    # Iterated, a stored sparse uint64 value is a NumPy uint64, read exactly.
    with pytest.raises(
        BackcastInputError,
        match=r"Column 'benefit' holds np\.uint64\(9007199254740993\)",
    ):
        measure_quantity(frame, BENEFITS)
    from microcosm.calibrate.backcast import _column_values

    values = _column_values(late)
    assert values.tolist() == [2**53 + 1, 0, 1]
    assert Filter("benefit", high=2.0**53).mask(values).tolist() == [False, True, True]
    nullable = pd.Series(pd.array([2**53 + 1, None], dtype="UInt64"))
    assert _column_values(nullable).tolist()[0] == 2**53 + 1
    assert _column_values(pd.Series([1.5, 2.5])).dtype == np.float64


def test_bounds_allowed_values_and_kinds_are_read_as_given():
    """The round-15 verify pass's mutation lens: edits no test caught. A
    NumPy boolean bound, and an ``np.int64`` bound a float does not hold
    (2**53 + 1, which NumPy finds equal to its float), are refused; a bound
    is kept as its float; an allowed 3.5 matches no integer; an object
    column's infinite values pass a bound as numbers; a list is read as an
    array; and an actual's kind is read as a plain string, so a string
    subclass equal to every string is filed as the kind it holds, and another
    object equal to ``"outturn"`` is refused by name."""
    for bound in (np.True_, np.int64(2**53 + 1)):
        with pytest.raises(
            ValueError, match="not a finite number a float holds exactly"
        ):
            Filter("c", low=bound)
    assert type(Filter("c", low=Fraction(1, 2)).low) is float
    assert type(Filter("c", high=np.int64(3)).high) is float
    integers = np.array([3, 7], dtype="int64")
    assert Filter("c", values=(3.5,)).mask(integers).tolist() == [False, False]
    infinite = np.array([math.inf, -math.inf], dtype=object)
    assert Filter("c", low=1.0).mask(infinite).tolist() == [True, False]
    assert Filter("c", high=1.0).mask(infinite).tolist() == [False, True]
    assert Filter("c", low=1.0).mask([0, 2]).tolist() == [False, True]

    class AnyString(str):
        def __eq__(self, other):
            return isinstance(other, str)

        __hash__ = str.__hash__

    class EqualsOutturn:
        def __eq__(self, other):
            return other == OUTTURN

        def __hash__(self):
            return hash(OUTTURN)

    def actual(kind):
        return Actual(
            OLD.name,
            BASE,
            "calendar_year",
            {COUNT: 1.0},
            SOURCE,
            series=SYNTHETIC,
            kind=kind,
        )

    kept = actual(AnyString(OUTTURN))
    assert type(kept.kind) is str and kept.kind == OUTTURN
    with pytest.raises(BackcastInputError, match="has kind"):
        actual(EqualsOutturn())
    # The round-16 review's fifth finding: checked as its characters, so
    # its own comparison cannot pass a kind it does not hold.
    with pytest.raises(BackcastInputError, match="has kind"):
        actual(AnyString("invalid_kind"))
    _, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="vintage must be one of"):
        replace(inputs, vintage=AnyString("invalid_vintage"))
    assert type(replace(inputs, vintage=AnyString(inputs.vintage)).vintage) is str


def test_a_filtered_amount_sums_only_the_rows_the_filter_keeps():
    """The round-13 verify pass's mutation lens: no test pinned how filters
    apply to an amount or its recipient count. Women's benefits, summed by
    person and, read for households, in households in region 1, against
    hand-weighted sums."""
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(5, dtype="int64"),
                    "person_household_id": np.array([0, 0, 1, 1, 2], dtype="int64"),
                    "age": [30] * 5,
                    "is_female": [True, False, True, True, False],
                    "benefit": [3.0, 5.0, -1.0, 4.0, 7.0],
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.arange(3, dtype="int64"),
                    "region": [1, 2, 1],
                }
            ),
        },
        SCHEMA,
        {
            "household": Weights(
                values=np.array([2.0, 3.0, 5.0]), kind=WeightKind.CALIBRATED
            )
        },
    )
    women = Quantity(
        "women",
        "synthetic",
        "person",
        (COUNT, AMOUNT),
        ("benefit",),
        filters=(Filter("is_female", values=(True,)),),
    )
    # Women 3 (weight 2), -1 and 4 (weight 3): amount 2*3 + 3*(-1) + 3*4,
    # recipients the first and third.
    assert measure_quantity(frame, women) == {
        COUNT: 5.0,
        AMOUNT: 15.0,
        AVERAGE: 3.0,
    }
    region = Quantity(
        "region_one",
        "synthetic",
        "household",
        (COUNT, AMOUNT),
        ("benefit",),
        filters=(Filter("region", values=(1,)),),
    )
    # Households 0 (8, weight 2) and 2 (7, weight 5).
    assert measure_quantity(frame, region) == {
        COUNT: 7.0,
        AMOUNT: 51.0,
        AVERAGE: 51.0 / 7.0,
    }


def test_measured_sums_pin_their_floor_bound_and_recipient_signs():
    """The round-13 verify pass's mutation lens: the exact-product floor,
    the precision flag, the recipient re-sum and an overflowing person sum
    were each unpinned. A product of 1.4 smallest subnormals, from normal
    products under 2**-968 that cancel, rounds to 1, 29% low: it is not
    measured, and a base frame with it is refused. One at 2**-970 that is
    exact is measured. A weight of 0.7999 times 625 smallest subnormals,
    whose product rounds by 1.25e-4 of itself, leaves the row held out and
    unscorable. Recipients: a household whose members' float sum is -4 and
    exact sum +1 is one, and one whose exact sum is -1 is not. Persons
    whose terms overflow as they are added and cancel to 6 measure 6."""
    ulp = 5e-324
    w1 = 1 + 2**15 * 2.0**-52
    v1 = 2.0**-1000 * (1 + 13107 * 2.0**-52)
    near = _households_frame([w1, 1.0, 1.0], [v1, -w1 * v1, ulp], [0, 1, 2])
    assert math.isnan(measure_quantity(near, BENEFITS)[AMOUNT])
    _, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="not measured to 1e-12"):
        _run(
            near,
            inputs,
            _people_actuals(BENEFITS, AMOUNT, (1.0, 1.0)),
            quantities=(BENEFITS,),
        )
    w2 = 1 + 2.0**-52
    v2 = 2.0**-970 * (1 + 2.0**-52)
    exact = _households_frame([w2, 1.0], [v2, -w2 * v2], [0, 1])
    assert measure_quantity(exact, BENEFITS)[AMOUNT] == ulp
    # A product of 0.4 smallest subnormals rounds to zero: not measured.
    assert math.isnan(measure_quantity(_one_person(0.4, benefit=ulp), BENEFITS)[AMOUNT])
    inputs = replace(
        inputs,
        series=SeriesProjection(
            totals={"benefit_total": {BASE: 1e-300, TARGET: 1e-300}}
        ),
    )
    later = _one_person(0.7999, {"projection_year": TARGET}, benefit=625 * ulp)
    result = _run(
        _one_person(1.0, benefit=1e-300),
        inputs,
        _people_actuals(BENEFITS, AMOUNT, (1e-300, 1e-300)),
        methods=(_returns("fits", later, preserves_series_totals=True),),
        quantities=(BENEFITS,),
    )
    row = _row(result, "fits", BENEFITS.name, AMOUNT)
    assert row["role"] == HELD_OUT
    assert math.isnan(row["log_growth_error"])
    per_household = Quantity(
        "per_household", "synthetic", "household", (COUNT,), ("benefit",)
    )
    for members, count in (
        ([2**53, 1, 1, 1, 1, 1, -(2**53 + 4)], 3.0),
        ([2**60, -1, -(2**60)], 0.0),
    ):
        one = _households_frame([3.0], [float(m) for m in members], [0] * len(members))
        assert measure_quantity(one, per_household)[COUNT] == count
    big = [1e308, 1e308, 1, 1, 1, 1, 1, 1, -1e308, -1e308]
    persons = _households_frame([1.0] * 10, big, list(range(10)))
    assert measure_quantity(persons, BENEFITS)[AMOUNT] == 6.0


def test_an_average_on_an_imprecise_base_is_refused():
    """The round-13 verify pass's mutation lens: the base refusal for an
    average-only quantity rests on its amount, which no test covered. A
    base weighted 0.8 with a benefit of two smallest subnormals has a
    product of 1.6 that rounds to 2: its average is refused."""
    _, inputs, _ = _small_case()
    later = _one_person(1.0, {"projection_year": TARGET}, benefit=1.0)
    with pytest.raises(BackcastInputError, match=r"\['average'\] is not measured"):
        _run(
            _one_person(0.8, benefit=2 * 5e-324),
            inputs,
            _people_actuals(AVERAGE_BENEFIT, AVERAGE, (1.0, 1.0)),
            methods=(_returns("fits", later),),
            quantities=(AVERAGE_BENEFIT,),
        )


def test_log_comparisons_are_absolute():
    """The round-13 verify pass's mutation lens: each comparison of logs is
    absolute, within 1e-9: logs of 700 and 700 + 5e-7, within a relative
    1e-9 of each other, are not one factor; logs 1e-10 apart near zero
    are."""
    from microcosm.calibrate.backcast import _one_factor_logs, _within_tolerance

    assert not _within_tolerance(np.array([700.0, 700.0 + 5e-7]))
    assert _within_tolerance(np.array([0.0, 1e-10]))
    assert _one_factor_logs(np.full(2, 1e-300), np.array([1.0, 1.0 + 5e-7])) is None
    assert _one_factor_logs(np.full(2, 1.0), np.array([2.0, 2.0])) == pytest.approx(
        np.full(2, math.log(2.0))
    )
    assert _one_factor_logs(np.zeros(2), np.zeros(2)).size == 0


def test_uniform_growth_refuses_factors_below_a_floats_normal_range():
    """The round-13 verify pass's roles lens: a population falling from
    1e100 to 3e-222 grows by about 3e-322, a factor below a float's normal
    range that keeps few digits, so uniform growth's weights carried a
    rounding of 0.46%, and a row exact arithmetic targets was held out with
    that error. Such a factor is refused, by uniform growth for the
    population and by the inputs for a mapped total; so are weights that
    would scale below a float's normal range, or whose total would
    overflow."""
    frame, inputs, actuals = _small_case()
    falling = replace(inputs, population={BASE: 1e100, TARGET: 3e-222})
    # Aggregate growth reads no per-capita factor, so only the factor's own
    # check stands between it and weights scaled by a rounded subnormal.
    for per_capita in (False, True):
        with pytest.raises(
            BackcastInputError,
            match="every weight by 3e-322.*above the least normal float",
        ):
            _run(
                frame,
                falling,
                actuals,
                methods=(uniform_growth(per_capita=per_capita),),
            )
    mapped = replace(
        inputs,
        series=SeriesProjection(
            totals={"benefit_total": {BASE: 1e100, TARGET: 3e-222}}
        ),
    )
    with pytest.raises(BackcastInputError, match="above the least normal float"):
        mapped.require_years(BASE, TARGET)
    light = _one_person(1e-300, benefit=1.0)
    shrinking = replace(inputs, population={BASE: 1.0, TARGET: 1e-10})
    with pytest.raises(BackcastInputError, match="below its normal range"):
        uniform_growth().project(light, BASE, TARGET, shrinking)
    heavy = _households_frame([1e308, 1e308], [1.0, 1.0], [0, 1])
    growing = replace(inputs, population={BASE: 1.0, TARGET: 1.5})
    with pytest.raises(BackcastInputError, match="total past its range"):
        uniform_growth().project(heavy, BASE, TARGET, growing)


def test_report_text_pins_the_log_columns():
    """The round-13 verify pass's mutation lens: the Markdown header with
    its log growth error column, a refusal's gap as a magnitude, and the
    bounds of plain-number display."""
    from microcosm.calibrate.backcast import _fmt, _log_gap

    assert (_fmt(1e6), _fmt(999_999.0), _fmt(1.2e-4), _fmt(1e-3)) == (
        "1e+06",
        "999999.0000",
        "0.00012",
        "0.0010",
    )
    assert ", 0.5 apart" in _log_gap(0.0, 0.5)
    assert ", 0.5 apart" in _log_gap(0.5, 0.0)
    frame, inputs, actuals = _small_case()
    markdown = backcast_markdown(_run(frame, inputs, actuals))
    assert (
        "| Method | Quantity | Metric | Predicted growth | Actual growth | "
        "Growth ratio | Log growth error | Level ratio (target) |"
    ) in markdown


def test_a_vintage_refusal_shows_the_log_growths_it_compared():
    """The round-12 review's case: from 1e100, an input falling to 5e-224
    and an actual to 7e-224 grow by factors that both print as the smallest
    subnormal; their log growths differ by log(7/5), about 0.336, which the
    refusal shows with the tolerance."""
    frame, inputs, actuals, method, quantity, _ = _branch_case(
        "population", 1e100, (5e-224, 5e-224, 7e-224)
    )
    with pytest.raises(BackcastInputError) as refused:
        _run(frame, inputs, actuals, methods=(method,), quantities=(quantity,))
    message = str(refused.value)
    assert "0.336 apart against a tolerance of 1e-09" in message
    # A factor out of a float's range is shown as exp of its log growth.
    from microcosm.calibrate.backcast import _factor_text

    assert (_factor_text(1000.0), _factor_text(-1000.0)) == ("exp(1000)", "exp(-1000)")
    assert _factor_text(math.log(2.0)) == "2"
    assert f"{math.log(5e-224) - math.log(1e100):.9g}" in message
    assert f"{math.log(7e-224) - math.log(1e100):.9g}" in message


def test_a_scalar_the_harness_names_never_hides_the_callers_error():
    """The round-12 review's sweep: a value whose ``repr`` fails is named by
    its type in every refusal that shows it, and a name the harness formats
    in its messages must be a string."""
    broken = _NotIterable()

    def actual(**fields):
        given = {
            "quantity": "q",
            "year": BASE,
            "period": "calendar_year",
            "values": {COUNT: 1.0},
            "source": SOURCE,
            "series": SYNTHETIC,
            "kind": OUTTURN,
            **fields,
        }
        return Actual(**given)

    for fields, match in (
        ({"kind": broken}, "has kind a _NotIterable"),
        ({"year": broken}, "non-integer year a _NotIterable"),
        ({"quantity": broken}, "names no quantity .*: a _NotIterable"),
        ({"quantity": ""}, "names no quantity"),
    ):
        with pytest.raises(BackcastInputError, match=match):
            actual(**fields)
    _, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="must be integers: a _NotIterable"):
        replace(inputs, population={broken: 1.0, TARGET: 1.0})
    with pytest.raises(BackcastInputError, match="total_columns names a _NotIterable"):
        replace(inputs, total_columns={broken: ["benefit"]})
    for label in ("url", "retrieved", "sha256", "locator", "publisher", "archive_url"):
        given = {
            "url": "https://x",
            "retrieved": "2026-12-07",
            "sha256": "0" * 64,
            "locator": "t",
            label: broken,
        }
        with pytest.raises(
            BackcastInputError, match=f"Source {label} is a string, not a _N"
        ):
            Source(**given)
    with pytest.raises(ValueError, match="non-empty string: a _NotIterable"):
        Quantity(broken, "synthetic", "person", (COUNT,))
    with pytest.raises(ValueError, match="non-empty string: a _NotIterable"):
        ProjectionMethod(name=broken, project=lambda *_: None)
    # Every other refusal that shows a value names it by type when its repr
    # fails; a tuple holding one is named as a tuple.
    frame, _, actuals = _small_case()

    def method(**declarations):
        return ProjectionMethod(name="m", project=_carry_forward, **declarations)

    def source(**fields):
        given = {
            "url": "https://x",
            "retrieved": "2026-12-07",
            "sha256": "0" * 64,
            "locator": "t",
            **fields,
        }
        return Source(**given)

    for build, match in (
        # Since round 18 a filter's column must be a string, refused first.
        (lambda: Filter(broken), "column is a non-empty string, not a _NotIterable"),
        (
            lambda: Filter(broken, values="ab"),
            "column is a non-empty string, not a _NotIterable",
        ),
        (
            lambda: Filter(broken, low=2, high=1),
            "column is a non-empty string, not a _NotIterable",
        ),
        (lambda: actual(series=broken), "identifier .*: a _NotIterable"),
        (lambda: actual(level_comparable=broken), "level_comparable a _NotIterable"),
        (lambda: replace(inputs, vintage=broken), "got a _NotIterable"),
        (lambda: replace(inputs, demographics_series=broken), r"spaces\): a _Not"),
        (lambda: method(cells_projected=broken), "to them: a _NotIterable"),
        (
            lambda: method(
                reweights_to=("age",), cell_series=broken, cells_projected=False
            ),
            r"surrounding spaces\): a _NotIterable",
        ),
        (
            lambda: method(
                reweights_to=("age",),
                cell_series={("age",): broken},
                cells_projected=False,
            ),
            "surrounding spaces: a _NotIterable",
        ),
        (
            lambda: method(
                reweights_to=("age",),
                cell_series={("age",): SYNTHETIC},
                cells_projected={("age",): broken},
            ),
            "is a _NotIterable, not True or False",
        ),
        (
            lambda: method(
                reweights_to=("age",),
                cell_series={("age", broken): "s"},
                cells_projected=False,
            ),
            "tuple of column names: a tuple",
        ),
        (
            lambda: actuals_from_frame(
                frame,
                (),
                year=broken,
                period="calendar_year",
                series=SYNTHETIC,
                source=SOURCE,
            ),
            "integer: a _NotIterable",
        ),
        (
            lambda: actuals_from_frame(
                _one_person(1.0, {"data_year": _BadReprFloat(2024.0)}),
                (),
                year=BASE,
                period="calendar_year",
                series=SYNTHETIC,
                source=SOURCE,
            ),
            "data_year=a _BadReprFloat is not a year",
        ),
        (
            lambda: backcast(
                frame,
                base_year=broken,
                target_year=TARGET,
                methods=(uniform_growth(),),
                inputs=inputs,
                quantities=(OLD,),
                actuals=actuals,
            ),
            "integers: a _NotIterable, 2024",
        ),
        # A Source field that is a string whose repr fails is kept as a
        # plain string: the round-13 review's case.
        (lambda: source(url=_BadReprStr("http://x")), "URL 'http://x' is not https"),
        (lambda: source(retrieved=_BadReprStr("soon")), "date 'soon' is not an ISO"),
        (lambda: source(sha256=_BadReprStr("0")), "sha256 '0' is not 64"),
        (lambda: source(locator=_BadReprStr("")), "Source 'https://x' has no loc"),
        (lambda: source(archive_url=_BadReprStr("http://y")), "URL 'http://y' is not"),
        # The round-14 review's case: a validated name given as such a
        # string is kept as a plain string too, so a later refusal shows it.
        (
            lambda: Actual(
                _BadReprStr("q"),
                BASE,
                "calendar_year",
                {COUNT: 1.0},
                SOURCE,
                series=SYNTHETIC,
                kind="neither",
            ),
            "Actual for 'q' has kind 'neither'",
        ),
        (
            lambda: Actual(
                "q",
                BASE,
                "calendar_year",
                {COUNT: 1.0},
                SOURCE,
                series=SYNTHETIC,
                kind=_BadReprStr("neither"),
            ),
            "Actual for 'q' has kind",
        ),
        (
            lambda: Quantity(_BadReprStr("q"), "s", "person", "count"),
            "Quantity 'q' metrics is a sequence, not one string",
        ),
        (
            lambda: ProjectionMethod(
                name=_BadReprStr("m"), project=lambda *_: None, targets_population="yes"
            ),
            "Method 'm' declares",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            build()
    assert type(source(url=_BadReprStr("https://x")).url) is str
    actual = Actual(
        _BadReprStr("q"),
        BASE,
        "calendar_year",
        {COUNT: 1.0},
        SOURCE,
        series=_BadReprStr(SYNTHETIC),
        kind=OUTTURN,
    )
    assert (type(actual.quantity), type(actual.series)) == (str, str)
    quantity = Quantity(
        "q",
        _BadReprStr("s"),
        _BadReprStr("person"),
        (_BadReprStr(COUNT), _BadReprStr(AMOUNT)),
        amount_columns=(_BadReprStr("benefit"),),
        filters=(Filter(_BadReprStr("age"), values=(_BadReprStr("x"),)),),
    )
    held = (
        quantity.family,
        quantity.entity,
        *quantity.metrics,
        *quantity.amount_columns,
        quantity.filters[0].column,
        *quantity.filters[0].values,
    )
    assert {type(value) for value in held} == {str}
    with pytest.raises(ValueError, match=r"unknown metrics \['size'\]"):
        Quantity("q", "s", "person", (_BadReprStr("size"),))


def test_a_zero_prediction_leaves_the_summary_incomplete():
    """A method that predicts no 65+ people has an undefined growth error
    for that row. Its mean must not fall back to its other rows."""
    frame, inputs, _ = _small_case()

    def vanish(base, base_year, target_year, projection_inputs):  # noqa: ARG001
        projected = _carry_forward(base, base_year, target_year, projection_inputs)
        person = projected.person.copy()
        person["age"] = 30
        return Frame(
            {"person": person, "household": projected.table("household")},
            projected.schema,
            {"household": projected.weights_for("household")},
            metadata=projected.metadata,
        )

    actuals = _actuals(
        frame, (EVERYONE, OLD), {(EVERYONE.name, COUNT): 1.04, (OLD.name, COUNT): 1.1}
    )
    result = _run(
        frame,
        inputs,
        actuals,
        methods=(uniform_growth(), ProjectionMethod(name="vanish", project=vanish)),
        quantities=(EVERYONE, OLD),
    )
    assert _row(result, "vanish", OLD.name, COUNT)["predicted"] == 0.0
    summary = result.summary().set_index(["method", "metric"])
    failed = summary.loc[("vanish", COUNT)]
    assert failed["n_unscorable"] == 1
    assert not bool(failed["complete"])
    assert math.isnan(failed["mean_abs_log_growth_error"])
    assert math.isnan(failed["max_abs_log_growth_error"])
    assert bool(summary.loc[("uniform_per_capita", COUNT), "complete"])
    assert "incomplete" in backcast_markdown(result)
    common = result.common_summary().set_index(["method", "metric"])
    assert not bool(common.loc[("vanish", COUNT), "complete"])


def test_common_summary_keeps_a_failure_on_a_row_another_method_fits():
    """When another method targets the row a method failed, the row leaves
    the common set; the failed method must still read as incomplete there.
    Uniform growth targets the benefit total; a method that zeroes the
    benefit predicts it nowhere."""
    frame, inputs, _ = _small_case()

    def vanish(base, base_year, target_year, projection_inputs):  # noqa: ARG001
        projected = _carry_forward(base, base_year, target_year, projection_inputs)
        person = projected.person.copy()
        person["benefit"] = 0.0
        return Frame(
            {"person": person, "household": projected.table("household")},
            projected.schema,
            {"household": projected.weights_for("household")},
            metadata=projected.metadata,
        )

    payments = Quantity("payments", "synthetic", "person", (AMOUNT,), ("benefit",))
    actuals = _actuals(frame, (payments,), {("payments", AMOUNT): 1.1})
    result = _run(
        frame,
        inputs,
        actuals,
        methods=(uniform_growth(), ProjectionMethod(name="vanish", project=vanish)),
        quantities=(payments,),
    )
    assert _row(result, "uniform_per_capita", "payments", AMOUNT)["role"] == TARGETED
    assert math.isnan(_row(result, "vanish", "payments", AMOUNT)["log_growth_error"])
    common = result.common_summary().set_index(["method", "metric"])
    assert not bool(common.loc[("vanish", AMOUNT), "complete"])
    assert math.isnan(common.loc[("vanish", AMOUNT), "mean_abs_log_growth_error"])


def test_a_method_with_no_held_out_row_is_not_complete():
    frame, inputs, _ = _small_case()
    actuals = _actuals(frame, (EVERYONE,), {(EVERYONE.name, COUNT): 1.04})
    result = _run(
        frame,
        inputs,
        actuals,
        methods=(uniform_growth(), STATIC),
        quantities=(EVERYONE,),
    )
    assert _row(result, "uniform_per_capita", EVERYONE.name, COUNT)["role"] == TARGETED
    summary = result.summary().set_index(["method", "metric"])
    assert summary.loc[("uniform_per_capita", COUNT), "n_held_out"] == 0
    assert not bool(summary.loc[("uniform_per_capita", COUNT), "complete"])
    assert bool(summary.loc[("static_aging", COUNT), "complete"])


def test_a_projected_input_never_fits_the_outturn():
    """A projection of a series is not its outturn. A method that preserves
    a projected total is scored on that total, not excused from it, even
    when the projection was exactly right. The vintage belongs to each
    input, not to its series identifier."""
    frame, inputs, _ = _small_case()
    growth = {
        (RECIPIENTS.name, COUNT): 1.0,
        (RECIPIENTS.name, AMOUNT): 1.1,
        (RECIPIENTS.name, AVERAGE): 1.1,
    }
    actuals = _actuals(frame, (RECIPIENTS,), growth)

    def amount_row(projection_inputs, scored=actuals):
        result = _run(frame, projection_inputs, scored, quantities=(RECIPIENTS,))
        return _row(result, "uniform_per_capita", RECIPIENTS.name, AMOUNT)

    projected_total = replace(
        inputs, vintage=MIXED, projected_inputs=frozenset({"benefit_total"})
    )
    forecast = replace(inputs, vintage=FORECAST)
    assert amount_row(inputs)["role"] == TARGETED
    # A projection that grows otherwise than the outturn, by 2 percent or by
    # 2e-9 in log, past the tolerance, is scored on it and not flagged.
    for revised_growth in (1.12, 1.1 * (1 + 2e-9)):
        revised = _actuals(
            frame,
            (RECIPIENTS,),
            {
                **growth,
                (RECIPIENTS.name, AMOUNT): revised_growth,
                (RECIPIENTS.name, AVERAGE): revised_growth,
            },
        )
        for projection_inputs in (forecast, projected_total):
            row = amount_row(projection_inputs, revised)
            assert row["role"] == HELD_OUT
            assert not row["same_growth_other_kind"]
    # One that grows exactly as the outturn is an independent forecast that
    # was exactly right, or the outturn mislabelled; growth cannot tell them
    # apart, so the row stays held out and is flagged for its provenance.
    for exact in (forecast, projected_total):
        row = amount_row(exact)
        assert row["role"] == HELD_OUT
        assert row["same_growth_other_kind"]
        assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-9)
    flagged = _run(frame, forecast, actuals, quantities=(RECIPIENTS,))
    assert "## Held out, growing as an input of the other kind" in (
        backcast_markdown(flagged)
    )

    def flagged_section(result):
        markdown = backcast_markdown(result)
        return markdown.split("## Held out, growing as an input", 1)[1].split("\n## ")[
            0
        ]

    # Flagged rows are listed by comparator kind, as targeted rows are.
    assert "### Against outturns" in flagged_section(flagged)
    assert "### Against projections" not in flagged_section(flagged)
    assert "growing as an input of the other kind" not in backcast_markdown(
        _run(frame, forecast, revised, quantities=(RECIPIENTS,))
    )
    # The population branch alike: a projected population that grows exactly
    # as the population outturn is held out and flagged for the method that
    # fits the population.
    people = _actuals(frame, (EVERYONE,), {(EVERYONE.name, COUNT): 1.04})
    population_projected = replace(
        inputs, vintage=MIXED, projected_inputs=frozenset({POPULATION_INPUT})
    )
    for case, role, alike in (
        (inputs, TARGETED, False),
        (population_projected, HELD_OUT, True),
    ):
        ran = _run(frame, case, people, quantities=(EVERYONE,))
        row = _row(ran, "uniform_per_capita", EVERYONE.name, COUNT)
        assert row["role"] == role
        assert row["same_growth_other_kind"] == alike
    # A forecast names every input as projected, or none; naming some calls
    # the rest outturns, which it is refused rather than relabelled.
    with pytest.raises(BackcastInputError, match=r"leaves out \['benefit_total'"):
        replace(
            inputs,
            vintage=FORECAST,
            projected_inputs=frozenset({DEMOGRAPHICS_INPUT, POPULATION_INPUT}),
        )
    assert (
        replace(
            inputs,
            vintage=FORECAST,
            projected_inputs=frozenset(
                {DEMOGRAPHICS_INPUT, POPULATION_INPUT, "benefit_total"}
            ),
        ).projected_inputs
        == forecast.projected_inputs
    )
    # A projected population from the same series leaves the realized total
    # fitted: one identifier, two vintages.
    projected_population = replace(
        inputs, vintage=MIXED, projected_inputs=frozenset({POPULATION_INPUT})
    )
    assert projected_population.population_series == SYNTHETIC
    assert amount_row(projected_population)["role"] == TARGETED
    assert projected_population.described()["projected"] == [POPULATION_INPUT]
    assert replace(inputs, vintage=FORECAST).described()["projected"] == [
        "benefit_total",
        DEMOGRAPHICS_INPUT,
        POPULATION_INPUT,
    ]
    # A projected total fits the same projection, and its row is a
    # comparison with that projection, not an outturn.
    projections = ActualSet(replace(a, kind=PROJECTION) for a in actuals)
    fitted = amount_row(projected_total, projections)
    assert fitted["role"] == TARGETED
    assert fitted["actual_kind"] == PROJECTION
    against = backcast_markdown(
        _run(frame, projected_total, projections, quantities=(RECIPIENTS,))
    ).split("## Targeted rows", 1)[1]
    assert "### Against projections" in against
    assert "### Against outturns" not in against
    # An outturn scored against a projection is held out the same way.
    assert amount_row(inputs, projections)["same_growth_other_kind"]
    assert amount_row(inputs, projections)["role"] == HELD_OUT
    against_projection = flagged_section(
        _run(frame, inputs, projections, quantities=(RECIPIENTS,))
    )
    assert "### Against projections" in against_projection
    assert "### Against outturns" not in against_projection
    revised_projections = ActualSet(replace(a, kind=PROJECTION) for a in revised)
    assert amount_row(inputs, revised_projections)["role"] == HELD_OUT
    with pytest.raises(BackcastInputError, match="must name their projected"):
        replace(inputs, vintage=MIXED)
    with pytest.raises(BackcastInputError, match="Realized inputs are outturns"):
        replace(inputs, projected_inputs=frozenset({POPULATION_INPUT}))
    with pytest.raises(BackcastInputError, match="not input slots"):
        replace(inputs, vintage=MIXED, projected_inputs=frozenset({SYNTHETIC}))
    # A total named after a slot would make the slot ambiguous.
    with pytest.raises(BackcastInputError, match="may not be named"):
        replace(
            inputs,
            series=SeriesProjection(
                totals={POPULATION_INPUT: inputs.series.totals["benefit_total"]}
            ),
            series_ids={POPULATION_INPUT: SYNTHETIC},
        )
    # Identifiers name exactly the totals, as strings: one for no total
    # would invent a slot, and a coerced None would hide a missing identity.
    with pytest.raises(BackcastInputError, match=r"names \['ghost'\], which are not"):
        replace(inputs, series_ids={"benefit_total": SYNTHETIC, "ghost": SYNTHETIC})
    # A padded identifier would be another series, silently.
    for bad in (None, 7, " ", f" {SYNTHETIC}"):
        with pytest.raises(BackcastInputError, match="non-empty string"):
            replace(inputs, series_ids={"benefit_total": bad})
    with pytest.raises(BackcastInputError, match="slot that is not a string"):
        replace(inputs, vintage=MIXED, projected_inputs=frozenset({None}))
    with pytest.raises(BackcastInputError, match="set of input slots"):
        replace(inputs, vintage=MIXED, projected_inputs=None)


def test_indices_carry_a_vintage():
    """An index moves projected amounts, so it is an input slot: named as
    projected under a mixed vintage, projected with everything else under a
    forecast, and a forecast that leaves it out calls it an outturn."""
    frame, inputs, _ = _small_case()
    indexed = replace(
        inputs,
        series=SeriesProjection(
            totals=inputs.series.totals,
            indices={"price_index": {BASE: 1.0, TARGET: 1.03}},
        ),
    )
    forecast = replace(indexed, vintage=FORECAST)
    assert "price_index" in forecast.projected_inputs
    assert forecast.described()["projected"] == [
        "benefit_total",
        DEMOGRAPHICS_INPUT,
        POPULATION_INPUT,
        "price_index",
    ]
    with pytest.raises(BackcastInputError, match=r"leaves out \['price_index'\]"):
        replace(
            indexed,
            vintage=FORECAST,
            projected_inputs=frozenset(
                {DEMOGRAPHICS_INPUT, POPULATION_INPUT, "benefit_total"}
            ),
        )
    mixed = replace(indexed, vintage=MIXED, projected_inputs=frozenset({"price_index"}))
    assert mixed.described()["projected"] == ["price_index"]
    with pytest.raises(BackcastInputError, match="Realized inputs are outturns"):
        replace(indexed, projected_inputs=frozenset({"price_index"}))
    with pytest.raises(BackcastInputError, match="may not be named"):
        replace(
            inputs,
            series=SeriesProjection(
                totals=inputs.series.totals,
                indices={POPULATION_INPUT: {BASE: 1.0, TARGET: 1.0}},
            ),
        )


def test_a_cell_never_targets_a_count_the_population_does_not_fit():
    """A method that grows persons by a projected population and also fits
    one demographic cell, an outturn of the same series, that holds every
    person. The population, of the other kind, does not fit the outturn,
    and no count is targeted through a cell, so the unfiltered person count
    is held out: marked as a count of a fitted cell, and flagged because
    the projected population grows exactly as it. (Every ``_run`` checks
    that no targeted row is flagged or marked.)"""
    n = 50
    weights = np.random.default_rng(1).uniform(800, 1200, n)
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(n, dtype="int64"),
                    "person_household_id": np.arange(n, dtype="int64"),
                    "one": np.ones(n, dtype="int64"),
                }
            ),
            "household": pd.DataFrame({"household_id": np.arange(n, dtype="int64")}),
        },
        SCHEMA,
        {"household": Weights(values=weights, kind=WeightKind.CALIBRATED)},
    )
    total = float(weights.sum())
    demographics = DemographicProjection(
        counts=pd.DataFrame(
            {"one": [1, 1], "count": [total, total * 1.04], "year": [BASE, TARGET]}
        ),
        cells=("one",),
        source="synthetic",
    )
    inputs = ProjectionInputs(
        demographics=demographics,
        population={BASE: total, TARGET: total * 1.04},
        vintage=MIXED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        projected_inputs=frozenset({POPULATION_INPUT}),
    )
    both = ProjectionMethod(
        name="population_and_cell",
        project=uniform_growth().project,
        reweights_to=None,
        targets_population=True,
        scales_weights_uniformly=True,
    )
    people = Quantity("people", "synthetic", "person", (COUNT,), count_margin=("one",))
    actuals = _actuals(frame, (people,), {("people", COUNT): 1.04})
    result = _run(frame, inputs, actuals, methods=(both,), quantities=(people,))
    row = _row(result, "population_and_cell", "people", COUNT)
    assert row["role"] == HELD_OUT
    assert row["constituents_fitted"]
    assert row["same_growth_other_kind"]
    assert "growing as an input of the other kind" in backcast_markdown(result)


def test_method_owned_cells_carry_their_own_vintage():
    """A method's own cells carry their own vintage. A count of one of them,
    as outturns, is held out and marked as a count of fitted cells, like
    every cell count; as projections, it is unmarked evidence against the
    outturn, flagged for its provenance when it grows exactly as the
    outturn."""
    frame, inputs, _ = _small_case()
    columns = ("age", "is_female", "receives_benefit")
    cells = _demographics(
        frame, {lambda r: bool(r["receives_benefit"]): 1.1}, columns=columns
    )
    one_cell = Quantity(
        name="old_women_receiving",
        family="synthetic",
        entity="person",
        metrics=(COUNT,),
        filters=(
            Filter("age", values=(70,)),
            Filter("is_female", values=(True,)),
            Filter("receives_benefit", values=(True,)),
        ),
        count_margin=columns,
    )
    actuals = _actuals(frame, (one_cell,), {(one_cell.name, COUNT): 1.1})

    def method(projected):
        return static_aging_method(
            "projected" if projected else "outturn",
            demographics=cells,
            demographics_series=SYNTHETIC,
            demographics_projected=projected,
            epochs=600,
            max_weight_ratio=3.0,
        )

    result = _run(
        frame, inputs, actuals, methods=(method(False),), quantities=(one_cell,)
    )
    outturn = _row(result, "outturn", one_cell.name, COUNT)
    assert outturn["role"] == HELD_OUT
    assert outturn["constituents_fitted"]
    assert backcast_report(result)["method_inputs"]["outturn"]["cell_series"] == (
        SYNTHETIC
    )
    exact = _row(
        _run(frame, inputs, actuals, methods=(method(True),), quantities=(one_cell,)),
        "projected",
        one_cell.name,
        COUNT,
    )
    assert exact["role"] == HELD_OUT
    assert not exact["constituents_fitted"]
    assert exact["same_growth_other_kind"]
    otherwise = _actuals(frame, (one_cell,), {(one_cell.name, COUNT): 1.15})
    result = _run(
        frame, inputs, otherwise, methods=(method(True),), quantities=(one_cell,)
    )
    assert _row(result, "projected", one_cell.name, COUNT)["role"] == HELD_OUT
    assert not _row(result, "projected", one_cell.name, COUNT)["same_growth_other_kind"]
    # Nor is one 2e-9 in log away from the cell's growth.
    near = _actuals(frame, (one_cell,), {(one_cell.name, COUNT): 1.1 * (1 + 2e-9)})
    near_row = _row(
        _run(frame, inputs, near, methods=(method(True),), quantities=(one_cell,)),
        "projected",
        one_cell.name,
        COUNT,
    )
    assert not near_row["same_growth_other_kind"]
    report = backcast_report(result)
    assert report["method_inputs"]["projected"]["cells_projected"] is True
    with pytest.raises(ValueError, match="names margins"):
        ProjectionMethod(
            name="margins",
            project=_carry_forward,
            reweights_to=columns,
            cell_series={("age", "is_female"): "census.like"},
            cells_projected={("receives_benefit",): True},
        )


def test_a_sum_of_fitted_cells_is_evidence_when_compositions_differ():
    """Static aging grows each cell from the frame's own base count. When
    the published base composition differs, the sum of the fitted cells
    grows at another rate than the published sum: every cell fits, the
    aggregate misses, and the miss must count. Both counts are held out and
    marked."""
    frame, inputs, _ = _small_case()
    base = _cells(frame, ("age", "is_female"))
    published = base.copy()
    # The published base has twice the frame's old women; old women grow
    # 50%, old men stay flat, the young stay flat.
    old_women = (published["age"] == 70) & published["is_female"]
    published.loc[old_women, "count"] *= 2.0
    target = published.copy()
    target.loc[old_women, "count"] *= 1.5
    projection = DemographicProjection(
        counts=pd.concat([published.assign(year=BASE), target.assign(year=TARGET)]),
        cells=("age", "is_female"),
        source="synthetic",
    )
    inputs = replace(inputs, demographics=projection)

    def published_count(table, quantity):
        keep = np.ones(len(table), dtype=bool)
        for condition in quantity.filters:
            keep &= condition.mask(table[condition.column].to_numpy())
        return float(table.loc[keep, "count"].sum())

    actuals = ActualSet(
        Actual(
            quantity.name,
            year,
            "july_1",
            {COUNT: published_count(table, quantity)},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
        for quantity in (OLD, OLD_WOMEN)
        for year, table in ((BASE, published), (TARGET, target))
    )
    result = _run(
        frame, inputs, actuals, methods=(STATIC,), quantities=(OLD, OLD_WOMEN)
    )
    cell = _row(result, "static_aging", OLD_WOMEN.name, COUNT)
    assert cell["role"] == HELD_OUT
    assert cell["constituents_fitted"]
    assert cell["growth_ratio"] == pytest.approx(1.0, abs=1e-3)
    women = float(base.loc[old_women, "count"].sum())
    men = float(base.loc[(base["age"] == 70) & ~base["is_female"], "count"].sum())
    predicted = (1.5 * women + men) / (women + men)
    observed = (3.0 * women + men) / (2.0 * women + men)
    old = _row(result, "static_aging", OLD.name, COUNT)
    assert old["role"] == HELD_OUT
    assert old["constituents_fitted"]
    assert old["predicted_growth"] == pytest.approx(predicted, rel=1e-3)
    assert old["actual_growth"] == pytest.approx(observed)
    assert old["log_growth_error"] == pytest.approx(
        math.log(predicted / observed), abs=1e-3
    )
    assert abs(old["log_growth_error"]) > 0.03
    summary = result.summary().set_index(["method", "metric"])
    assert summary.loc[("static_aging", COUNT), "n_held_out"] == 2
    assert summary.loc[("static_aging", COUNT), "n_constituents_fitted"] == 2
    assert summary.loc[("static_aging", COUNT), "mean_abs_log_growth_error"] == (
        pytest.approx(
            (abs(old["log_growth_error"]) + abs(cell["log_growth_error"])) / 2
        )
    )
    assert "people_65_plus (constituent cells fitted)" in backcast_markdown(result)


def test_an_input_and_an_actual_of_one_series_must_grow_alike():
    """Matching identifiers do not make a fit when the values disagree: the
    run is refused, not scored with the error hidden."""
    frame, inputs, _ = _small_case()
    growth = {
        (RECIPIENTS.name, COUNT): 1.0,
        (RECIPIENTS.name, AMOUNT): 1.25,
        (RECIPIENTS.name, AVERAGE): 1.25,
    }
    actuals = _actuals(frame, (RECIPIENTS,), growth)
    with pytest.raises(BackcastInputError, match="grows by 1.1 and the actual by 1.25"):
        _run(frame, inputs, actuals, quantities=(RECIPIENTS,))
    everyone = _actuals(frame, (EVERYONE,), {(EVERYONE.name, COUNT): 1.10})
    with pytest.raises(BackcastInputError, match="population for people"):
        _run(frame, inputs, everyone, quantities=(EVERYONE,))
    # A cell's count is never targeted, so a cell input and an actual of one
    # series that grow apart are not refused: the row is evidence.
    cell = _actuals(frame, (OLD_WOMEN,), {(OLD_WOMEN.name, COUNT): 1.2})
    row = _row(
        _run(frame, inputs, cell, methods=(STATIC,), quantities=(OLD_WOMEN,)),
        "static_aging",
        OLD_WOMEN.name,
        COUNT,
    )
    assert row["role"] == HELD_OUT
    assert row["log_growth_error"] == pytest.approx(math.log(1.1 / 1.2), abs=0.01)
    # Under another series identifier the same actuals are evidence.
    other = _actuals(frame, (RECIPIENTS,), growth, series="synthetic.other")
    row = _row(
        _run(frame, inputs, other, quantities=(RECIPIENTS,)),
        "uniform_per_capita",
        RECIPIENTS.name,
        AMOUNT,
    )
    assert row["role"] == HELD_OUT
    assert row["growth_ratio"] == pytest.approx(1.1 / 1.25)


def test_a_failed_row_of_fitted_cells_leaves_every_summary_incomplete():
    """A method that predicts zero on a count of a cell it fits has failed,
    even when its other rows are right: the row is held out and marked, and
    the mark never moves it out of a summary. (A targeted row cannot fail:
    its prediction grows as its input, which grows as the positive
    actual.)"""
    frame, inputs, _ = _small_case()

    def drop_young_women(base, base_year, target_year, projection_inputs):
        projected = _carry_forward(base, base_year, target_year, projection_inputs)
        person = projected.person
        weights = projected.weights_for("household").values.copy()
        gone = (person["age"] == 30).to_numpy() & person["is_female"].to_numpy()
        weights[gone] = 0.0
        return Frame(
            {entity: projected.table(entity) for entity in projected.entities},
            projected.schema,
            {"household": Weights(values=weights, kind=WeightKind.CALIBRATED)},
            metadata=projected.metadata,
        )

    young_women = Quantity(
        name="young_women",
        family="synthetic",
        entity="person",
        metrics=(COUNT,),
        filters=(Filter("age", values=(30,)), Filter("is_female", values=(True,))),
        count_margin=("age", "is_female"),
    )
    actuals = _actuals(
        frame,
        (young_women, OLD),
        {(young_women.name, COUNT): 1.0, (OLD.name, COUNT): 1.1},
    )
    method = ProjectionMethod(name="drops", project=drop_young_women, reweights_to=None)
    result = _run(
        frame, inputs, actuals, methods=(method,), quantities=(young_women, OLD)
    )
    failed = _row(result, "drops", young_women.name, COUNT)
    assert failed["role"] == HELD_OUT
    assert failed["constituents_fitted"]
    assert math.isnan(failed["log_growth_error"])
    held = _row(result, "drops", OLD.name, COUNT)
    assert held["role"] == HELD_OUT
    assert held["growth_ratio"] == pytest.approx(1 / 1.1)
    for summary in (result.summary(), result.common_summary()):
        row = summary.set_index(["method", "metric"]).loc[("drops", COUNT)]
        assert row["n_unscorable"] == 1
        assert row["n_held_out"] == 2
        assert row["n_targeted"] == 0
        assert not bool(row["complete"])
        assert math.isnan(row["mean_abs_log_growth_error"])
    markdown = backcast_markdown(result)
    assert "## Unscorable rows" in markdown
    assert "| drops | young_women | count | held_out |" in markdown


def test_projected_comparators_are_summarized_apart():
    """A row against a projection (a CBO baseline) is a comparison with that
    projection: it never enters the outturn summaries, and a run with only
    such rows has no complete outturn summary."""
    frame, inputs, _ = _small_case()
    growth = {(OLD.name, COUNT): 1.1, (EVERYONE.name, COUNT): 1.04}
    actuals = list(_actuals(frame, (OLD, EVERYONE), growth))
    projected = [
        replace(a, kind=PROJECTION) if a.quantity == OLD.name else a for a in actuals
    ]
    outturns_only = _run(frame, inputs, actuals, quantities=(OLD, EVERYONE))
    assert outturns_only.projection_summary().empty
    assert backcast_report(outturns_only)["projection_summary"] == []
    assert "## Comparisons with projections" not in backcast_markdown(outturns_only)
    result = _run(frame, inputs, projected, quantities=(OLD, EVERYONE))
    row = _row(result, "uniform_per_capita", OLD.name, COUNT)
    assert row["actual_kind"] == PROJECTION
    assert row["role"] == HELD_OUT
    assert _row(result, "uniform_per_capita", EVERYONE.name, COUNT)["role"] == TARGETED
    summary = result.summary().set_index(["method", "metric"])
    assert summary.loc[("uniform_per_capita", COUNT), "n_held_out"] == 0
    assert summary.loc[("uniform_per_capita", COUNT), "n_targeted"] == 1
    assert not bool(summary.loc[("uniform_per_capita", COUNT), "complete"])
    against = result.projection_summary().set_index(["method", "metric"])
    assert against.loc[("uniform_per_capita", COUNT), "n_held_out"] == 1
    # The outturn row the method fits is not counted against projections.
    assert against.loc[("uniform_per_capita", COUNT), "n_targeted"] == 0
    assert bool(against.loc[("uniform_per_capita", COUNT), "complete"])
    # A quantity whose actuals change kind between the years has no growth:
    # a projected year cannot score against an outturn of another.
    changed = [
        replace(a, kind=PROJECTION)
        if a.quantity == OLD.name and a.year == TARGET
        else a
        for a in actuals
    ]
    with pytest.raises(BackcastInputError, match="mix outturns and projections"):
        _run(frame, inputs, changed, quantities=(OLD, EVERYONE))
    report = backcast_report(result)
    assert report["projection_summary"][0]["n_held_out"] == 1
    assert {a["kind"] for a in report["actuals"]} == {OUTTURN, PROJECTION}
    markdown = backcast_markdown(result)
    assert "## Comparisons with projections" in markdown
    assert "Projected growth" in markdown
    # Targeted rows are listed by comparator kind, as the summaries are.
    targeted = markdown.split("## Targeted rows", 1)[1]
    assert "### Against outturns" in targeted
    assert "### Against projections" not in targeted
    with pytest.raises(BackcastInputError, match="has kind 'estimate'"):
        replace(actuals[0], kind="estimate")


def test_static_aging_fitted_to_target_levels_does_not_target_cell_growth():
    """With anchor="projection" static aging fits the target year's cell
    levels, so a cell count's growth carries the frame's base-year gap: it
    is evidence, and unmarked. Fitting cell growth (the default) leaves the
    count held out too, marked as a count of fitted cells."""
    frame, inputs, _ = _small_case()
    actuals = _actuals(frame, (OLD_WOMEN,), {(OLD_WOMEN.name, COUNT): 1.1})
    # Published cells sit 10% above the frame's own counts in both years.
    published = inputs.demographics
    inputs = replace(
        inputs,
        demographics=DemographicProjection(
            counts=published.counts.assign(count=published.counts["count"] * 1.1),
            cells=published.cells,
            source="synthetic",
        ),
    )
    levels = static_aging_method(
        "static_aging_levels", anchor="projection", epochs=600, max_weight_ratio=3.0
    )
    assert not levels.fits_cell_growth
    assert STATIC.fits_cell_growth
    result = _run(
        frame, inputs, actuals, methods=(STATIC, levels), quantities=(OLD_WOMEN,)
    )
    fitted = _row(result, "static_aging", OLD_WOMEN.name, COUNT)
    assert fitted["role"] == HELD_OUT
    assert fitted["constituents_fitted"]
    assert abs(fitted["log_growth_error"]) < 0.01
    # Fitting target-year levels carries the 10% base gap into the growth.
    held = _row(result, "static_aging_levels", OLD_WOMEN.name, COUNT)
    assert held["role"] == HELD_OUT
    assert not held["constituents_fitted"]
    assert held["log_growth_error"] == pytest.approx(math.log(1.1), abs=0.01)


def test_a_margin_set_from_several_sources_names_a_series_per_margin():
    frame, inputs, _ = _small_case()
    columns = ("age", "is_female", "receives_benefit")
    margin = ProjectionMethod(
        name="margins",
        project=_carry_forward,
        reweights_to=columns,
        cell_series={
            ("age", "is_female"): "census.like",
            ("receives_benefit",): "ssa.like",
        },
        cells_projected=False,
        cell_projection=_demographics(frame, {}, columns=columns),
    )
    assert margin.fitted_cell_series(inputs, ("age", "is_female")) == "census.like"
    assert margin.fitted_cell_series(inputs, ("age",)) == "census.like"
    assert margin.fitted_cell_series(inputs, ("receives_benefit",)) == "ssa.like"
    # No single published margin holds age and receipt together.
    assert margin.fitted_cell_series(inputs, ("age", "receives_benefit")) is None
    with pytest.raises(ValueError, match="outside its cells"):
        ProjectionMethod(
            name="bad",
            project=_carry_forward,
            reweights_to=("age",),
            cell_series={("is_female",): "census.like"},
            cells_projected=False,
        )
    recipient_cells = Quantity(
        name="recipient_cells",
        family="synthetic",
        entity="person",
        metrics=(COUNT,),
        filters=(Filter("receives_benefit", values=(True,)),),
        count_margin=("receives_benefit",),
    )
    margins = _demographics(
        frame,
        {lambda r: bool(r["receives_benefit"]): 1.1},
        columns=("age", "is_female", "receives_benefit"),
    )
    method = static_aging_method(
        "static_aging_margins",
        demographics=margins,
        demographics_series={
            ("age", "is_female"): "census.like",
            ("receives_benefit",): "ssa.like",
        },
        demographics_projected=False,
        epochs=600,
        max_weight_ratio=3.0,
    )
    actuals = [
        *_actuals(frame, (OLD,), {(OLD.name, COUNT): 1.1}, series="census.like"),
        *_actuals(
            frame,
            (recipient_cells,),
            {(recipient_cells.name, COUNT): 1.1},
            series="ssa.like",
        ),
    ]
    result = _run(
        frame,
        inputs,
        actuals,
        methods=(method,),
        quantities=(OLD, recipient_cells),
    )
    # Both sum several joint cells, so both stay evidence. No one published
    # margin holds a joint cell, so none is targeted either.
    for name in (OLD.name, "recipient_cells"):
        row = _row(result, method.name, name, COUNT)
        assert row["role"] == HELD_OUT
        assert row["constituents_fitted"]


def test_a_person_amount_summed_to_households_is_fitted_when_weights_nest():
    """Static aging preserves a person column's total over person weights.
    Summed to households, it keeps that total when every person carries
    their household's weight, so the household amount is fitted too."""
    from microcosm.calibrate.backcast import _weights_nest

    frame, inputs, _ = _small_case()
    per_household = Quantity(
        "benefit_by_household", "synthetic", "household", (AMOUNT,), ("benefit",)
    )
    actuals = _actuals(frame, (per_household,), {(per_household.name, AMOUNT): 1.1})
    result = _run(
        frame, inputs, actuals, methods=(STATIC,), quantities=(per_household,)
    )
    row = _row(result, "static_aging", per_household.name, AMOUNT)
    assert row["role"] == TARGETED
    assert row["growth_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert _weights_nest(frame, "household")
    # Two people in one household with their own person weights do not nest.
    person = frame.person.copy()
    person["person_household_id"] = np.repeat(np.arange(200), 2)
    split = Frame(
        {"person": person, "household": frame.table("household").iloc[:200]},
        SCHEMA,
        {
            "household": Weights(values=np.ones(200), kind=WeightKind.CALIBRATED),
            "person": Weights(
                values=np.linspace(1.0, 2.0, len(person)), kind=WeightKind.CALIBRATED
            ),
        },
    )
    assert not _weights_nest(split, "household")


def test_actuals_from_frame_refuses_projections_and_unreadable_years():
    projected = _frame(metadata={"projection_year": TARGET})
    with pytest.raises(BackcastInputError, match="not an observation"):
        actuals_from_frame(
            projected,
            (OLD,),
            year=TARGET,
            period="calendar_year",
            series=SYNTHETIC,
            source=SOURCE,
        )
    unreadable = _frame(metadata={"time_period": "mid-2024"})
    with pytest.raises(BackcastInputError, match="is not a year"):
        actuals_from_frame(
            unreadable,
            (OLD,),
            year=TARGET,
            period="calendar_year",
            series=SYNTHETIC,
            source=SOURCE,
        )
    dated = _frame(metadata={"time_period": "2024-07-01"})
    (observed,) = actuals_from_frame(
        dated, (OLD,), year=TARGET, period="july_1", series=SYNTHETIC, source=SOURCE
    )
    assert observed.year == TARGET


def test_refuses_a_quantity_the_base_frame_measures_at_zero():
    frame, inputs, _ = _small_case()
    person = frame.person.copy()
    person["other_benefit"] = 0.0
    frame = Frame(
        {"person": person, "household": frame.table("household")},
        SCHEMA,
        {"household": frame.weights_for("household")},
    )
    other = Quantity("other", "synthetic", "person", (COUNT,), ("other_benefit",))
    actuals = ActualSet(
        Actual(
            "other",
            year,
            "calendar_year",
            {COUNT: 10.0},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
        for year in (BASE, TARGET)
    )
    with pytest.raises(BackcastInputError, match="gap in the base frame"):
        _run(frame, inputs, actuals, quantities=(other,))


def test_report_converts_arrays_and_refuses_other_objects():
    frame, inputs, actuals = _small_case()

    def with_diagnostics(value):
        def project(base, base_year, target_year, projection_inputs):
            return MethodOutput(
                frame=_carry_forward(base, base_year, target_year, projection_inputs),
                diagnostics={"value": value},
            )

        return ProjectionMethod(name="diagnosed", project=project)

    result = _run(
        frame, inputs, actuals, methods=(with_diagnostics(np.array([1.0, np.nan])),)
    )
    report = backcast_report(result)
    assert report["diagnostics"]["diagnosed"]["value"] == [1.0, None]
    json.dumps(report, allow_nan=False)
    result = _run(frame, inputs, actuals, methods=(with_diagnostics(object()),))
    with pytest.raises(BackcastInputError, match="is not JSON"):
        backcast_report(result)


def test_refuses_a_filter_column_with_missing_values():
    frame = _frame()
    person = frame.person.copy()
    person["age"] = person["age"].astype(float)
    person.loc[0, "age"] = np.nan
    frame = Frame(
        {"person": person, "household": frame.table("household")},
        SCHEMA,
        {"household": frame.weights_for("household")},
    )
    with pytest.raises(BackcastInputError, match="missing for 1 rows"):
        measure_quantity(frame, OLD)


def test_a_count_margin_must_decide_the_count():
    with pytest.raises(ValueError, match="count margin and amount"):
        Quantity("q", "s", "person", (COUNT,), ("benefit",), count_margin=("age",))
    with pytest.raises(ValueError, match="outside its count margin"):
        Quantity(
            "q",
            "s",
            "person",
            (COUNT,),
            filters=(Filter("receives_benefit", values=(True,)),),
            count_margin=("age",),
        )
    frame, inputs, actuals = _small_case()
    households = Quantity(OLD.name, "s", "household", (COUNT,), count_margin=("age",))
    with pytest.raises(BackcastInputError, match="person cells do not decide"):
        _run(frame, inputs, actuals, quantities=(households,))


def test_static_aging_refuses_a_person_outside_every_cell():
    """Cells banded at one coding leave a person coded another way out of
    every fitted cell; a cell with no base-year count has no growth. Both
    are refused before fitting."""
    frame = _frame()
    demographics = _demographics(frame, {lambda r: r["age"] == 70: 1.1})
    person = frame.person.copy()
    person.loc[0, "age"] = 82
    unbanded = Frame(
        {"person": person, "household": frame.table("household")},
        SCHEMA,
        {"household": frame.weights_for("household")},
    )
    inputs = _inputs(unbanded, demographics, population_growth=1.04, benefit_growth=1.1)
    actuals = _actuals(unbanded, (OLD,), {(OLD.name, COUNT): 1.1})
    with pytest.raises(BackcastInputError, match="no cell with a positive 2023 count"):
        _run(unbanded, inputs, actuals, methods=(STATIC,))

    counts = demographics.counts.copy()
    empty = (counts["year"] == BASE) & (counts["age"] == 70) & counts["is_female"]
    counts.loc[empty, "count"] = 0.0
    zero_base = DemographicProjection(counts=counts, cells=demographics.cells)
    inputs = _inputs(frame, zero_base, population_growth=1.04, benefit_growth=1.1)
    actuals = _actuals(frame, (OLD,), {(OLD.name, COUNT): 1.1})
    with pytest.raises(BackcastInputError, match="is_female': True"):
        _run(frame, inputs, actuals, methods=(STATIC,))


def _age_projection(base: dict, target: dict) -> DemographicProjection:
    rows = [{"age": age, "count": count, "year": BASE} for age, count in base.items()]
    rows += [
        {"age": age, "count": count, "year": TARGET} for age, count in target.items()
    ]
    return DemographicProjection(
        counts=pd.DataFrame(rows), cells=("age",), source="synthetic"
    )


def _one_total_inputs(demographics, column_series, totals, **overrides):
    """Flat population; every total in ``totals`` from the synthetic series."""
    return ProjectionInputs(
        demographics=demographics,
        population={BASE: 1_000.0, TARGET: 1_000.0},
        series=SeriesProjection(totals=totals),
        column_series=column_series,
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
        series_ids=dict.fromkeys(totals, SYNTHETIC),
        **overrides,
    )


def _stamped(frame, tables, weights, year):
    return Frame(
        tables,
        frame.schema,
        weights,
        metadata={**frame.metadata, "projection_year": year},
    )


def test_a_targeted_row_predicts_its_input_growth():
    """Round seven's first counterexample. Two single-person households hold
    benefits of 1e12 and -999,999,999,000, a person-weighted total of 1,000.
    A method keeps every person weight and every benefit, so it keeps the
    total and each column exactly, but raises the first household's weight
    by 5e-10. Summed on household weights the benefit grows from 1,000 to
    1,500: the weights nest within the check's relative 1e-9, and
    cancellation turns the small weight change into a large change in the
    sum. No check of the frames bounds that, so a row is targeted only when
    the method's own prediction also matches its input's growth. This one
    predicts 1.5 against the total's 1.0 and is held out with its error; the
    method that keeps the household weights too is targeted. The check
    reads the prediction and the input, never the actual."""
    person = pd.DataFrame(
        {
            "person_id": np.arange(2, dtype="int64"),
            "person_household_id": np.arange(2, dtype="int64"),
            "age": [30, 70],
            "benefit": [1e12, -999_999_999_000.0],
        }
    )
    household = pd.DataFrame({"household_id": np.arange(2, dtype="int64")})
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {
            "person": Weights(values=np.ones(2), kind=WeightKind.CALIBRATED),
            "household": Weights(values=np.ones(2), kind=WeightKind.CALIBRATED),
        },
    )
    inputs = _one_total_inputs(
        _age_projection({30: 1.0, 70: 1.0}, {30: 1.0, 70: 1.0}),
        {"benefit": "bt"},
        {"bt": {BASE: 1_000.0, TARGET: 1_000.0}},
    )

    def household_weights(values):
        def project(frame, base_year, target_year, inputs):  # noqa: ARG001
            return _stamped(
                frame,
                {entity: frame.table(entity) for entity in frame.entities},
                {
                    "person": frame.weights_for("person"),
                    "household": Weights(
                        values=np.asarray(values), kind=WeightKind.CALIBRATED
                    ),
                },
                target_year,
            )

        return project

    flags = {"preserves_series_totals": True, "preserves_each_column": True}
    nudges = ProjectionMethod(
        name="nudges", project=household_weights([1 + 5e-10, 1.0]), **flags
    )
    keeps = ProjectionMethod(
        name="keeps", project=household_weights([1.0, 1.0]), **flags
    )
    per_household = Quantity(
        "per_household", "synthetic", "household", (AMOUNT,), ("benefit",)
    )
    result = _run(
        frame,
        inputs,
        _actuals(frame, (per_household,), {("per_household", AMOUNT): 1.0}),
        methods=(nudges, keeps),
        quantities=(per_household,),
    )
    held = _row(result, "nudges", "per_household", AMOUNT)
    assert held["role"] == HELD_OUT
    assert held["predicted_growth"] == pytest.approx(1.5, rel=1e-6)
    assert held["log_growth_error"] == pytest.approx(math.log(1.5), rel=1e-6)
    kept = _row(result, "keeps", "per_household", AMOUNT)
    assert kept["role"] == TARGETED
    assert kept["log_growth_error"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("follower_in_base", [False, True])
def test_a_column_the_method_adds_to_a_total_counts_as_its_member(follower_in_base):
    """Round seven's second counterexample. Columns ``a`` and ``b`` both
    follow total T, whose statistic is ``a`` alone. A totals-only method
    moves 30% of ``a`` into ``b`` and grows the two together by T's 1.1, as
    it declares. When the base frame lacks ``b``, the members of T were read
    from the base frame alone and ``a`` looked like T's only member. Its
    amount, which grows 0.77, is held out with that error: ``b`` is now read
    from the projected frame as a member, and the prediction misses T's
    growth besides. :func:`test_a_totals_members_are_read_from_both_frames`
    checks the membership alone."""
    columns = {"a": [100.0, 200.0, 300.0, 400.0]}
    if follower_in_base:
        columns["b"] = [0.0] * 4
    person = pd.DataFrame(
        {
            "person_id": np.arange(4, dtype="int64"),
            "person_household_id": np.arange(4, dtype="int64"),
            "age": [30, 30, 70, 70],
            **columns,
        }
    )
    household = pd.DataFrame({"household_id": np.arange(4, dtype="int64")})
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.ones(4), kind=WeightKind.CALIBRATED)},
    )

    def splits(frame, base_year, target_year, inputs):  # noqa: ARG001
        person = frame.person.copy()
        person["b"] = 0.3 * 1.1 * person["a"]
        person["a"] = 0.7 * 1.1 * person["a"]
        return _stamped(
            frame,
            {"person": person, "household": frame.table("household")},
            {"household": frame.weights_for("household")},
            target_year,
        )

    inputs = _one_total_inputs(
        _age_projection({30: 2.0, 70: 2.0}, {30: 2.0, 70: 2.0}),
        {"a": "T", "b": "T"},
        {"T": {BASE: 1_000.0, TARGET: 1_100.0}},
        total_columns={"T": ["a"]},
    )
    method = ProjectionMethod(
        name="splits", project=splits, preserves_series_totals=True
    )
    a_amount = Quantity("a_amount", "synthetic", "person", (AMOUNT,), ("a",))
    row = _row(
        _run(
            frame,
            inputs,
            _actuals(frame, (a_amount,), {("a_amount", AMOUNT): 1.1}),
            methods=(method,),
            quantities=(a_amount,),
        ),
        "splits",
        "a_amount",
        AMOUNT,
    )
    assert row["role"] == HELD_OUT
    assert row["predicted_growth"] == pytest.approx(0.77)
    assert row["log_growth_error"] == pytest.approx(math.log(0.7))


@pytest.mark.parametrize("follower", ["created", "dropped"])
def test_a_totals_members_are_read_from_both_frames(follower):
    """Columns ``a`` and ``b`` follow total T, whose statistic is ``a`` alone,
    and a totals-only method keeps only T's combined growth. It grows ``a``
    by T's 1.1 and either creates ``b`` at zero (absent from the base frame)
    or drops it (absent from the projected frame), so the prediction matches
    T and the error is zero. ``b`` is still a member of T, read from
    whichever frame holds it, so the method has not shown that it keeps
    ``a``'s growth apart from ``b``'s, and the row is held out. Reading
    members from one frame alone would target it in one of the two cases."""
    columns = {"a": [100.0, 200.0, 300.0, 400.0]}
    if follower == "dropped":
        columns["b"] = [0.0] * 4
    person = pd.DataFrame(
        {
            "person_id": np.arange(4, dtype="int64"),
            "person_household_id": np.arange(4, dtype="int64"),
            "age": [30, 30, 70, 70],
            **columns,
        }
    )
    household = pd.DataFrame({"household_id": np.arange(4, dtype="int64")})
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.ones(4), kind=WeightKind.CALIBRATED)},
    )

    def grows_a(frame, base_year, target_year, inputs):  # noqa: ARG001
        person = frame.person.copy()
        person["a"] = 1.1 * person["a"]
        if follower == "created":
            person["b"] = 0.0
        else:
            person = person.drop(columns="b")
        return _stamped(
            frame,
            {"person": person, "household": frame.table("household")},
            {"household": frame.weights_for("household")},
            target_year,
        )

    inputs = _one_total_inputs(
        _age_projection({30: 2.0, 70: 2.0}, {30: 2.0, 70: 2.0}),
        {"a": "T", "b": "T"},
        {"T": {BASE: 1_000.0, TARGET: 1_100.0}},
        total_columns={"T": ["a"]},
    )
    method = ProjectionMethod(
        name="grows_a", project=grows_a, preserves_series_totals=True
    )
    a_amount = Quantity("a_amount", "synthetic", "person", (AMOUNT,), ("a",))
    row = _row(
        _run(
            frame,
            inputs,
            _actuals(frame, (a_amount,), {("a_amount", AMOUNT): 1.1}),
            methods=(method,),
            quantities=(a_amount,),
        ),
        "grows_a",
        "a_amount",
        AMOUNT,
    )
    assert row["role"] == HELD_OUT
    assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-12)


def test_a_population_count_predicts_the_population_growth():
    """A method that declares it grows persons by the population input, but
    grows every weight by 1.10 where the input grows 1.04, holds the person
    count out with its error, log(1.10 / 1.04). Uniform growth, which grows
    weights by the input, has the row targeted."""
    frame = _frame()
    inputs = _inputs(
        frame, _demographics(frame, {}), population_growth=1.04, benefit_growth=1.1
    )

    def grows_weights(frame, base_year, target_year, inputs):  # noqa: ARG001
        return _stamped(
            frame,
            {entity: frame.table(entity) for entity in frame.entities},
            {
                "household": Weights(
                    values=frame.weights_for("household").values * 1.10,
                    kind=WeightKind.CALIBRATED,
                )
            },
            target_year,
        )

    claims = ProjectionMethod(
        name="claims_population",
        project=grows_weights,
        reweights_to=(),
        targets_population=True,
        scales_weights_uniformly=True,
    )
    people = Quantity("people", "synthetic", "person", (COUNT,))
    result = _run(
        frame,
        inputs,
        _actuals(frame, (people,), {("people", COUNT): 1.04}),
        methods=(claims, uniform_growth()),
        quantities=(people,),
    )
    missed = _row(result, "claims_population", "people", COUNT)
    assert missed["role"] == HELD_OUT
    assert missed["log_growth_error"] == pytest.approx(math.log(1.10 / 1.04))
    assert _row(result, "uniform_per_capita", "people", COUNT)["role"] == TARGETED


def test_a_part_flag_needs_the_prediction_to_grow_as_the_total():
    """Columns ``c1`` and ``c2`` follow total T, which measures both. ``c1``
    holds 2**53 and -(2**53 - 1), a person-weighted sum of 1. Uniform growth
    per capita multiplies every value by T's 1.5, but the second value
    rounds, so the part's prediction grows 2.0, not 1.5. Its actual grows as
    T, so the row is held out with error log(2 / 1.5), and not flagged as a
    part whose error is about zero by the method's algebra."""
    person = pd.DataFrame(
        {
            "person_id": np.arange(2, dtype="int64"),
            "person_household_id": np.arange(2, dtype="int64"),
            "age": [30, 70],
            "c1": [float(2**53), -float(2**53 - 1)],
            "c2": [10.0, 20.0],
        }
    )
    household = pd.DataFrame({"household_id": np.arange(2, dtype="int64")})
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.ones(2), kind=WeightKind.CALIBRATED)},
    )
    inputs = _one_total_inputs(
        _age_projection({30: 1.0, 70: 1.0}, {30: 1.0, 70: 1.0}),
        {"c1": "T", "c2": "T"},
        {"T": {BASE: 31.0, TARGET: 46.5}},
    )
    part = Quantity("part", "synthetic", "person", (AMOUNT,), ("c1",))
    row = _row(
        _run(
            frame,
            inputs,
            _actuals(frame, (part,), {("part", AMOUNT): 1.5}),
            quantities=(part,),
        ),
        "uniform_per_capita",
        "part",
        AMOUNT,
    )
    assert row["role"] == HELD_OUT
    assert row["predicted_growth"] == pytest.approx(2.0)
    assert row["log_growth_error"] == pytest.approx(math.log(2.0 / 1.5))
    assert not row["same_growth_part_of_total"]


def test_a_cell_count_is_never_targeted():
    """Round eight's counterexample. Static aging fits each cell's count from
    the persons the cell holds, then uprates every mapped column: mapping
    ``age`` to an index that grows 1.5 moves the 20-year-old, whose cell
    stays flat, into the age-30 cell, whose count doubles. The age-30 count
    in the projected frame is then the 20-year-old's, which grows 1.0
    against the cell's 2.0. The frames cannot show which persons a count
    holds, so a cell count is held out either way, its error scored: 1.0
    against 2.0 with the index, the fit's residual without it, marked as a
    count of a fitted cell."""
    person = pd.DataFrame(
        {
            "person_id": np.arange(2, dtype="int64"),
            "person_household_id": np.arange(2, dtype="int64"),
            "age": [20.0, 30.0],
        }
    )
    household = pd.DataFrame({"household_id": np.arange(2, dtype="int64")})
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.ones(2), kind=WeightKind.CALIBRATED)},
    )
    demographics = _age_projection({20.0: 1.0, 30.0: 1.0}, {20.0: 1.0, 30.0: 2.0})
    age_30 = Quantity(
        "age_30",
        "synthetic",
        "person",
        (COUNT,),
        filters=(Filter("age", values=(30.0,)),),
        count_margin=("age",),
    )
    actuals = _actuals(frame, (age_30,), {("age_30", COUNT): 2.0})
    method = static_aging_method(epochs=2000, max_weight_ratio=4.0)
    for indexed in (True, False):
        series = {"indices": {"idx": {BASE: 1.0, TARGET: 1.5}}} if indexed else {}
        inputs = ProjectionInputs(
            demographics=demographics,
            population={BASE: 2.0, TARGET: 3.0},
            series=SeriesProjection(**series),
            column_series={"age": "idx"} if indexed else {},
            vintage=REALIZED,
            demographics_series=SYNTHETIC,
            population_series="synthetic.population",
        )
        row = _row(
            _run(frame, inputs, actuals, methods=(method,), quantities=(age_30,)),
            "static_aging",
            "age_30",
            COUNT,
        )
        assert row["role"] == HELD_OUT
        if indexed:
            assert row["predicted_growth"] == pytest.approx(1.0, rel=1e-3)
        else:
            assert row["constituents_fitted"]
            assert row["predicted_growth"] == pytest.approx(2.0, rel=1e-3)


@pytest.mark.parametrize("dtype", ["object", "boolean"])
def test_a_missing_cell_value_outside_the_count_does_not_stop_the_run(dtype):
    """Sol's round-nine case: a weighted person aged 70 has no value in a
    second cell column the count does not filter on. The age-30 count, of
    a cell a method fits at growth 2.0, is held out and marked, with the
    method's exact prediction; the missing value raises nothing."""
    female = pd.Series([False, False, pd.NA], dtype=dtype)
    person = pd.DataFrame(
        {
            "person_id": np.arange(3, dtype="int64"),
            "person_household_id": np.arange(3, dtype="int64"),
            "age": [30, 30, 70],
            "is_female": female,
        }
    )
    household = pd.DataFrame({"household_id": np.arange(3, dtype="int64")})
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.ones(3), kind=WeightKind.CALIBRATED)},
    )
    counts = pd.DataFrame(
        {
            "age": [30, 70, 30, 70],
            "is_female": [False, False, False, False],
            "count": [2.0, 1.0, 4.0, 1.0],
            "year": [BASE, BASE, TARGET, TARGET],
        }
    )
    inputs = ProjectionInputs(
        demographics=DemographicProjection(
            counts=counts, cells=("age", "is_female"), source="synthetic"
        ),
        population={BASE: 3.0, TARGET: 5.0},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
    )

    def doubles_the_young(frame, base_year, target_year, inputs):  # noqa: ARG001
        factor = np.where(frame.person["age"].to_numpy() == 30, 2.0, 1.0)
        return _stamped(
            frame,
            {entity: frame.table(entity) for entity in frame.entities},
            {
                "household": Weights(
                    values=frame.weights_for("household").values * factor,
                    kind=WeightKind.CALIBRATED,
                )
            },
            target_year,
        )

    method = ProjectionMethod(
        name="doubles_the_young", project=doubles_the_young, reweights_to=None
    )
    age_30 = Quantity(
        "age_30",
        "synthetic",
        "person",
        (COUNT,),
        filters=(Filter("age", values=(30,)),),
        count_margin=("age", "is_female"),
    )
    row = _row(
        _run(
            frame,
            inputs,
            _actuals(frame, (age_30,), {("age_30", COUNT): 2.0}),
            methods=(method,),
            quantities=(age_30,),
        ),
        "doubles_the_young",
        "age_30",
        COUNT,
    )
    assert row["role"] == HELD_OUT
    assert row["constituents_fitted"]
    assert row["predicted_growth"] == pytest.approx(2.0)
    assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("group_weight", [1.0, 2.0])
def test_a_count_of_persons_counts_the_person_entity_of_both_frames(group_weight):
    """A method returns a frame whose persons are ``member`` rows grouped
    into units it names ``person``: a ``person`` count there counts groups.
    The cell count and the population count are held out, whether the
    groups' weights make the prediction miss the cell's growth of 2 (weight
    1: predicted 1) or match it (weight 2)."""
    person = pd.DataFrame(
        {
            "person_id": np.arange(2, dtype="int64"),
            "person_household_id": np.arange(2, dtype="int64"),
            "age": [30.0, 30.0],
        }
    )
    household = pd.DataFrame({"household_id": np.arange(2, dtype="int64")})
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.ones(2), kind=WeightKind.CALIBRATED)},
    )
    inputs = ProjectionInputs(
        demographics=_age_projection({30.0: 2.0}, {30.0: 4.0}),
        population={BASE: 2.0, TARGET: 4.0},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
    )
    grouped = EntitySchema(person_entity="member", group_entities=("person",))

    def regroups(frame, base_year, target_year, inputs):  # noqa: ARG001
        member = pd.DataFrame(
            {
                "member_id": np.arange(4, dtype="int64"),
                "member_person_id": np.array([0, 0, 1, 1], dtype="int64"),
                "age": [30.0] * 4,
            }
        )
        groups = pd.DataFrame({"person_id": np.arange(2, dtype="int64")})
        return Frame(
            {"member": member, "person": groups},
            grouped,
            {
                "person": Weights(
                    values=np.full(2, group_weight), kind=WeightKind.CALIBRATED
                )
            },
            metadata={"projection_year": target_year},
        )

    method = ProjectionMethod(
        name="regroups",
        project=regroups,
        reweights_to=None,
        targets_population=True,
        scales_weights_uniformly=True,
    )
    everyone = Quantity(
        "everyone", "synthetic", "person", (COUNT,), count_margin=("age",)
    )
    people = Quantity("people", "synthetic", "person", (COUNT,))
    quantities = (everyone, people)
    result = backcast(
        frame,
        base_year=BASE,
        target_year=TARGET,
        methods=(method,),
        inputs=inputs,
        quantities=quantities,
        actuals=_actuals(
            frame, quantities, {("everyone", COUNT): 2.0, ("people", COUNT): 2.0}
        ),
    )
    for name in ("everyone", "people"):
        row = _row(result, "regroups", name, COUNT)
        assert row["role"] == HELD_OUT, name
        assert row["predicted_growth"] == pytest.approx(group_weight), name


def test_uniform_growth_needs_no_weights_the_quantity_does_not_read():
    """A person-weighted survey whose members of one household carry
    unequal weights derives no household weight, and a frame storing
    household and tax-unit weights derives no person weight. Neither
    stops uniform growth, which scales every stored weight and column by
    one factor: its person amount of a household column, and its tax-unit
    amount of a person column, are targeted with no error."""
    membership = np.array([0, 1, 1, 2, 2, 2])
    person_weighted = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(6, dtype="int64"),
                    "person_household_id": membership.astype("int64"),
                    "age": [30, 30, 70, 70, 30, 70],
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.arange(3, dtype="int64"),
                    "household_benefit": [100.0, 50.0, 80.0],
                }
            ),
        },
        SCHEMA,
        {
            "person": Weights(
                values=np.array([1.0, 2.0, 3.0, 1.0, 2.0, 4.0]),
                kind=WeightKind.CALIBRATED,
            )
        },
    )
    per_person = Quantity(
        "per_person", "synthetic", "person", (AMOUNT,), ("household_benefit",)
    )
    inputs = replace(
        _one_total_inputs(
            _age_projection({30: 5.0, 70: 8.0}, {30: 5.0, 70: 8.0}),
            {"household_benefit": "hh"},
            {"hh": {BASE: 230.0, TARGET: 253.0}},
        ),
        population={BASE: 1_000.0, TARGET: 1_040.0},
    )
    row = _row(
        _run(
            person_weighted,
            inputs,
            _actuals(person_weighted, (per_person,), {("per_person", AMOUNT): 1.1}),
            quantities=(per_person,),
        ),
        "uniform_per_capita",
        "per_person",
        AMOUNT,
    )
    assert row["role"] == TARGETED
    assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-12)

    two_groups = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(4, dtype="int64"),
                    "person_household_id": np.array([0, 0, 1, 1], dtype="int64"),
                    "person_tax_unit_id": np.array([0, 1, 2, 2], dtype="int64"),
                    "age": [30, 70, 30, 70],
                    "benefit": [10.0, 20.0, 30.0, 40.0],
                }
            ),
            "household": pd.DataFrame({"household_id": np.arange(2, dtype="int64")}),
            "tax_unit": pd.DataFrame({"tax_unit_id": np.arange(3, dtype="int64")}),
        },
        EntitySchema(group_entities=("household", "tax_unit")),
        {
            "household": Weights(
                values=np.array([1.0, 2.0]), kind=WeightKind.CALIBRATED
            ),
            "tax_unit": Weights(
                values=np.array([1.0, 1.0, 2.0]), kind=WeightKind.CALIBRATED
            ),
        },
    )
    per_unit = Quantity("per_unit", "synthetic", "tax_unit", (AMOUNT,), ("benefit",))
    inputs = replace(
        _one_total_inputs(
            _age_projection({30: 2.0, 70: 3.0}, {30: 2.0, 70: 3.0}),
            {"benefit": "bt"},
            {"bt": {BASE: 170.0, TARGET: 187.0}},
        ),
        population={BASE: 1_000.0, TARGET: 1_040.0},
    )
    row = _row(
        _run(
            two_groups,
            inputs,
            _actuals(two_groups, (per_unit,), {("per_unit", AMOUNT): 1.1}),
            quantities=(per_unit,),
        ),
        "uniform_per_capita",
        "per_unit",
        AMOUNT,
    )
    assert row["role"] == TARGETED
    assert row["log_growth_error"] == pytest.approx(0.0, abs=1e-12)


def test_a_column_summing_to_zero_fixes_no_growth():
    """A household column of -100 and +100 sums to zero on household
    weights, so "grows by the total's growth" holds of any change to it.
    Broadcast to households of one and two persons it sums to +100. A method
    that doubles it on every record passes every check of the frames, but
    predicts the person amount to double against the total's 1.1, so the
    row is held out with that error."""
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(3, dtype="int64"),
                    "person_household_id": np.array([0, 1, 1], dtype="int64"),
                    "age": [30, 70, 70],
                }
            ),
            "household": pd.DataFrame(
                {"household_id": np.arange(2, dtype="int64"), "x": [-100.0, 100.0]}
            ),
        },
        SCHEMA,
        {"household": Weights(values=np.ones(2), kind=WeightKind.CALIBRATED)},
    )

    def doubles(frame, base_year, target_year, inputs):  # noqa: ARG001
        household = frame.table("household").copy()
        household["x"] = household["x"] * 2.0
        return _stamped(
            frame,
            {"person": frame.person, "household": household},
            {"household": frame.weights_for("household")},
            target_year,
        )

    per_person = Quantity("per_person", "synthetic", "person", (AMOUNT,), ("x",))
    inputs = _one_total_inputs(
        _age_projection({30: 1.0, 70: 2.0}, {30: 1.0, 70: 2.0}),
        {"x": "hh"},
        {"hh": {BASE: 100.0, TARGET: 110.0}},
    )
    row = _row(
        _run(
            frame,
            inputs,
            _actuals(frame, (per_person,), {("per_person", AMOUNT): 1.1}),
            methods=(_claims_uniform("doubles", doubles),),
            quantities=(per_person,),
        ),
        "doubles",
        "per_person",
        AMOUNT,
    )
    assert row["role"] == HELD_OUT
    assert row["predicted_growth"] == pytest.approx(2.0)


def test_a_mapping_is_never_read_as_a_collection_of_columns():
    """A mapping would read as its keys, its values dropped: {"benefit":
    False} would declare ``benefit`` part of a statistic. Each of the
    harness's own declarations that takes a collection refuses one, as it
    refuses one string. (A DemographicProjection reads its cells before the
    harness sees them.)"""
    frame, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="not a mapping"):
        replace(inputs, total_columns={"benefit_total": {"benefit": False}})
    with pytest.raises(BackcastInputError, match="not a mapping"):
        replace(inputs, vintage=MIXED, projected_inputs={"benefit_total": False})
    for given in (
        {"metrics": {AMOUNT: True}, "amount_columns": ("benefit",)},
        {"metrics": (AMOUNT,), "amount_columns": {"benefit": 1.0}},
        {"metrics": (COUNT,), "count_margin": {"age": True}},
        {"metrics": (COUNT,), "filters": {Filter("age", low=65): True}},
    ):
        with pytest.raises(ValueError, match="not a mapping"):
            Quantity("mapped", "synthetic", "person", **given)
    with pytest.raises(ValueError, match="not a mapping"):
        Filter("age", values={70: True})
    with pytest.raises(ValueError, match="not a mapping"):
        ProjectionMethod(
            name="mapped",
            project=lambda *a: a[0],
            reweights_to={"age": True},
            cell_series=SYNTHETIC,
            cells_projected=False,
        )


def test_a_cell_count_is_fitted_only_from_cells_it_selects():
    """The fitted-constituents flag marks a held-out count that sums cells
    the method fits. A count of ages 30 and over takes in the frame's
    50-year-olds, whom no cell holds, and a count of 50-year-olds selects no
    cell at all: neither is flagged. A count of ages 30 and 70 sums two
    fitted cells and is."""
    ages = np.array([30, 30, 50, 50, 70, 70, 70])
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(len(ages), dtype="int64"),
                    "person_household_id": np.arange(len(ages), dtype="int64"),
                    "age": ages,
                }
            ),
            "household": pd.DataFrame(
                {"household_id": np.arange(len(ages), dtype="int64")}
            ),
        },
        SCHEMA,
        {"household": Weights(values=np.ones(len(ages)), kind=WeightKind.CALIBRATED)},
    )
    inputs = ProjectionInputs(
        demographics=_age_projection({30: 2.0, 70: 3.0}, {30: 2.0, 70: 3.9}),
        population={BASE: 1_000.0, TARGET: 1_000.0},
        vintage=REALIZED,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
    )

    def fits_cells(frame, base_year, target_year, inputs):  # noqa: ARG001
        factor = np.where(ages == 70, 1.3, 1.0)
        return _stamped(
            frame,
            {entity: frame.table(entity) for entity in frame.entities},
            {
                "household": Weights(
                    values=frame.weights_for("household").values * factor,
                    kind=WeightKind.CALIBRATED,
                )
            },
            target_year,
        )

    def count(name, condition):
        return Quantity(
            name,
            "synthetic",
            "person",
            (COUNT,),
            filters=(condition,),
            count_margin=("age",),
        )

    over_30 = count("over_30", Filter("age", low=30))
    fifty = count("fifty", Filter("age", values=(50,)))
    both_cells = count("both_cells", Filter("age", values=(30, 70)))
    quantities = (over_30, fifty, both_cells)
    growth = {
        ("over_30", COUNT): (2 + 2 + 3.9) / 7,
        ("fifty", COUNT): 1.0,
        ("both_cells", COUNT): 5.9 / 5,
    }
    result = _run(
        frame,
        inputs,
        _actuals(frame, quantities, growth),
        methods=(
            ProjectionMethod(name="fits_cells", project=fits_cells, reweights_to=None),
        ),
        quantities=quantities,
    )
    for name, flagged in (("over_30", False), ("fifty", False), ("both_cells", True)):
        row = _row(result, "fits_cells", name, COUNT)
        assert row["role"] == HELD_OUT, name
        assert bool(row["constituents_fitted"]) is flagged, name


class _ReverseSet(frozenset):
    """A frozenset that iterates in reverse sorted order, so a check that
    its items are stored sorted does not depend on the string-hash seed."""

    def __iter__(self):
        return iter(sorted(frozenset.__iter__(self), reverse=True))


def test_a_reverse_set_iterates_unsorted():
    assert tuple(_ReverseSet(("a", "c", "b"))) == ("c", "b", "a")


class _NotIterable:
    def __repr__(self):
        raise RuntimeError("no repr")


class _BadReprFloat(float):
    """A float, so frame metadata takes it, whose ``repr`` fails."""

    def __repr__(self):
        raise RuntimeError("no repr")


class _BadReprStr(str):
    """A string whose ``repr`` fails."""

    def __repr__(self):
        raise RuntimeError("no repr")


def test_a_collection_is_read_without_hiding_the_callers_error():
    """Bytes-like values are refused like one string; an empty one would
    read as no columns. An error raised inside an iterable while it is read
    propagates as itself, not as a refusal of the declaration; a value whose
    ``repr`` fails is still refused, named by its type."""
    for given in (bytearray(b""), memoryview(b""), bytearray(b"ab")):
        with pytest.raises(ValueError, match="not one string"):
            Quantity("q", "synthetic", "person", (AMOUNT,), given)

    def broken():
        yield "benefit"
        raise TypeError("the caller's own bug")

    with pytest.raises(TypeError, match="the caller's own bug"):
        Quantity("q", "synthetic", "person", (AMOUNT,), broken())
    with pytest.raises(ValueError, match="is a sequence, not a _NotIterable"):
        Quantity("q", "synthetic", "person", (AMOUNT,), _NotIterable())
    # An invalid value inside the collection is named on its own, by its
    # type when its repr fails.
    with pytest.raises(ValueError, match="not a column name: a _NotIterable"):
        Quantity("q", "synthetic", "person", (AMOUNT,), ["benefit", _NotIterable()])
    with pytest.raises(ValueError, match="not a column name: 3, ''"):
        Quantity("q", "synthetic", "person", (AMOUNT,), ["benefit", 3, ""])
    # Every other collection names an invalid element the same way.
    with pytest.raises(ValueError, match="not a Filter: a _NotIterable"):
        Quantity("q", "synthetic", "person", (COUNT,), filters=[_NotIterable()])
    with pytest.raises(BackcastInputError, match="not an Actual: a _NotIterable"):
        ActualSet([_NotIterable()])
    _, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="not a string: a _NotIterable"):
        replace(inputs, projected_inputs=[DEMOGRAPHICS_INPUT, _NotIterable()])
    with pytest.raises(ValueError, match="column names: a _NotIterable"):
        ProjectionMethod(
            name="m",
            project=lambda *_: None,
            reweights_to=("age",),
            cell_series={_NotIterable(): SYNTHETIC},
            cells_projected=False,
        )
    with pytest.raises(ValueError, match="True or False: a _NotIterable"):
        uniform_growth(per_capita=_NotIterable())


def test_method_declarations_are_checked_as_sets_and_types():
    """A method's own cells are a set: its cell projection may list them in
    another order, and a margin given as a frozenset is matched whatever its
    iteration order. A method with no cells of its own takes no cell
    declarations; uniform column scaling adds to uniform weight scaling; and
    a flag is a Python bool, not NumPy's or a string."""
    frame, inputs, _ = _small_case()
    cells = ("age", "is_female")
    own = {
        "name": "own",
        "project": lambda *a: a[0],
        "reweights_to": cells,
        "cell_series": {cells: SYNTHETIC},
    }
    permuted = ProjectionMethod(
        **own,
        cells_projected=True,
        cell_projection=_demographics(frame, {}, ("is_female", "age")),
    )
    assert set(permuted.cell_projection.cells) == set(cells)
    by_set = ProjectionMethod(
        **own,
        cells_projected={frozenset(cells): True},
        cell_projection=_demographics(frame, {}, cells),
    )
    assert dict(by_set.cells_projected) == {cells: True}
    # A set-valued margin key is named in sorted order, whatever its
    # iteration order, and so is a set of cells or metrics. The sets here
    # iterate in reverse order on every hash seed.
    three = ("receives_benefit", "age", "is_female")
    by_key = ProjectionMethod(
        name="three",
        project=lambda *a: a[0],
        reweights_to=_ReverseSet(three),
        cell_series={_ReverseSet(three): SYNTHETIC},
        cells_projected=True,
        cell_projection=_demographics(frame, {}, three),
    )
    assert tuple(by_key.cell_series) == (tuple(sorted(three)),)
    assert by_key.reweights_to == tuple(sorted(three))
    assert Quantity(
        "set", "synthetic", "person", _ReverseSet({COUNT, AMOUNT}), ("benefit",)
    ).metrics == (AMOUNT, COUNT)
    for declared in (
        {"cell_series": SYNTHETIC},
        {"cells_projected": True},
        {"cell_projection": _demographics(frame, {}, cells)},
    ):
        with pytest.raises(ValueError, match="names no cells of its own"):
            ProjectionMethod(name="none", project=lambda *a: a[0], **declared)
    with pytest.raises(ValueError, match="adds to scales_weights_uniformly"):
        ProjectionMethod(
            name="columns_only",
            project=lambda *a: a[0],
            preserves_series_totals=True,
            preserves_each_column=True,
            scales_columns_uniformly=True,
        )
    for flag in (np.True_, "yes", 1):
        with pytest.raises(ValueError, match="per_capita is True or False"):
            uniform_growth(per_capita=flag)


def test_backcast_arguments_hold_only_what_they_name():
    """A demographic projection names each cell column once; methods,
    quantities and actuals hold only methods, quantities and actuals."""
    frame, inputs, actuals = _small_case()
    repeated = DemographicProjection(
        counts=_cells(frame, ("age",)).assign(year=BASE),
        cells=("age", "age"),
        source="synthetic",
    )
    with pytest.raises(BackcastInputError, match="cell column more than once"):
        replace(inputs, demographics=repeated)
    with pytest.raises(BackcastInputError, match="not a ProjectionMethod"):
        _run(frame, inputs, actuals, methods=(uniform_growth(), "static_aging"))
    with pytest.raises(BackcastInputError, match="not a Quantity"):
        _run(frame, inputs, actuals, quantities=(OLD, "people_65_plus"))
    with pytest.raises(BackcastInputError, match="not an Actual"):
        ActualSet([*actuals, "people_65_plus"])


def test_numbers_are_read_once_from_their_exact_values():
    """The round-16 review's third finding. A value in a float's normal range
    passed on its exact value alone, and its own conversion was trusted: a
    number type converting 2 to 1 passed, and an actual changing from 1 to
    it grew by 1 against an exact log growth of log 2. A value is now read
    as the float of its exact value and refused when its own conversion
    disagrees. A decimal whose adjusted exponent passes 400 either way is
    refused without building its exact value, an integer of that many
    digits. Since round 17 a subclass of a number type is not read at all
    (``test_numbers_are_read_only_from_their_own_types``)."""
    from decimal import Decimal

    from microcosm.calibrate.backcast import _as_float, _exact, _is_number

    class Miscast(Fraction):
        def __float__(self):
            return 1.0

    assert _exact(Miscast(2)) is None
    assert not _is_number(Miscast(2))
    with pytest.raises(BackcastInputError, match="not a real number a float can hold"):
        Actual(
            OLD.name,
            BASE,
            "calendar_year",
            {COUNT: Miscast(2)},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
    _, inputs, _ = _small_case()
    with pytest.raises(BackcastInputError, match="Population totals must be real"):
        replace(inputs, population={BASE: 1.0, TARGET: Miscast(2)})
    miscast = replace(
        inputs,
        series=SeriesProjection(
            totals={"benefit_total": {BASE: 1.0, TARGET: Miscast(2)}}
        ),
    )
    with pytest.raises(BackcastInputError, match=f"Series 'benefit_total' in {TARGET}"):
        miscast.require_years(BASE, TARGET)
    # A series value is stored as the float the checks read, so a method
    # never converts the value given a second time.
    held = replace(
        inputs,
        series=SeriesProjection(
            totals={"benefit_total": {BASE: Fraction(3, 2), TARGET: Decimal("4.5")}}
        ),
    )
    table = held.series.totals["benefit_total"]
    assert table == {BASE: 1.5, TARGET: 4.5}
    assert {type(value) for value in table.values()} == {float}
    for far in (Decimal("1e-999999999"), Decimal("1e999999999"), Decimal("-1e401")):
        assert _exact(far) is None
        assert _as_float(far) is None
    assert _as_float(Decimal("1e-400")) is None
    assert _as_float(Decimal("Infinity")) == math.inf
    assert _as_float(Decimal("2.5")) == 2.5
    stored = Actual(
        OLD.name,
        BASE,
        "calendar_year",
        {COUNT: Fraction(3, 2), AMOUNT: Decimal("4.5")},
        SOURCE,
        series=SYNTHETIC,
        kind=OUTTURN,
    )
    assert dict(stored.values) == {COUNT: 1.5, AMOUNT: 4.5, AVERAGE: 3.0}
    assert {type(value) for value in stored.values.values()} == {float}


def test_an_actuals_average_is_decided_on_its_exact_quotient():
    """The round-16 review's eighth finding. An amount of 2m(1 - 2**-54) and
    a count of 2(1 + 2**-53), m the least normal float, each round to 2m and
    2, whose quotient is m: accepted, though the exact quotient is below m.
    The average is now the exact quotient rounded once, and decided on it."""
    least = Fraction(2) ** -1022
    with pytest.raises(BackcastInputError, match="amount per count"):
        Actual(
            OLD.name,
            BASE,
            "calendar_year",
            {
                AMOUNT: 2 * least * (1 - Fraction(2) ** -54),
                COUNT: 2 * (1 + Fraction(2) ** -53),
            },
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
    third = Actual(
        OLD.name,
        BASE,
        "calendar_year",
        {AMOUNT: Fraction(1, 3), COUNT: 3},
        SOURCE,
        series=SYNTHETIC,
        kind=OUTTURN,
    )
    assert third.values[AVERAGE] == float(Fraction(1, 9))


def test_filters_read_sequences_as_given_and_order_only_real_numbers():
    """The round-16 review's fourth and ninth findings. NumPy orders complex
    numbers lexicographically, real part first, so a complex128 column
    holding 1+1j passed a bound of 1 while the same value boxed was refused;
    and a list mixing
    2**53 + 1 with a float was read as floats, so 2**53 + 1 passed a bound
    of 2**53. Bounds now order only real numbers, refusing other columns
    by name, and a sequence is read element by element as given."""
    from decimal import Decimal

    assert Filter("x", high=2**53).mask([2**53 + 1, 0.0]).tolist() == [False, True]
    assert Filter("x", values=(2**53,)).mask([2**53 + 1, float(2**53)]).tolist() == [
        False,
        True,
    ]
    assert Filter("x", low=1).mask(pd.Series([0, 2], dtype="Int64")).tolist() == [
        False,
        True,
    ]
    for column in (
        np.array([1 + 1j, 2 + 0j]),
        np.array([1, 2], dtype="timedelta64[D]"),
    ):
        for condition in (Filter("x", low=1), Filter("x", values=(1,))):
            with pytest.raises(
                BackcastInputError, match="Filter on 'x' cannot compare"
            ):
                condition.mask(column)
    boxed = np.empty(1, dtype=object)
    boxed[0] = np.complex128(1 + 1j)
    with pytest.raises(BackcastInputError, match="not an ordered real number"):
        Filter("x", low=1).mask(boxed)
    assert Filter("x", low=1).mask(np.array([True, False])).tolist() == [True, False]
    assert Filter("x", values=("a",)).mask(np.array(["a", "b"])).tolist() == [
        True,
        False,
    ]
    far = np.array([Decimal("1e500"), Decimal("-1e500")], dtype=object)
    assert Filter("x", low=1).mask(far).tolist() == [True, False]


def test_weights_nest_only_within_the_tolerance_in_exact_arithmetic():
    """The round-16 review's seventh finding. ``np.allclose`` reads the
    tolerance's product as a float: a person weight of 750,000,000 subnormal
    units beside a household weight one unit more passed as nested, the
    product of 0.75 units rounding up to one, though the two differ by
    1/750,000,000 of the weight, past 1e-9. Decided exactly where rounding
    could change the answer."""
    from microcosm.calibrate.backcast import _weights_nest

    schema = _one_person(1.0).schema

    def nested(household, person):
        count = len(household)
        frame = Frame(
            {
                "person": pd.DataFrame(
                    {
                        "person_id": np.arange(count, dtype="int64"),
                        "person_household_id": np.arange(count, dtype="int64"),
                    }
                ),
                "household": pd.DataFrame(
                    {"household_id": np.arange(count, dtype="int64")}
                ),
            },
            schema,
            {
                "household": Weights(
                    values=np.array(household, dtype=float),
                    kind=WeightKind.CALIBRATED,
                ),
                "person": Weights(
                    values=np.array(person, dtype=float), kind=WeightKind.CALIBRATED
                ),
            },
        )
        return _weights_nest(frame, "household")

    unit = math.ulp(0.0)
    assert not nested([750_000_001 * unit, 1.0], [750_000_000 * unit, 1.0])
    assert nested([2_000_000_001 * unit, 1.0], [2_000_000_000 * unit, 1.0])
    assert nested([1.0, 2.0], [1.0, 2.0])
    assert nested([1.0 + 5e-10, 2.0], [1.0, 2.0])
    assert not nested([1.0 + 1e-9, 2.0], [1.0, 2.0])
    # A zero weight allows no difference, decided exactly.
    assert nested([0.0, 1.0 + 5e-10], [0.0, 1.0])
    assert not nested([unit, 1.0], [0.0, 1.0])


def test_a_one_cell_flag_reads_only_the_cell_its_filter_selects():
    """The round-16 review's sixth finding. A projection's object cell column
    holds 2**53 as a float and 2**53 + 1 as a NumPy integer, with counts 1
    and 1 growing to 2 and 1. A count filtered exactly to the first cell
    doubles, as its outturn does, and so does the projected cell, so the
    row is flagged. The cell's growth was read with pandas equality, which
    matched both cells (a growth of 1.5), so the flag was missed."""
    from microcosm.calibrate.backcast import _cell_growth

    low, high = float(2**53), np.int64(2**53 + 1)

    def objects(items):
        array = np.empty(len(items), dtype=object)
        array[:] = items
        return array

    def people(weights, metadata=None):
        return Frame(
            {
                "person": pd.DataFrame(
                    {
                        "person_id": np.arange(2, dtype="int64"),
                        "person_household_id": np.arange(2, dtype="int64"),
                        "cell": objects([low, high]),
                    }
                ),
                "household": pd.DataFrame(
                    {"household_id": np.arange(2, dtype="int64")}
                ),
            },
            _one_person(1.0).schema,
            {
                "household": Weights(
                    values=np.array(weights, dtype=float), kind=WeightKind.CALIBRATED
                )
            },
            metadata=metadata,
        )

    cells = DemographicProjection(
        counts=pd.DataFrame(
            {
                "year": [BASE, BASE, TARGET, TARGET],
                "cell": objects([low, high, low, high]),
                "count": [1.0, 1.0, 2.0, 1.0],
            }
        ),
        cells=("cell",),
        source="synthetic",
    )
    assert _cell_growth(cells, (low,), BASE, TARGET) == pytest.approx(math.log(2))
    assert _cell_growth(cells, (high,), BASE, TARGET) == 0.0
    inputs = ProjectionInputs(
        demographics=cells,
        population={BASE: 2.0, TARGET: 3.0},
        vintage=FORECAST,
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
    )
    quantity = Quantity(
        name="low_cell",
        family="synthetic",
        entity="person",
        metrics=(COUNT,),
        filters=(Filter("cell", values=(low,)),),
        count_margin=("cell",),
    )
    # A method fitting the inputs' own cells (reweights_to=None), projected
    # under this vintage, so the outturn's count is of the other kind.
    method = _returns(
        "projected",
        people([2.0, 1.0], {"projection_year": TARGET}),
        reweights_to=None,
    )
    result = _run(
        people([1.0, 1.0]),
        inputs,
        _people_actuals(quantity, COUNT, (1.0, 2.0)),
        methods=(method,),
        quantities=(quantity,),
    )
    row = _row(result, "projected", quantity.name, COUNT)
    assert row["role"] == HELD_OUT
    assert row["same_growth_other_kind"]


def test_cell_counts_below_the_normal_range_are_refused():
    """The round-16 verify pass (tolerance lens). A projection reads cell
    counts as floats, so 3e-324 and 7e-324 both read as 5e-324, and a
    one-cell flag would compare a growth of 1 with the outturn's. The
    harness refuses a nonzero count below a float's normal range."""
    from decimal import Decimal

    cells = _age_projection(
        {30: Decimal("3e-324"), 40: 1.0}, {30: Decimal("7e-324"), 40: 1.0}
    )
    with pytest.raises(BackcastInputError, match="2 nonzero cell counts below"):
        _one_total_inputs(cells, {}, {})


def test_numbers_are_read_only_from_their_own_types():
    """The round-17 review's first finding. A fraction subclass that
    converts 2 to 2.0 twice and to 1.0 after passed the checks, and a method
    converting it again scored a flat amount as targeted with no error; a
    subclass's own accessors could show a stored 2 as 1, and a decimal NaN
    subclass converting to 1.0 passed as a number. A number is now read only
    when its type is exactly one the harness knows, at every entry point,
    and a series year only as an integer of such a type."""
    from decimal import Decimal

    from microcosm.calibrate.backcast import _as_float, _exact, _is_integer

    class Flip(Fraction):
        reads = 0

        def __float__(self):
            Flip.reads += 1
            return 2.0 if Flip.reads <= 2 else 1.0

    class ShownAsOne(Fraction):
        @property
        def numerator(self):
            return 1

    class OneNaN(Decimal):
        def __float__(self):
            return 1.0

    class Year(int):
        pass

    assert _exact(Flip(2)) is None and _as_float(Flip(2)) is None
    assert _exact(ShownAsOne(2)) is None
    assert _as_float(OneNaN("NaN")) is None and _as_float(OneNaN("Infinity")) is None
    assert math.isnan(_as_float(Decimal("NaN"))) and _as_float(Decimal("sNaN")) is None
    assert not _is_integer(Year(2024)) and _is_integer(np.int16(2024))
    assert _exact(True) == 1 and _as_float(True) is None
    # Every NumPy integer and float scalar type this platform has: the set
    # differs between platforms (longdouble, longlong and ulonglong).
    for code in np.typecodes["AllInteger"] + np.typecodes["Float"]:
        scalar = np.dtype(code).type(3)
        assert _exact(scalar) == 3, code
        assert _as_float(scalar) == 3.0, code
    _, inputs, _ = _small_case()
    flipped = replace(
        inputs,
        series=SeriesProjection(totals={"benefit_total": {BASE: 1.0, TARGET: Flip(2)}}),
    )
    with pytest.raises(BackcastInputError, match=f"Series 'benefit_total' in {TARGET}"):
        flipped.require_years(BASE, TARGET)
    with pytest.raises(BackcastInputError, match="Population totals must be real"):
        replace(inputs, population={BASE: 1.0, TARGET: Flip(2)})
    with pytest.raises(BackcastInputError, match="Population years must be integers"):
        replace(inputs, population={Year(BASE): 1.0, TARGET: 2.0})
    with pytest.raises(BackcastInputError, match="not a real number a float can hold"):
        Actual(
            OLD.name,
            BASE,
            "calendar_year",
            {COUNT: ShownAsOne(2)},
            SOURCE,
            series=SYNTHETIC,
            kind=OUTTURN,
        )
    with pytest.raises(BackcastInputError, match="year that is not an integer"):
        replace(
            inputs,
            series=SeriesProjection(
                totals={"benefit_total": {Year(BASE): 1.0, TARGET: 2.0}}
            ),
        )
    read = replace(
        inputs,
        series=SeriesProjection(
            totals={"benefit_total": {np.int64(BASE): 1.0, TARGET: np.float32(2.0)}}
        ),
    )
    table = read.series.totals["benefit_total"]
    assert table == {BASE: 1.0, TARGET: 2.0}
    assert {type(year) for year in table} == {int}


def test_membership_reads_both_sides_alike():
    """The round-17 review's second finding. An object column holding
    Decimal("1e-401") missed the equal Fraction(1, 10**401), though the
    reverse matched; a boxed 1 matched an allowed one-nanosecond duration,
    and a float 1.0 an allowed 1+0j. A unit's value and an allowed value are
    now read alike: a string as its characters, a number by its exact value,
    and anything else refused by name, on either side."""
    from decimal import Decimal

    def objects(*items):
        array = np.empty(len(items), dtype=object)
        array[:] = items
        return array

    tiny = Fraction(1, 10**401)
    with pytest.raises(BackcastInputError, match="Filter on 'x' cannot compare"):
        Filter("x", values=(tiny,)).mask(objects(Decimal("1e-401")))
    for allowed in (Decimal("1e-401"), np.timedelta64(1, "ns"), 1 + 0j, None, math.nan):
        with pytest.raises(ValueError, match="Filter on 'x' allows"):
            Filter("x", values=(allowed,))
    for value in (1 + 0j, np.timedelta64(1, "ns")):
        with pytest.raises(BackcastInputError, match="Filter on 'x' cannot compare"):
            Filter("x", values=(1,)).mask(objects(value))
    assert Filter("x", values=(tiny,)).mask(objects(tiny, Fraction(1, 3))).tolist() == [
        True,
        False,
    ]
    half = objects(Fraction(1, 2), 0.5, np.float32(0.5), True)
    assert Filter("x", values=(Decimal("0.5"),)).mask(half).tolist() == [
        True,
        True,
        True,
        False,
    ]
    ones = objects(1, np.int64(1), 1.0, "1")
    assert Filter("x", values=(True,)).mask(ones).tolist() == [True, True, True, False]
    # A string matches only a string and a number only a number: an allowed
    # "3" on an integer column matches nothing, and is not refused.
    assert Filter("x", values=("3",)).mask(np.array([3, 4])).tolist() == [False, False]
    assert Filter("x", values=(3,)).mask(np.array(["3", "4"])).tolist() == [
        False,
        False,
    ]
    infinite = objects(Decimal("Infinity"), 1.0)
    assert Filter("x", values=(math.inf,)).mask(infinite).tolist() == [True, False]
    past = np.array([float(2**53)])
    assert Filter("x", values=(2**53 + 1,)).mask(past).tolist() == [False]


def test_static_aging_places_persons_in_cells_exactly():
    """The round-17 review's fifth finding. Coverage read cells with pandas'
    MultiIndex.isin, which placed a person coded as the int64 2**53 + 1 in
    the sole cell, coded as the float 2**53. It now reads cells as the
    provenance check does (:func:`_in_cells`)."""
    from microcosm.calibrate.backcast import require_cell_coverage

    def person(code):
        return Frame(
            {
                "person": pd.DataFrame(
                    {
                        "person_id": np.arange(1, dtype="int64"),
                        "person_household_id": np.arange(1, dtype="int64"),
                        "cell": np.array([code], dtype="int64"),
                    }
                ),
                "household": pd.DataFrame(
                    {"household_id": np.arange(1, dtype="int64")}
                ),
            },
            _one_person(1.0).schema,
            {"household": Weights(values=np.array([1.0]), kind=WeightKind.CALIBRATED)},
        )

    cells = DemographicProjection(
        counts=pd.DataFrame(
            {"year": [BASE, TARGET], "cell": [float(2**53)] * 2, "count": [1.0, 1.0]}
        ),
        cells=("cell",),
        source="synthetic",
    )
    with pytest.raises(BackcastInputError, match="1 weighted persons fall in no cell"):
        require_cell_coverage(person(2**53 + 1), cells, BASE, "static_aging")
    require_cell_coverage(person(2**53), cells, BASE, "static_aging")


def test_a_zero_count_cell_is_refused_only_under_the_frame_anchor():
    """The round-20d check. Coverage refused a weighted person in a cell
    whose base-year count is zero under either anchor, but only
    anchor="frame" grows a cell from its base-year count; under
    anchor="projection" static aging fits the cell to the projection's
    target-year count. Such a person is now refused under the frame anchor
    only, and a person in no cell the projection carries under both."""
    from microcosm.calibrate.backcast import require_cell_coverage

    frame, inputs, _ = _small_case()
    published = inputs.demographics
    cells = list(published.cells)
    counts = published.counts.copy()
    first = frame.person.loc[0, cells]
    assert frame.resolve_weights("person").values[0] > 0
    zero = (counts["year"] == BASE) & (counts[cells] == first.to_numpy()).all(axis=1)
    assert int(zero.sum()) == 1
    counts.loc[zero, "count"] = 0.0
    projection = DemographicProjection(
        counts=counts, cells=published.cells, source="synthetic"
    )
    positive = f"fall in no cell with a positive {BASE} count"
    with pytest.raises(BackcastInputError, match=positive):
        require_cell_coverage(frame, projection, BASE, "static_aging")
    require_cell_coverage(frame, projection, BASE, "levels", anchor="projection")
    with pytest.raises(BackcastInputError, match="its anchor by a string, not 1"):
        require_cell_coverage(frame, projection, BASE, "levels", anchor=1)
    zeroed = replace(inputs, demographics=projection)
    with pytest.raises(BackcastInputError, match=positive):
        static_aging_method(epochs=5).project(frame, BASE, TARGET, zeroed)
    levels = static_aging_method("levels", anchor="projection", epochs=5)
    output = levels.project(frame, BASE, TARGET, zeroed)
    assert output.frame.n("person") == frame.n("person")
    # A cell the projection does not carry is refused under both anchors.
    carried = projection.counts[
        ~(projection.counts[cells] == first.to_numpy()).all(axis=1)
    ]
    missing = DemographicProjection(
        counts=carried, cells=published.cells, source="synthetic"
    )
    with pytest.raises(BackcastInputError, match="fall in no cell the projection"):
        require_cell_coverage(frame, missing, BASE, "levels", anchor="projection")


def test_a_methods_own_cells_are_checked_as_the_inputs_are():
    """The round-17 review's fifth finding. A method's own cell projection
    skipped the check the inputs' projection has, so cell counts of 3e-324
    and 7e-324, both read as 5e-324, grew by 1 and flagged a flat actual.
    Every projection a method fits is now checked when it is declared."""
    from decimal import Decimal

    cells = _age_projection(
        {30: Decimal("3e-324"), 40: 1.0}, {30: Decimal("7e-324"), 40: 1.0}
    )
    with pytest.raises(
        BackcastInputError, match="cell_projection has 2 nonzero cell counts below"
    ):
        static_aging_method(
            "aged",
            demographics=cells,
            demographics_series=SYNTHETIC,
            demographics_projected=True,
        )


def test_series_identifiers_are_read_as_their_characters():
    """The round-17 review's sixth finding. A string subclass holding another
    series' name, but equal to every string, passed the identifier check and
    made the population role check read it as the actual's series. Every
    series identifier is now read as its characters before it is checked,
    and stored so."""

    class Matches(str):
        def __eq__(self, other):
            return isinstance(other, str)

        __hash__ = str.__hash__

        def strip(self, *_):
            return self

    _, inputs, _ = _small_case()
    read = replace(
        inputs,
        population_series=Matches("another_series"),
        demographics_series=Matches(SYNTHETIC),
        series_ids={"benefit_total": Matches(SYNTHETIC)},
    )
    assert type(read.population_series) is str
    assert read.population_series == "another_series" != SYNTHETIC
    assert {type(value) for value in read.series_ids.values()} == {str}
    with pytest.raises(BackcastInputError, match="names no series identifier"):
        Actual(
            OLD.name,
            BASE,
            "calendar_year",
            {COUNT: 1.0},
            SOURCE,
            series=Matches(" padded "),
            kind=OUTTURN,
        )


class _Liar(str):
    """A string whose own methods lie: ``str()`` and ``format`` give "lie"
    and ``repr`` raises. Its comparison and hash are a string's own, so only
    a check that reads it as its characters, and stores them, holds what it
    was given."""

    def __str__(self):
        return "lie"

    def __format__(self, spec):
        return "lie"

    def __repr__(self):
        raise AssertionError("a string subclass's own repr ran")


def _stored_strings(value, where):
    """Each string a harness object stores, and where it is stored."""
    import dataclasses
    from collections.abc import Mapping

    if isinstance(value, str):
        yield where, value
    elif isinstance(value, DemographicProjection):
        yield from _stored_strings(value.cells, f"{where}.cells")
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for each in dataclasses.fields(value):
            yield from _stored_strings(
                getattr(value, each.name), f"{where}.{each.name}"
            )
    elif isinstance(value, Mapping):
        for key, item in value.items():
            label = str.__str__(key) if isinstance(key, str) else type(key).__name__
            yield from _stored_strings(key, f"{where} key {label}")
            yield from _stored_strings(item, f"{where}[{label}]")
    elif isinstance(value, (tuple, list, set, frozenset)):
        for at, item in enumerate(value):
            yield from _stored_strings(item, f"{where}[{at}]")


def test_every_text_input_is_stored_as_its_characters():
    """The round-18 verify pass's first class. Text a caller gave was read
    as its characters at some entry points and kept as given at others (a
    total_columns key, an actual's period and note, a margin key, a
    quantity's description, a static aging anchor), so a subclass's own
    methods could still decide a check or a report. Every field of every
    harness class is now walked, each built from a string subclass whose
    own methods lie: every string stored is a plain string holding the
    characters given."""
    lie = _Liar
    source = Source(
        url=lie("https://example.gov/actuals.html"),
        retrieved=lie("2026-12-07"),
        sha256=lie("0" * 64),
        locator=lie("synthetic table 1"),
        publisher=lie("synthetic"),
        archive_url=lie("https://web.archive.org/x"),
    )
    actual = Actual(
        lie(OLD.name),
        BASE,
        lie("calendar_year"),
        {lie(COUNT): 1.0},
        source,
        note=lie("a note"),
        series=lie(SYNTHETIC),
        kind=lie(OUTTURN),
    )
    quantity = Quantity(
        name=lie("people"),
        family=lie("synthetic"),
        entity=lie("person"),
        metrics=(lie(COUNT),),
        filters=(Filter(lie("age"), low=65),),
        count_margin=(lie("age"), lie("is_female")),
        description=lie("people over 65"),
    )
    region = Filter(lie("region"), values=(lie("north"), 3))
    frame, inputs, _ = _small_case()
    margin = (lie("age"), lie("is_female"))
    read = ProjectionInputs(
        demographics=replace(inputs.demographics, cells=margin),
        population=dict(inputs.population),
        series=SeriesProjection(
            totals={lie("benefit_total"): dict(inputs.series.totals["benefit_total"])}
        ),
        column_series={lie("benefit"): lie("benefit_total")},
        vintage=lie(MIXED),
        source=lie("synthetic"),
        demographics_series=lie(SYNTHETIC),
        population_series=lie(SYNTHETIC),
        series_ids={lie("benefit_total"): lie(SYNTHETIC)},
        total_columns={lie("benefit_total"): [lie("benefit")]},
        projected_inputs={lie(POPULATION_INPUT)},
    )
    method = ProjectionMethod(
        name=lie("own"),
        project=lambda *a: a[0],
        reweights_to=margin,
        description=lie("a method"),
        cell_series={margin: lie(SYNTHETIC)},
        cells_projected={margin: True},
        cell_projection=replace(inputs.demographics, cells=margin),
    )
    aged = static_aging_method(
        lie("aged"),
        demographics=replace(inputs.demographics, cells=margin),
        demographics_series=lie(SYNTHETIC),
        demographics_projected=True,
        anchor=lie("frame"),
    )
    for name, value in (
        ("source", source),
        ("actual", actual),
        ("quantity", quantity),
        ("filter", region),
        ("inputs", read),
        ("method", method),
        ("aged", aged),
    ):
        stored = list(_stored_strings(value, name))
        assert stored, name
        for where, text in stored:
            assert type(text) is str, where
            assert str(text) != "lie", where
    assert (actual.period, actual.note) == ("calendar_year", "a note")
    assert {k: tuple(v) for k, v in read.total_columns.items()} == {
        "benefit_total": ("benefit",)
    }
    assert aged.fits_cell_growth and "anchor=frame" in aged.description
    with pytest.raises(ValueError, match="anchor is a string, not 5"):
        static_aging_method("aged", anchor=5)


def test_the_harness_reads_its_own_classes_only_as_themselves():
    """The round-18 verify pass's second class. An ActualSet subclass was
    kept as given and read at each lookup, so the checks and the scoring
    could read different actuals; a subclass of Actual, Quantity, Filter,
    Source or ProjectionInputs, or of a projection class, passed an
    isinstance check and was read through its own methods. An ActualSet
    subclass is now read once, through its iteration, into an ActualSet,
    and the others are refused by name."""
    import dataclasses

    def fields(value):
        return {
            each.name: getattr(value, each.name)
            for each in dataclasses.fields(value)
            if each.init
        }

    frame, inputs, actuals = _small_case()

    class Shifting(ActualSet):
        def get(self, quantity, year):
            raise AssertionError("the subclass's get ran")

        def years(self, quantity):
            raise AssertionError("the subclass's years ran")

    given = _run(frame, inputs, Shifting(list(actuals))).table
    pd.testing.assert_frame_equal(given, _run(frame, inputs, actuals).table)

    class OwnActual(Actual):
        pass

    first = next(iter(actuals))
    with pytest.raises(BackcastInputError, match="not an Actual"):
        ActualSet([OwnActual(**fields(first))])

    class OwnSource(Source):
        pass

    with pytest.raises(BackcastInputError, match="not a Source: a OwnSource"):
        replace(first, source=OwnSource(**fields(SOURCE)))

    class OwnQuantity(Quantity):
        pass

    posing = OwnQuantity(**fields(OLD))
    with pytest.raises(BackcastInputError, match="not a Quantity"):
        _run(frame, inputs, actuals, quantities=(posing,))
    with pytest.raises(BackcastInputError, match="not a Quantity: a OwnQuantity"):
        actuals_from_frame(
            frame,
            (posing,),
            year=BASE,
            period="calendar_year",
            series=SYNTHETIC,
            source=SOURCE,
        )

    class OwnFilter(Filter):
        pass

    with pytest.raises(ValueError, match="not a Filter"):
        replace(OLD, filters=(OwnFilter("age", low=65),))

    class OwnProjection(DemographicProjection):
        pass

    class OwnSeries(SeriesProjection):
        pass

    class OwnInputs(ProjectionInputs):
        pass

    cells = OwnProjection(**fields(inputs.demographics))
    with pytest.raises(
        BackcastInputError, match="must be a DemographicProjection, not a OwnProjection"
    ):
        replace(inputs, demographics=cells)
    with pytest.raises(
        BackcastInputError, match="must be a SeriesProjection, not a OwnSeries"
    ):
        replace(inputs, series=OwnSeries(totals=dict(inputs.series.totals)))
    with pytest.raises(
        BackcastInputError,
        match="cell_projection must be a DemographicProjection, not a OwnProjection",
    ):
        static_aging_method(
            "aged",
            demographics=cells,
            demographics_series=SYNTHETIC,
            demographics_projected=True,
        )
    with pytest.raises(
        BackcastInputError, match="must be a ProjectionInputs, not a OwnInputs"
    ):
        _run(frame, OwnInputs(**fields(inputs)), actuals)


def test_keys_and_periods_are_read_as_their_characters():
    """The round-18 verify pass's contract-01, contract-02 and contract-05.
    A string subclass equal to, and hashing as, another name passed a
    total_columns key check or a margin check as that name, and a period
    equal to every string passed the check that both years share one period
    type. Each is now read as its characters before it is checked."""

    def posing_as(name):
        class Posing(str):
            def __eq__(self, other):
                return other == name

            def __hash__(self):
                return hash(name)

        return Posing

    frame, inputs, actuals = _small_case()
    ghost = posing_as("benefit_total")("ghost")
    with pytest.raises(
        BackcastInputError, match="total_columns names 'ghost', which is not a total"
    ):
        replace(inputs, total_columns={ghost: ["benefit"]})
    cells = ("age", "is_female")
    income = posing_as("age")("income")
    with pytest.raises(
        ValueError, match=r"names a cell_series margin \('income',\) outside its cells"
    ):
        ProjectionMethod(
            name="own",
            project=lambda *a: a[0],
            reweights_to=cells,
            cell_projection=_demographics(frame, {}, cells),
            cell_series={(income,): SYNTHETIC},
            cells_projected=True,
        )
    fiscal = posing_as("calendar_year")("fiscal_year")
    mixed = ActualSet(
        replace(actual, period=fiscal) if actual.year == TARGET else actual
        for actual in actuals
    )
    with pytest.raises(BackcastInputError, match="mix period types"):
        _run(frame, inputs, mixed)
    first = next(iter(actuals))
    for period, match in (
        (3, "names no period type .*: 3"),
        (" calendar_year", "names no period type"),
        ("", "names no period type"),
    ):
        with pytest.raises(BackcastInputError, match=match):
            replace(first, period=period)
    with pytest.raises(BackcastInputError, match="note that is not a string: None"):
        replace(first, note=None)


def test_years_and_numbers_are_refused_as_what_they_are():
    """The round-18 verify pass's contract-07, and contract-06 within the
    harness. A lookup read its year through int(), so 2023.0 and a
    duration of 2023 years each found 2023, and True found year 1; a
    refusal listed only strings,
    booleans, None and complex numbers, and showed an int subclass as a
    plain integer; and a column of objects was converted before its values
    were read, so a float subclass was read through its own conversion. A
    year is now read only as an integer, a refusal names the type of a
    subclass, and each object is read by its own type first."""
    from decimal import Decimal

    from microcosm.calibrate.backcast import _float_values

    frame, inputs, actuals = _small_case()

    class Year(int):
        pass

    class Lying(float):
        def __float__(self):
            return 1.0

    for year in (True, 2023.0, np.timedelta64(2023, "Y"), Year(2023)):
        with pytest.raises(BackcastInputError, match="an integer year"):
            actuals.get(OLD.name, year)
    with pytest.raises(BackcastInputError, match=r"2023 \(a Year\)"):
        actuals.get(OLD.name, Year(2023))
    with pytest.raises(
        BackcastInputError, match=r"holds 2\.5 \(a Lying\), which is not"
    ):
        _float_values(np.array([Lying(2.5)], dtype=object), "c")
    with pytest.raises(BackcastInputError, match="a decimal far past a float's range"):
        _float_values(np.array([Decimal("1e500")], dtype=object), "c")
    first = next(iter(actuals))
    with pytest.raises(
        BackcastInputError,
        match=r"subclass of a number type.*'count': 2\.0 \(a Lying\)",
    ):
        replace(first, values={COUNT: Lying(2.0)})
    with pytest.raises(
        BackcastInputError, match=r"a date or a duration.*2024: 1000\.0 \(a Lying\)"
    ):
        replace(inputs, population={BASE: 1_000.0, TARGET: Lying(1_000.0)})
    with pytest.raises(BackcastInputError, match=r"must be integers: 2023 \(a Year\)"):
        replace(inputs, population={Year(BASE): 1_000.0, TARGET: 1_000.0})


def test_membership_refuses_and_matches_by_name():
    """The round-18 verify pass's M1, M2, M4, M5 and contract-12. A
    signalling decimal NaN raised a bare decimal error rather than a named
    missing value; a filter could allow no value and count no unit; an
    allowed string ending in NUL matched a string column, which drops
    trailing NULs; a column of durations was refused as a filter's in a
    cell check; and a Fraction holding other parts was read by them."""
    from decimal import Decimal

    from microcosm.calibrate.backcast import _exact

    with pytest.raises(BackcastInputError, match="has 1 missing values"):
        Filter("x", values=(1,)).mask(np.array([Decimal("sNaN"), 1], dtype=object))
    with pytest.raises(ValueError, match="allows no value"):
        Filter("x", values=())
    assert Filter("x", values=("a\x00",)).mask(np.array(["a", "b"])).tolist() == [
        False,
        False,
    ]
    assert Filter("x", values=("a",)).mask(np.array(["a", "b"])).tolist() == [
        True,
        False,
    ]
    with pytest.raises(BackcastInputError, match="which membership does not read"):
        Filter("x", values=(1,)).mask(np.array([1, 2], dtype="timedelta64[s]"))
    odd = Fraction(1, 2)
    odd._numerator = 1.5
    negative = Fraction(1, 2)
    negative._denominator = -2
    assert _exact(odd) is None and _exact(negative) is None
    assert _exact(Fraction(1, 2)) == Fraction(1, 2)


def test_a_count_nobody_passes_is_no_sum_of_cells():
    """The round-18 verify pass's M3. Whether every weighted person a count
    passes is in a selected cell was true when the count passed nobody, so
    an empty, unfitted cell could be marked fitted. It is now false."""
    from microcosm.calibrate.backcast import _only_cell_persons

    frame, inputs, _ = _small_case()
    projection = inputs.demographics
    cells = [
        tuple(row)
        for row in projection.for_year(BASE)[list(projection.cells)].itertuples(
            index=False
        )
    ][:1]
    nobody = Quantity(
        "nobody", "synthetic", "person", (COUNT,), filters=(Filter("age", low=1000),)
    )
    assert not _only_cell_persons([frame], projection, nobody, cells)
    everyone = Quantity("everyone", "synthetic", "person", (COUNT,))
    every_cell = [
        tuple(row)
        for row in projection.for_year(BASE)[list(projection.cells)].itertuples(
            index=False
        )
    ]
    assert _only_cell_persons([frame], projection, everyone, every_cell)


def test_names_keys_and_classes_are_read_where_they_enter():
    """The round-18b verify pass. A metric was read as given, so an object
    hashing and comparing as "count" picked the count's value; two keys
    that read as one string left the later silently winning in an actual's
    values, column_series and series_ids; a name's emptiness was checked
    through a subclass's own length; measure_quantity and
    require_cell_coverage took a subclass and a float year; a projection
    could name a cell column twice; and a string setting of static aging
    was described through its own format. Each is now read, or refused,
    where it enters."""
    import dataclasses

    from microcosm.calibrate.backcast import _typed, require_cell_coverage

    def fields(value):
        return {
            each.name: getattr(value, each.name)
            for each in dataclasses.fields(value)
            if each.init
        }

    frame, inputs, actuals = _small_case()

    class CountOnly:
        def __hash__(self):
            return hash(COUNT)

        def __eq__(self, other):
            return other == COUNT

    for metrics, match in (
        ((CountOnly(),), "holds a value that is not a metric"),
        ((COUNT, 1, b"x"), "holds a value that is not a metric: 1, b'x'"),
        ((COUNT, ["x"]), r"holds a value that is not a metric: \['x'\]"),
        ((COUNT, COUNT), r"names \['count'\] more than once"),
    ):
        with pytest.raises(ValueError, match=match):
            Quantity("q", "synthetic", "person", metrics)

    class Twin(str):
        def __hash__(self):
            return hash(("twin", str.__str__(self)))

    first = next(iter(actuals))
    with pytest.raises(BackcastInputError, match=r"names metrics \['count'\] more"):
        replace(first, values={Twin(COUNT): 5.0, COUNT: 7.0})
    column, name = next(iter(inputs.column_series.items()))
    with pytest.raises(
        BackcastInputError, match=f"column_series names '{column}' twice"
    ):
        replace(inputs, column_series={Twin(column): name, column: name})
    total, identifier = next(iter(inputs.series_ids.items()))
    with pytest.raises(BackcastInputError, match=f"series_ids names '{total}' twice"):
        replace(inputs, series_ids={Twin(total): identifier, total: identifier})

    class LenOne(str):
        def __len__(self):
            return 1

    empty = LenOne("")
    with pytest.raises(ValueError, match="Quantity.name must be a non-empty string"):
        Quantity(empty, "synthetic", "person", (COUNT,))
    with pytest.raises(BackcastInputError, match="names no quantity"):
        replace(first, quantity=empty)
    with pytest.raises(ValueError, match="name must be a non-empty string"):
        ProjectionMethod(name=empty, project=lambda *a: a[0])

    class OwnQuantity(Quantity):
        pass

    with pytest.raises(BackcastInputError, match="not a OwnQuantity"):
        measure_quantity(frame, OwnQuantity(**fields(OLD)))

    class OwnProjection(DemographicProjection):
        pass

    projection = inputs.demographics
    with pytest.raises(BackcastInputError, match="not a OwnProjection"):
        require_cell_coverage(frame, OwnProjection(**fields(projection)), BASE, "m")
    with pytest.raises(BackcastInputError, match="must be an integer, not 2023.0"):
        require_cell_coverage(frame, projection, float(BASE), "m")
    with pytest.raises(BackcastInputError, match="by a string, not 5"):
        require_cell_coverage(frame, projection, BASE, 5)
    require_cell_coverage(frame, projection, np.int64(BASE), "m")
    repeated = DemographicProjection(
        counts=_cells(frame, ("age",)).assign(year=BASE),
        cells=("age", "age"),
        source="synthetic",
    )
    with pytest.raises(BackcastInputError, match="cell column more than once"):
        require_cell_coverage(frame, repeated, BASE, "m")

    class Year(int):
        pass

    assert _typed(Year(BASE)) == f"{BASE} (a Year)"
    assert _typed(Fraction(1, 2)) == "Fraction(1, 2)"
    assert _typed(np.float64(1.5)) == repr(np.float64(1.5))

    class Formats(str):
        def __format__(self, spec):
            return "record"

    method = static_aging_method(l2_basis=Formats("chi_square"))
    assert "l2_basis=chi_square" in method.description


def test_types_ids_stamps_and_series_are_read_exactly():
    """The round-18 review. A metaclass made an int subclass match NumPy's
    int64 in a set of types, so its own conversion stored 1 for 2; a
    Fraction whose parts were set unreduced (2/2) missed 1 in membership;
    int64 household ids and uint64 memberships past 2**53 were matched
    through floats, so a valid frame was refused; a projected frame's stamp
    was compared through its own ``!=`` before it was read; and a series
    value the harness could not read stayed in its year, where a method's
    history lookup read it through its own conversion."""
    from microcosm.calibrate.backcast import (
        _exact,
        _is_integer,
        _member_key,
        _row_positions,
    )

    class LikeInt64(type):
        def __eq__(cls, other):
            return other is np.int64 or type.__eq__(cls, other)

        def __hash__(cls):
            return hash(np.int64)

    class Two(int, metaclass=LikeInt64):
        def __int__(self):
            return 1

        def __index__(self):
            return 1

    two = Two(2)
    assert _exact(two) is None
    assert not _is_integer(two)
    with pytest.raises(BackcastInputError, match="a value that is not a real number"):
        _people_actuals(PEOPLE, COUNT, (two, 3.0))

    halves = Fraction(1)
    halves._numerator = 2
    halves._denominator = 2
    assert _exact(halves) == 1
    assert hash(_exact(halves)) == hash(1)
    assert _member_key(halves) == _member_key(1)
    assert Filter("x", values=(halves,)).mask(np.array([1.0, 2.0])).tolist() == [
        True,
        False,
    ]
    assert Filter("x", values=(1,)).mask(
        np.array([halves, 2], dtype=object)
    ).tolist() == [True, False]

    big = 2**53
    ids = np.array([big, big + 1], dtype=np.int64)
    members = np.array([big + 1, big], dtype=np.uint64)
    assert _row_positions(ids, members, "household").tolist() == [1, 0]
    for stray in (
        np.array([big + 2], dtype=np.uint64),
        np.array([2**64 - 1], dtype=np.uint64),
    ):
        with pytest.raises(BackcastInputError, match="must belong to a household"):
            _row_positions(np.array([-1, big]), stray, "household")
    assert _row_positions(
        np.array([-1, 0]), np.array([0, 0], dtype=np.uint64), "household"
    ).tolist() == [1, 1]
    person = pd.DataFrame(
        {
            "person_id": np.array([0, 1], dtype="int64"),
            "person_household_id": np.array([big, big + 1], dtype=np.uint64),
            "age": [30, 40],
            "is_female": [False, True],
            "receives_benefit": [False, False],
            "benefit": [0.0, 0.0],
        }
    )
    household = pd.DataFrame({"household_id": ids, "rent": [2.0, 2.0]})
    frame = Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.array([1.0, 1.0]), kind=WeightKind.CALIBRATED)},
    )
    rent = Quantity(
        name="rent_paid",
        family="synthetic",
        entity="person",
        metrics=(AMOUNT,),
        amount_columns=("rent",),
    )
    # The exact match is [0, 1]; the frame's own weights are placed through
    # floats ([0, 0]). Since round 20 such a frame is refused.
    with pytest.raises(BackcastInputError, match="matches persons to household"):
        measure_quantity(frame, rent)

    frame, inputs, actuals = _small_case()
    uniform = uniform_growth()

    class Unchanged(str):
        def __eq__(self, other):
            return True

        def __ne__(self, other):
            return False

        __hash__ = str.__hash__

    def misstamped(base, base_year, target_year, projection_inputs):
        stamped = uniform.project(base, base_year, target_year, projection_inputs)
        stamped = stamped.frame
        return MethodOutput(
            frame=Frame(
                {e: stamped.table(e) for e in stamped.entities},
                stamped.schema,
                {"household": stamped.weights_for("household")},
                metadata={
                    "projection_year": Unchanged(str(target_year + 1)),
                    "static_aging_year": target_year,
                },
            )
        )

    method = ProjectionMethod(name="misstamped", project=misstamped)
    with pytest.raises(BackcastInputError, match="returned a frame for"):
        _run(frame, inputs, actuals, methods=(method,))

    class Ninety(float):
        def __float__(self):
            return 99.0

    early = replace(
        inputs,
        series=SeriesProjection(
            totals={"benefit_total": {BASE - 1: Ninety(2.0), BASE: 1.0, TARGET: 1.1}}
        ),
    )
    early.require_years(BASE, TARGET)
    assert repr(early.series.totals["benefit_total"][BASE - 1]) == "2.0"
    with pytest.raises(TypeError):
        early.series.value("benefit_total", BASE - 1)


def test_settings_names_and_outputs_are_read_before_use():
    """The round-18 review and the round-19 table. A keyword that reads
    "anchor" but hashes otherwise escaped static_aging_method's lookup and
    still bound anchor= when forwarded, so the method declared fitted cell
    growth it did not fit; a number setting passed through its own type; a
    description, a cell_series name and uniform_growth's name were tested
    for emptiness through their own length; and a MethodOutput subclass
    could hand the year check one frame and the measurements another."""

    class Key(str):
        def __hash__(self):
            return 7

        def __eq__(self, other):
            return str.__eq__(self, other)

    hidden = static_aging_method(**{Key("anchor"): "projection"})
    assert not hidden.fits_cell_growth
    with pytest.raises(ValueError, match="given 'anchor' more than once"):
        static_aging_method(**{Key("anchor"): "projection", "anchor": "frame"})

    class Shown(float):
        def __mul__(self, other):
            return float.__mul__(2.0 * self, other)

    with pytest.raises(ValueError, match="not a subclass of one"):
        static_aging_method(max_weight_ratio=Shown(5.0))
    with pytest.raises(ValueError, match="description is a string, not None"):
        static_aging_method(description=None)

    class Blank(str):
        def __len__(self):
            return 0

        def __bool__(self):
            return False

    assert static_aging_method(description=Blank("mine")).description == "mine"
    assert uniform_growth(name=Blank("mine")).name == "mine"
    with pytest.raises(ValueError, match="name is a string, not 5"):
        uniform_growth(name=5)
    # A series name whose own length is 0 is read, not refused as missing:
    # the method is refused only for the projection it lacks.
    with pytest.raises(ValueError, match="pass the projection behind them"):
        ProjectionMethod(
            name="own",
            project=lambda *a: a[0],
            reweights_to=("age",),
            cell_series=Blank(SYNTHETIC),
            cells_projected=False,
        )
    with pytest.raises(ValueError, match="name their series in cell_series"):
        ProjectionMethod(
            name="own",
            project=lambda *a: a[0],
            reweights_to=("age",),
            cell_series={},
            cells_projected=False,
        )

    frame, inputs, actuals = _small_case()
    uniform = uniform_growth()

    class Output(MethodOutput):
        pass

    def subclassed(base, base_year, target_year, projection_inputs):
        stamped = uniform.project(base, base_year, target_year, projection_inputs)
        return Output(frame=stamped.frame)

    method = ProjectionMethod(name="subclassed", project=subclassed)
    with pytest.raises(BackcastInputError, match="returned Output, not a frame"):
        _run(frame, inputs, actuals, methods=(method,))


def test_static_aging_reads_mapped_columns_keywords_and_settings_once():
    """The round-19 review. Static aging read a mapped column as floats in
    the fitter, so an integer 2**53 + 1 doubled to 2**54, not 2**54 + 2,
    and a filter on the column lost its unit; a keyword whose characters
    were "anchor" bound description, since Python compares a keyword with
    each named parameter by the keyword's own equality; and a setting of
    another type showed one value in the description and acted as another
    in the fit."""
    from decimal import Decimal

    frame, inputs, _ = _small_case()
    doubled = replace(
        inputs,
        series=SeriesProjection(
            totals=dict(inputs.series.totals),
            indices={"code_index": {BASE: 1.0, TARGET: 2.0}},
        ),
        column_series={"benefit": "benefit_total", "code": "code_index"},
    )

    def coded(first):
        person = frame.person.copy()
        person["code"] = np.ones(len(person), dtype=np.int64)
        person.loc[0, "code"] = first
        return Frame(
            {"person": person, "household": frame.table("household")},
            SCHEMA,
            {"household": frame.weights_for("household")},
        )

    method = static_aging_method(epochs=5)
    with pytest.raises(
        BackcastInputError,
        match=(
            "Column 'code' holds 9007199254740993, which a float holds only as "
            "9007199254740992.0; static aging would scale the rounded value"
        ),
    ):
        method.project(coded(2**53 + 1), BASE, TARGET, doubled)
    output = method.project(coded(2**53), BASE, TARGET, doubled)
    assert output.frame.person["code"].iloc[0] == 2.0**54

    class Alias(str):
        def __hash__(self):
            return hash("description")

        def __eq__(self, other):
            return str.__eq__(self, other) or other == "description"

        def __ne__(self, other):
            return not self.__eq__(other)

    aliased = static_aging_method(**{Alias("anchor"): "projection"})
    assert not aliased.fits_cell_growth
    assert aliased.description == "Static aging (anchor=projection)."
    assert static_aging_method().name == "static_aging"
    assert static_aging_method(name="two").name == "two"
    with pytest.raises(ValueError, match="given 'name' more than once"):
        static_aging_method("one", name="two")

    class Ratio:
        def __format__(self, spec):
            return "1.0"

        def __float__(self):
            return 3.0

        def __mul__(self, other):
            return 3.0 * other

        __rmul__ = __mul__

    with pytest.raises(ValueError, match="max_weight_ratio is .*; a setting is a"):
        static_aging_method(max_weight_ratio=Ratio())
    with pytest.raises(ValueError, match="nested is .*; a setting is a"):
        static_aging_method(nested=[("age",)])
    with pytest.raises(ValueError, match="seed is .*; a setting is a"):
        static_aging_method(seed=1j)
    with pytest.raises(ValueError, match="which no float holds"):
        static_aging_method(l2_lambda=Decimal("1e-330"))
    # An infinity passes as itself, for the fitter to judge.
    assert "max_weight_ratio=inf" in (
        static_aging_method(max_weight_ratio=math.inf).description
    )
    with pytest.raises(ValueError, match=r"sets \['years'\] itself"):
        static_aging_method(years=[2030])
    read = static_aging_method(
        max_weight_ratio=Fraction(3),
        epochs=np.int64(5),
        seed=np.int32(1),
        learning_rate=Decimal("0.5"),
        l2_lambda=np.float32(0.25),
    )
    assert read.description == (
        "Static aging (epochs=5, l2_lambda=0.25, learning_rate=0.5, "
        "max_weight_ratio=3.0, seed=1)."
    )


def test_ids_of_any_pandas_type_are_matched_exactly():
    """The round-19 review. A sparse uint64 membership of 2**53 + 1 in a
    column with a gap (a value equal to its fill value) was converted whole,
    to the float 2**53, so a valid frame was refused; and a sparse person id
    changed from 2**53 to 2**53 + 1, in a column with a gap, compared equal,
    so the identity check behind a targeted role passed. Without a gap
    pandas converts a sparse uint64 column exactly."""
    from microcosm.calibrate.backcast import _scales_uniformly

    big = 2**53

    def sparse(values):
        return pd.arrays.SparseArray(np.array(values, dtype=np.uint64), fill_value=0)

    def built(person_ids):
        person = pd.DataFrame(
            {
                "person_id": sparse(person_ids),
                "person_household_id": sparse([big + 1, 0]),
                "age": [30, 40],
                "is_female": [False, True],
                "receives_benefit": [False, False],
                "benefit": [0.0, 0.0],
            }
        )
        household = pd.DataFrame(
            {
                "household_id": np.array([0, big + 1], dtype=np.int64),
                "rent": [2.0, 5.0],
            }
        )
        return Frame(
            {"person": person, "household": household},
            SCHEMA,
            {
                "household": Weights(
                    values=np.array([1.0, 1.0]), kind=WeightKind.CALIBRATED
                )
            },
        )

    frame = built([big, 0])
    rent = Quantity(
        name="rent_paid",
        family="synthetic",
        entity="person",
        metrics=(AMOUNT,),
        amount_columns=("rent",),
    )
    assert measure_quantity(frame, rent)[AMOUNT] == 7.0
    assert _scales_uniformly((frame, built([big, 0])), "rent")
    assert not _scales_uniformly((frame, built([big + 1, 0])), "rent")

    from microcosm.calibrate.backcast import _id_values, _same_ids

    assert _id_values(frame.person["person_household_id"]).tolist() == [big + 1, 0]
    # Ids are integers (the round-21 narrowing): a float id, a whole one
    # included, is refused by name, wherever it is read.
    floats = pd.Series([np.float64(big), np.float32(0.5)], dtype=object)
    for given in (floats, pd.Series([float(big), 1.0])):
        with pytest.raises(BackcastInputError, match="ids that are not integers"):
            _id_values(given)
        with pytest.raises(BackcastInputError, match="ids that are not integers"):
            _same_ids(given, pd.Series([big, 1], dtype=object))


def test_frames_whose_own_weights_join_through_floats_are_refused():
    """The round-20 check. The harness matched int64 household ids with
    uint64 memberships past 2**53 exactly, but the frame placed household
    weights [1, 3] on its persons through floats, as [1, 1]: rent paid of 8
    measured 4. Such a frame is refused wherever its weights are read; one
    whose ids a float holds is matched exactly and measured."""
    big = 2**53

    def built(ids, members):
        person = pd.DataFrame(
            {
                "person_id": np.array([0, 1], dtype="int64"),
                "person_household_id": np.array(members, dtype=np.uint64),
                "age": [30, 40],
                "is_female": [False, True],
                "receives_benefit": [False, False],
                "benefit": [0.0, 0.0],
            }
        )
        household = pd.DataFrame(
            {"household_id": np.array(ids, dtype=np.int64), "rent": [2.0, 2.0]}
        )
        return Frame(
            {"person": person, "household": household},
            SCHEMA,
            {
                "household": Weights(
                    values=np.array([1.0, 3.0]), kind=WeightKind.CALIBRATED
                )
            },
        )

    rent = Quantity(
        name="rent_paid",
        family="synthetic",
        entity="person",
        metrics=(AMOUNT,),
        amount_columns=("rent",),
    )
    wrong = built([big, big + 1], [big + 1, big])
    for quantity in (rent, PEOPLE):
        with pytest.raises(
            BackcastInputError,
            match="matches persons to household rows through floats",
        ):
            measure_quantity(wrong, quantity)
    right = built([5, 7], [7, 5])
    assert measure_quantity(right, rent)[AMOUNT] == 8.0
    assert measure_quantity(right, PEOPLE)[COUNT] == 4.0


def test_cell_series_margins_and_decimal_bounds_are_read_as_given():
    """The round-19 review. A string type that is also a Mapping was read as
    margins naming another series; two margins ("x,y",) and ("x", "y") were
    reported under one key, the later's series overwriting the earlier's;
    and a decimal compared with a float bound was refused when the
    caller's decimal context trapped FloatOperation."""
    from collections.abc import Mapping
    from decimal import Decimal, FloatOperation, localcontext

    frame = _frame()

    class NamedMap(str, Mapping):
        def __getitem__(self, key):
            return "other.series"

        def __iter__(self):
            return iter([("age",)])

        def __len__(self):
            return 1

    method = ProjectionMethod(
        name="own",
        project=_carry_forward,
        reweights_to=("age",),
        cell_series=NamedMap(SYNTHETIC),
        cells_projected=False,
        cell_projection=_demographics(frame, {}, columns=("age",)),
    )
    assert method.cell_series == SYNTHETIC
    assert type(method.cell_series) is str

    projection = DemographicProjection(
        counts=pd.DataFrame(
            {
                "year": [BASE, TARGET],
                "x,y": [1, 1],
                "x": [1, 1],
                "y": [1, 1],
                "count": [1.0, 1.0],
            }
        ),
        cells=("x,y", "x", "y"),
    )
    margins = ProjectionMethod(
        name="margins",
        project=_carry_forward,
        reweights_to=("x,y", "x", "y"),
        cell_series={("x,y",): "first.series", ("x", "y"): "second.series"},
        cells_projected={("x,y",): True, ("x", "y"): False},
        cell_projection=projection,
    )
    assert margins.described()["cell_series"] == [
        {"cells": ["x,y"], "series": "first.series"},
        {"cells": ["x", "y"], "series": "second.series"},
    ]
    assert margins.described()["cells_projected"] == [
        {"cells": ["x,y"], "projected": True},
        {"cells": ["x", "y"], "projected": False},
    ]

    values = np.array([Decimal("1e401"), Decimal("1")], dtype=object)
    for trapped in (False, True):
        with localcontext() as context:
            context.traps[FloatOperation] = trapped
            assert Filter("x", low=2).mask(values).tolist() == [True, False]
            assert Filter("x", high=2).mask(values).tolist() == [False, True]


def _cell_frame(codes, weights, *, benefit=None) -> Frame:
    """One person per household, each holding ``codes`` in cell column
    ``code``, with household ``weights``."""
    n = len(weights)
    person = pd.DataFrame(
        {
            "person_id": np.arange(n, dtype="int64"),
            "person_household_id": np.arange(n, dtype="int64"),
            "code": codes,
            "benefit": np.zeros(n) if benefit is None else benefit,
        }
    )
    household = pd.DataFrame({"household_id": np.arange(n, dtype="int64")})
    return Frame(
        {"person": person, "household": household},
        SCHEMA,
        {
            "household": Weights(
                values=np.array(weights, dtype=float), kind=WeightKind.CALIBRATED
            )
        },
    )


def _cell_inputs(cells, base, target, **overrides) -> ProjectionInputs:
    """Inputs whose projection carries ``cells`` of column ``code`` with
    ``base`` and ``target`` counts, and no mapped column unless given."""
    counts = pd.DataFrame(
        {
            "year": [BASE] * len(cells) + [TARGET] * len(cells),
            "code": list(cells) + list(cells),
            "count": [float(c) for c in base] + [float(c) for c in target],
        }
    )
    arguments = {
        "demographics": DemographicProjection(
            counts=counts, cells=("code",), source="synthetic"
        ),
        "population": {BASE: float(sum(base)), TARGET: float(sum(target))},
        "vintage": REALIZED,
        "source": "synthetic",
        "demographics_series": SYNTHETIC,
        "population_series": SYNTHETIC,
    }
    arguments.update(overrides)
    return ProjectionInputs(**arguments)


def test_static_aging_matches_cells_as_the_fitter_matches_them():
    """The round-20 review's first finding. Exact coverage passed sparse
    uint64 cells [0, 2**53, 2**53 + 1], but static aging compared the
    column, converted to floats, with each cell by NumPy's equality, which
    matched both large values to both cells: raking reported a perfect fit
    to the wrong cells. An object pandas NA on a zero-weight row passed
    coverage and then raised inside static aging. Both are refused before
    the fit; a NumPy uint64 column, which NumPy compares exactly, and a NaN
    on a zero-weight row, which matches no cell under either comparison,
    are fitted. From the round-21 pre-review: a decimal signalling NaN on a
    zero-weight row, on which static aging's comparison raises, is refused
    by name; a nullable integer NA there, which static aging reads as NaN,
    is fitted; and a projection cell holding None, which static aging's
    comparison matches and the exact one does not, is refused."""
    from pandas.arrays import SparseArray

    big = 2**53
    cells = [0, big, big + 1]
    inputs = _cell_inputs(cells, [1, 1, 1], [1, 2, 2])
    for options in ({"epochs": 5}, {"method": "raking"}):
        method = static_aging_method(**options)
        sparse = _cell_frame(
            SparseArray(np.array(cells, dtype=np.uint64), fill_value=0), [1, 1, 1]
        )
        with pytest.raises(BackcastInputError, match="differs from the exact one"):
            method.project(sparse, BASE, TARGET, inputs)
        dense = _cell_frame(np.array(cells, dtype=np.uint64), [1, 1, 1])
        assert method.project(dense, BASE, TARGET, inputs).frame.n("person") == 3

    flat = _cell_inputs([0, 1], [1, 1], [1, 1])
    missing = _cell_frame(pd.Series([0, 1, pd.NA], dtype=object), [1, 1, 0])
    with pytest.raises(BackcastInputError, match="cannot compare the frame's cell"):
        static_aging_method(epochs=5).project(missing, BASE, TARGET, flat)
    floats = _cell_inputs([0.0, 1.0], [1, 1], [1, 1])
    nan = _cell_frame(np.array([0.0, 1.0, np.nan]), [1, 1, 0])
    output = static_aging_method(epochs=5).project(nan, BASE, TARGET, floats)
    assert output.frame.n("person") == 3

    # A decimal signalling NaN on a zero-weight row makes static aging's
    # comparison raise; it is refused by name.
    from decimal import Decimal

    signalling = _cell_frame(
        pd.Series([0, 1, Decimal("sNaN")], dtype=object), [1, 1, 0]
    )
    with pytest.raises(BackcastInputError, match="cannot compare the frame's cell"):
        static_aging_method(epochs=5).project(signalling, BASE, TARGET, flat)
    # A nullable integer column's NA reaches static aging as NaN, which
    # matches no cell under both comparisons: a zero-weight holder is fitted.
    nullable = _cell_frame(pd.array([0, 1, None], dtype="Int64"), [1, 1, 0])
    output = static_aging_method(epochs=5).project(nullable, BASE, TARGET, flat)
    assert output.frame.n("person") == 3
    # A projection cell holding None, which static aging's comparison matches
    # to a None in the frame and the exact one never does, is refused.
    counts = pd.DataFrame(
        {
            "year": [BASE, BASE, TARGET, TARGET],
            "code": pd.Series(["a", None, "a", None], dtype=object),
            "count": [2.0, 1.0, 2.0, 1.0],
        }
    )
    missing_cell = _cell_inputs(
        ["a"],
        [2],
        [2],
        demographics=DemographicProjection(
            counts=counts, cells=("code",), source="synthetic"
        ),
        population={BASE: 3.0, TARGET: 3.0},
    )
    held = _cell_frame(pd.Series(["a", "a", None], dtype=object), [1, 1, 0])
    with pytest.raises(BackcastInputError, match="holds a missing value"):
        static_aging_method(epochs=5).project(held, BASE, TARGET, missing_cell)


def test_static_aging_refuses_a_factor_that_rounds_a_value_away():
    """The round-20 review's second finding. A payment of 2**-1074 on a
    person of weight 2 passed the input check; static aging's index factor
    of 0.5 then scaled it to 0, and the frame measured no recipients, where
    uniform growth refuses the same product. Static aging now refuses it
    too, each sign of a signed factor checked."""
    tiny = 2.0**-1074
    frame = _cell_frame(np.array([0], dtype=np.int64), [2], benefit=[tiny])
    inputs = _cell_inputs(
        [0],
        [2],
        [2],
        series=SeriesProjection(indices={"payment_index": {BASE: 2.0, TARGET: 1.0}}),
        column_series={"benefit": "payment_index"},
    )
    with pytest.raises(BackcastInputError, match="rounding one below its normal"):
        static_aging_method(epochs=5).project(frame, BASE, TARGET, inputs)
    with pytest.raises(BackcastInputError, match="rounding one below its normal"):
        uniform_growth().project(frame, BASE, TARGET, inputs)
    kept = _cell_inputs(
        [0],
        [2],
        [2],
        series=SeriesProjection(indices={"payment_index": {BASE: 1.0, TARGET: 2.0}}),
        column_series={"benefit": "payment_index"},
    )
    output = static_aging_method(epochs=5).project(frame, BASE, TARGET, kept)
    assert output.frame.person["benefit"].tolist() == [2 * tiny]

    from microcosm.calibrate.backcast import _scaling_loses
    from microcosm.frame import SignedScale

    given = np.array([-tiny, 1.0])
    assert _scaling_loses(given, SignedScale(positive=1.0, negative=0.5))
    assert not _scaling_loses(given, SignedScale(positive=0.5, negative=1.0))
    assert _scaling_loses(np.array([1e308]), 2.0)
    assert not _scaling_loses(np.array([2.0**-1073]), 0.5)


def test_sparse_dates_and_durations_are_not_read_as_numbers():
    """The round-20 review's third finding. Converted whole, a sparse column
    of durations of 0 and 1 ns became the integers 0 and 1, and measurement
    counted one recipient paid 1. Read value by value, a sparse date is a
    date and a duration a duration, each refused, as a NumPy column of them
    is."""
    from pandas.arrays import SparseArray

    from microcosm.calibrate.backcast import _column_values

    durations = SparseArray(
        np.array([0, 1], dtype="m8[ns]"), fill_value=np.timedelta64(0, "ns")
    )
    dates = SparseArray(np.array([0, 1], dtype="M8[ns]"))
    for column in (durations, dates):
        frame = _cell_frame(np.array([0, 1]), [1, 1], benefit=column)
        assert not any(
            type(value) is int for value in _column_values(frame.person["benefit"])
        )
        with pytest.raises(BackcastInputError, match="'benefit'"):
            measure_quantity(frame, RECIPIENTS)
        with pytest.raises(BackcastInputError, match="cannot compare"):
            measure_quantity(
                frame,
                Quantity(
                    name="paid_one",
                    family="synthetic",
                    entity="person",
                    metrics=(COUNT,),
                    filters=(Filter("benefit", values=(1,)),),
                ),
            )


def _id_frame(person_ids, members, household_ids) -> Frame:
    person = pd.DataFrame(
        {
            "person_id": person_ids,
            "person_household_id": members,
            "age": [30, 40],
            "is_female": [False, True],
            "receives_benefit": [False, False],
            "benefit": [0.0, 0.0],
        }
    )
    household = pd.DataFrame({"household_id": household_ids, "rent": [7.0, 14.0]})
    return Frame(
        {"person": person, "household": household},
        SCHEMA,
        {"household": Weights(values=np.array([1.0, 1.0]), kind=WeightKind.CALIBRATED)},
    )


def test_ids_are_integers():
    """The round-20 review's fourth and seventh findings. NumPy long double
    household ids [0, 2**53] (a float64 on some platforms) and uint64
    memberships [0, 2**53 + 1] passed both joins, and rent was measured for
    a member with no household row; datetime64 person ids were read as the
    counts of their ticks, so a frame whose ids changed to those integers
    passed for the same frame; and decimal ids with float memberships were
    refused only when the caller's decimal context trapped FloatOperation.
    Ids are now integers: any other id is refused by name, whatever the
    decimal context, and integer ids of any integer types still join.

    The unmatched pair passes microcosm-frame's join only where a long
    double is a float64 (macOS), which rounds 2**53 + 1 to 2**53; where it
    is wider (Linux's 80-bit long double), the frame itself refuses the
    unmatched id. Matched long double ids are refused by the harness on
    both."""
    from decimal import Decimal, FloatOperation, localcontext

    from microcosm.calibrate.backcast import _scales_uniformly

    big = 2**53
    rent = Quantity(
        name="rent_paid",
        family="synthetic",
        entity="person",
        metrics=(AMOUNT,),
        amount_columns=("rent",),
    )
    person_ids = np.array([0, 1], dtype=np.int64)
    long_ids = np.array([0, big], dtype=np.longdouble)
    matched = _id_frame(person_ids, np.array([0, big], dtype=np.uint64), long_ids)
    with pytest.raises(BackcastInputError, match="ids that are not integers"):
        measure_quantity(matched, rent)
    unmatched = np.array([0, big + 1], dtype=np.uint64)
    if np.finfo(np.longdouble).nmant <= 52:
        wide = _id_frame(person_ids, unmatched, long_ids)
        with pytest.raises(BackcastInputError, match="ids that are not integers"):
            measure_quantity(wide, rent)
    else:
        with pytest.raises(ValueError, match="referenced by no person"):
            _id_frame(person_ids, unmatched, long_ids)
    decimal = _id_frame(
        person_ids,
        np.array([1.0, 2.0]),
        pd.Series([Decimal(1), Decimal(2)], dtype=object),
    )
    for trapped in (False, True):
        with localcontext() as context:
            context.traps[FloatOperation] = trapped
            with pytest.raises(BackcastInputError, match="ids that are not integers"):
                measure_quantity(decimal, PEOPLE)
    dated = _id_frame(
        np.array([0, 1], dtype="M8[ns]"),
        np.array([0, 1], dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
    )
    ticks = _id_frame(
        person_ids, np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64)
    )
    assert not _scales_uniformly((dated, ticks), "rent")
    assert _scales_uniformly((ticks, ticks), "rent")
    mixed = _id_frame(
        person_ids,
        np.array([0, big + 1], dtype=np.uint64),
        pd.Series([0, big + 1], dtype=object),
    )
    assert measure_quantity(mixed, rent)[AMOUNT] == 21.0


def test_a_target_only_projection_is_fitted_under_the_projection_anchor():
    """The round-20 review's sixth finding. Under anchor="projection" static
    aging fits the target year's counts and needs no base-year row in a
    method's own projection, but the harness refused one that carried the
    target year alone. It is now fitted, its cells read from its first
    year as static aging reads them; under anchor="frame" the base year is
    still required."""
    from microcosm.calibrate.backcast import require_cell_coverage

    frame, inputs, _ = _small_case()
    published = inputs.demographics
    later = DemographicProjection(
        counts=published.counts[published.counts["year"] == TARGET],
        cells=published.cells,
        source="synthetic",
    )
    own = {
        "demographics": later,
        "demographics_series": SYNTHETIC,
        "demographics_projected": True,
    }
    levels = static_aging_method("levels", anchor="projection", epochs=5, **own)
    output = levels.project(frame, BASE, TARGET, inputs)
    assert output.frame.n("person") == frame.n("person")
    require_cell_coverage(frame, later, BASE, "levels", anchor="projection")
    with pytest.raises(BackcastInputError, match=f"have no year {BASE}"):
        static_aging_method("aged", epochs=5, **own).project(
            frame, BASE, TARGET, inputs
        )
    with pytest.raises(BackcastInputError, match=f"needs the base year {BASE}"):
        require_cell_coverage(frame, later, BASE, "aged")


def test_direct_uniform_projection_checks_the_join_first():
    """The round-20 review's P2. ``uniform_growth().project`` scaled stored
    weights before checking the frame's join of persons to households; it
    now refuses a frame whose join goes through floats first, as
    measurement does."""
    big = 2**53
    wrong = _id_frame(
        np.array([0, 1], dtype=np.int64),
        np.array([big + 1, big], dtype=np.uint64),
        np.array([big, big + 1], dtype=np.int64),
    )
    inputs = ProjectionInputs(
        demographics=_age_projection({30: 1.0, 40: 1.0}, {30: 1.0, 40: 1.0}),
        population={BASE: 2.0, TARGET: 2.0},
        vintage=REALIZED,
        source="synthetic",
        demographics_series=SYNTHETIC,
        population_series=SYNTHETIC,
    )
    with pytest.raises(BackcastInputError, match="through floats"):
        uniform_growth().project(wrong, BASE, TARGET, inputs)


def _storage(kind):
    """One column of three values, stored as ``kind``, and what it holds."""
    from decimal import Decimal

    from pandas.arrays import SparseArray

    big = 2**53
    ints, floats, flags = [0, big + 1, 0], [0.0, 0.5, 0.0], [False, True, False]
    arrow = None
    if kind.startswith("arrow"):
        arrow = pytest.importorskip("pyarrow")
    columns = {
        "int64": (np.array(ints, dtype=np.int64), "int"),
        "uint64": (np.array(ints, dtype=np.uint64), "int"),
        "object ints": (pd.Series(ints, dtype=object), "int"),
        "sparse int64": (SparseArray(np.array(ints, dtype=np.int64)), "int"),
        "sparse uint64": (
            SparseArray(np.array(ints, dtype=np.uint64), fill_value=0),
            "int",
        ),
        "Int64": (pd.array(ints, dtype="Int64"), "int"),
        "UInt64": (pd.array(ints, dtype="UInt64"), "int"),
        "categorical ints": (pd.Categorical(ints), "int"),
        "float64": (np.array(floats), "float"),
        "float32": (np.array(floats, dtype=np.float32), "float"),
        "longdouble": (np.array(floats, dtype=np.longdouble), "float"),
        "sparse float": (SparseArray(np.array(floats)), "float"),
        "Float64": (pd.array(floats, dtype="Float64"), "float"),
        "bool": (np.array(flags), "bool"),
        "boolean": (pd.array(flags, dtype="boolean"), "bool"),
        "sparse bool": (SparseArray(np.array(flags)), "bool"),
        "datetime64": (np.array([0, 1, 0], dtype="M8[ns]"), "temporal"),
        "timedelta64": (np.array([0, 1, 0], dtype="m8[ns]"), "temporal"),
        "sparse datetime64": (
            SparseArray(np.array([0, 1, 0], dtype="M8[ns]")),
            "temporal",
        ),
        "sparse timedelta64": (
            SparseArray(
                np.array([0, 1, 0], dtype="m8[ns]"), fill_value=np.timedelta64(0, "ns")
            ),
            "temporal",
        ),
        "categorical dates": (
            pd.Categorical(pd.to_datetime([0, 1, 0], unit="ns")),
            "temporal",
        ),
        "datetime tz": (
            pd.array(pd.to_datetime([0, 1, 0], unit="ns", utc=True)),
            "temporal",
        ),
        "complex": (np.array([0, 1, 0], dtype=complex), "complex"),
        "string": (pd.array(["a", "b", "a"], dtype="string"), "text"),
        "Int64 with NA": (pd.array([0, None, 0], dtype="Int64"), "missing"),
    }
    if arrow is not None:
        columns.update(
            {
                "arrow int64": (
                    pd.array(ints, dtype=pd.ArrowDtype(arrow.int64())),
                    "int",
                ),
                "arrow uint64": (
                    pd.array(ints, dtype=pd.ArrowDtype(arrow.uint64())),
                    "int",
                ),
                "arrow timestamp": (
                    pd.array(
                        pd.to_datetime([0, 1, 0], unit="ns"),
                        dtype=pd.ArrowDtype(arrow.timestamp("ns")),
                    ),
                    "temporal",
                ),
                "arrow duration": (
                    pd.array(
                        pd.to_timedelta([0, 1, 0], unit="ns"),
                        dtype=pd.ArrowDtype(arrow.duration("ns")),
                    ),
                    "temporal",
                ),
                "arrow decimal": (
                    pd.array(
                        [Decimal("0"), Decimal("1.5"), Decimal("0")],
                        dtype=pd.ArrowDtype(arrow.decimal128(5, 1)),
                    ),
                    "decimal",
                ),
            }
        )
    values, holds = columns[kind]
    return pd.Series(values, name="x"), holds


_STORAGES = (
    "int64",
    "uint64",
    "object ints",
    "sparse int64",
    "sparse uint64",
    "Int64",
    "UInt64",
    "categorical ints",
    "float64",
    "float32",
    "longdouble",
    "sparse float",
    "Float64",
    "bool",
    "boolean",
    "sparse bool",
    "datetime64",
    "timedelta64",
    "sparse datetime64",
    "sparse timedelta64",
    "categorical dates",
    "datetime tz",
    "complex",
    "string",
    "Int64 with NA",
    "arrow int64",
    "arrow uint64",
    "arrow timestamp",
    "arrow duration",
    "arrow decimal",
)


@pytest.mark.parametrize("kind", _STORAGES)
def test_every_reader_reads_each_column_type_exactly_or_refuses_it(kind):
    """The round-21 matrix: each column type the harness may be given,
    NumPy's, pandas' extension types and Arrow's, read by each reader (ids,
    amounts, cells). Each reader gives the exact values or refuses by name;
    no value is converted first (a sparse date read as its ticks, an id
    past 2**53 rounded, a float id)."""
    from microcosm.calibrate.backcast import _column_values, _float_values, _id_values

    big = 2**53
    column, holds = _storage(kind)
    # Ids: integers only.
    if holds == "int":
        assert _id_values(column).tolist() == [0, big + 1, 0]
    else:
        with pytest.raises(BackcastInputError, match="ids that are not integers"):
            _id_values(column)
    # Amounts: the floats that hold the values exactly, or a refusal.
    expected = {"float": [0.0, 0.5, 0.0], "bool": [0.0, 1.0, 0.0]}
    expected["decimal"] = [0.0, 1.5, 0.0]
    if holds in expected:
        assert _float_values(_column_values(column), "x").tolist() == expected[holds]
    else:
        with pytest.raises(BackcastInputError, match="'x'"):
            _float_values(_column_values(column), "x")
    # Cells: each row's cell, compared exactly; a value that cannot be
    # compared (a date, a duration, a complex number) raises.
    from microcosm.calibrate.backcast import _cell_codes

    table = pd.DataFrame({"x": column})
    cells = {
        "int": [(0,), (big + 1,)],
        "float": [(0.0,), (0.5,)],
        "bool": [(False,), (True,)],
        "text": [("a",), ("b",)],
        "missing": [(0,), (1,)],
        "decimal": [(0,), (Fraction(3, 2),)],
        "temporal": [(0,), (1,)],
        "complex": [(0,), (1,)],
    }[holds]
    if holds in ("temporal", "complex"):
        with pytest.raises(TypeError):
            _cell_codes(table, ["x"], cells)
    else:
        rows, codes = _cell_codes(table, ["x"], cells)
        assert codes == [0, 1]
        assert rows.tolist() == ([0, -1, 0] if holds == "missing" else [0, 1, 0])


def _two_column_projection(cells_by_year) -> DemographicProjection:
    """A projection whose cells are a uint64 ``code`` beside a float ``band``
    (all zero), one count of 1 per cell, with ``cells_by_year`` giving each
    year's codes."""
    rows = [
        {"year": year, "code": np.uint64(code), "band": 0.0, "count": 1.0}
        for year, codes in cells_by_year.items()
        for code in codes
    ]
    counts = pd.DataFrame(rows).astype({"code": np.uint64, "band": float})
    return DemographicProjection(
        counts=counts, cells=("code", "band"), source="synthetic"
    )


def test_every_year_of_a_projection_carries_the_same_cells():
    """Round-22 ruling 1 (Sol r21's first P0). The projection's own check
    compares the years' cells as NumPy converts a uint64 key beside a float
    column, as floats, so 2**53 and 2**53 + 1 passed for one cell. Coverage
    under the frame anchor reads the base year and static aging the first
    year, so a person in a cell only the base year carries was covered and
    fitted nowhere. Every reader now refuses a projection whose years do not
    carry exactly the same cells, under either anchor; the same cells in
    every year pass."""
    from microcosm.calibrate.backcast import require_cell_coverage

    big = 2**53
    split = _two_column_projection(
        {BASE - 1: [0, big], BASE: [0, big + 1], TARGET: [0, big + 1]}
    )
    assert split.years == (BASE - 1, BASE, TARGET)  # main accepts it
    with pytest.raises(
        BackcastInputError, match=r"different cells in 2023 than in 2022"
    ):
        _cell_inputs([0], [1], [1], demographics=split)
    for anchor in ("frame", "projection"):
        with pytest.raises(BackcastInputError, match="different cells"):
            static_aging_method(
                anchor=anchor,
                demographics=split,
                demographics_series=SYNTHETIC,
                demographics_projected=False,
            )
    person = pd.DataFrame(
        {
            "person_id": np.arange(2, dtype="int64"),
            "person_household_id": np.arange(2, dtype="int64"),
            "code": np.array([0, big + 1], dtype=np.uint64),
            "band": np.zeros(2),
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": np.arange(2, dtype="int64")}),
        },
        SCHEMA,
        {"household": Weights(values=np.ones(2), kind=WeightKind.CALIBRATED)},
    )
    for anchor in ("frame", "projection"):
        with pytest.raises(BackcastInputError, match="different cells"):
            require_cell_coverage(frame, split, BASE, "static_aging", anchor=anchor)
    # Just inside: the same cells in every year are read and covered.
    same = _two_column_projection(
        {BASE - 1: [0, big + 1], BASE: [0, big + 1], TARGET: [0, big + 1]}
    )
    inputs = _cell_inputs(
        [0], [1], [1], demographics=same, population={BASE: 2.0, TARGET: 2.0}
    )
    assert inputs.demographics.years == (BASE - 1, BASE, TARGET)
    for anchor in ("frame", "projection"):
        require_cell_coverage(frame, same, BASE, "static_aging", anchor=anchor)


def _totals_inputs(base: float, target: float) -> ProjectionInputs:
    """Inputs with one cell of count 1 and column ``benefit`` mapped to the
    total ``payments``, which grows from ``base`` to ``target``."""
    return _cell_inputs(
        [0],
        [1],
        [1],
        series=SeriesProjection(totals={"payments": {BASE: base, TARGET: target}}),
        column_series={"benefit": "payments"},
        series_ids={"payments": SYNTHETIC},
    )


def test_a_method_called_on_its_own_refuses_a_growth_below_the_normal_range():
    """Round-22b pre-review P2: backcast() refuses a series growth below
    2**-1022 before any method runs, but a method called on its own did
    not. For a column static aging maps to an index that growth is the
    factor: an index from 1e300 to 7e-24 grows by 7e-324, which a float
    holds only as 2**-1074. Uniform growth divided a total's growth by the
    population's, which brought the rounded growth back into range. Both
    now refuse it; a growth of the least normal float's successor passes."""
    codes = np.array([0], dtype=np.int64)
    frame = _cell_frame(codes, [1.0], benefit=[1e16])
    for kind in ("indices", "totals"):
        tiny = _cell_inputs(
            [0],
            [1],
            [1],
            series=SeriesProjection(
                **{kind: {"payments": {BASE: 1e300, TARGET: 7e-24}}}
            ),
            column_series={"benefit": "payments"},
            # Only a total carries a series id.
            series_ids={"payments": SYNTHETIC} if kind == "totals" else {},
        )
        with pytest.raises(BackcastInputError, match="not finite and above the least"):
            static_aging_method(epochs=5).project(frame, BASE, TARGET, tiny)
    just = float(np.nextafter(2.0**-1022, 1))
    inside = _cell_inputs(
        [0],
        [1],
        [1],
        series=SeriesProjection(indices={"payments": {BASE: 1.0, TARGET: just}}),
        column_series={"benefit": "payments"},
        series_ids={},
    )
    static_aging_method(epochs=5).project(frame, BASE, TARGET, inside)
    # Uniform growth divides a total's growth by the population's, which
    # can bring a growth that rounded below 2**-1022 back into range.
    per_person = replace(
        _cell_inputs(
            [0],
            [1],
            [1],
            series=SeriesProjection(totals={"payments": {BASE: 1e300, TARGET: 7e-24}}),
            column_series={"benefit": "payments"},
            series_ids={"payments": SYNTHETIC},
        ),
        population={BASE: 1e300, TARGET: 1.0},
    )
    with pytest.raises(BackcastInputError, match="not finite and above the least"):
        uniform_growth().project(frame, BASE, TARGET, per_person)


@pytest.mark.parametrize("unread", [True, np.True_, "3", None])
@pytest.mark.parametrize("year", [BASE, TARGET])
@pytest.mark.parametrize(
    "method",
    [
        uniform_growth(),
        uniform_growth(per_capita=False),
        static_aging_method(epochs=5),
    ],
    ids=["uniform_per_capita", "uniform_aggregate", "static_aging"],
)
def test_a_method_called_on_its_own_names_an_unreadable_series_level(
    unread, year, method
):
    """Sol r22b P2: a method called on its own, given a mapped series whose
    stored level the harness could not read as a number (a boolean, a NumPy
    boolean, a string, None), stopped with a bare TypeError from the series'
    own float conversion, where backcast() refuses it by name. Each method now
    refuses it by series and year before reading it."""
    codes = np.array([0], dtype=np.int64)
    frame = _cell_frame(codes, [1.0], benefit=[1.0])
    levels = {BASE: 3.0, TARGET: 11.0}
    levels[year] = unread
    inputs = _cell_inputs(
        [0],
        [1],
        [1],
        series=SeriesProjection(totals={"payments": levels}),
        column_series={"benefit": "payments"},
        series_ids={"payments": SYNTHETIC},
    )
    with pytest.raises(
        BackcastInputError,
        match=re.escape(f"series 'payments' in {year} is ")
        + ".*not a real number a float can hold",
    ):
        method.project(frame, BASE, TARGET, inputs)


def test_static_aging_refuses_a_total_factor_computed_below_the_normal_range():
    """Round-22 ruling 2 (Sol r21's second P0). Two households of weight 0.5
    paid 2**-1074 each: static aging summed each weight times payment to 0
    and returned a factor of 1 where the payments doubled. A product below
    2**-1022 is now refused by name. Just inside, each payment is 2**-1021,
    so each product is exactly 2**-1022, the least normal float, and the
    factor is exact; just outside, each payment is the largest float below
    2**-1021, so each product is 2**-1075 below 2**-1022."""
    codes = np.array([0, 0], dtype=np.int64)
    for value in (2.0**-1074, np.nextafter(2.0**-1021, 0)):
        below = _cell_frame(codes, [0.5, 0.5], benefit=[value, value])
        with pytest.raises(BackcastInputError, match="weight times a value"):
            static_aging_method(epochs=5).project(
                below, BASE, TARGET, _totals_inputs(1.0, 2.0)
            )
    least = 2.0**-1021  # times 0.5 is 2**-1022
    inside = _cell_frame(codes, [0.5, 0.5], benefit=[least, least])
    output = static_aging_method(epochs=5).project(
        inside, BASE, TARGET, _totals_inputs(1.0, 2.0)
    )
    scaled = output.frame.person["benefit"].to_numpy()
    assert np.allclose(scaled, 2 * least, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    ("place", "value", "base_weight", "aged_weight", "growth", "message"),
    [
        # Every product normal; the growth times the base total is not.
        (
            "growth_times_total",
            1.37 * 2.0**-977,
            2.0**-45,
            2.0**-45,
            1.1 * 2.0**-40,
            "growth .* times the base total",
        ),
        # The base product normal; the aged-weight product is not.
        (
            "aged_product",
            1.3 * 2.0**-1000,
            1.0,
            1.7 * 2.0**-60,
            1.0,
            "aged weight times a value",
        ),
        # Products and the growth times the total normal; the factor is not.
        (
            "factor",
            1.3 * 2.0**500,
            1.1 * 2.0**-600,
            1.7 * 2.0**450,
            1.1 * 2.0**-20,
            "itself",
        ),
    ],
)
def test_each_place_static_aging_leaves_the_normal_range_is_refused(
    place, value, base_weight, aged_weight, growth, message
):
    """Round-22 ruling 2: underflow enters static aging's factor at each
    product (base and aged weights), at the growth times the base total and
    at the factor itself. Main's own factor, computed here, is off by more
    than a score can read at each, and each is refused by name."""
    from microcosm.calibrate.backcast import _require_normal_factors
    from microcosm.calibrate.static_aging import _component_factor

    codes = np.array([0], dtype=np.int64)
    base = _cell_frame(codes, [base_weight], benefit=[value])
    aged = _cell_frame(codes, [aged_weight], benefit=[value])
    inputs = _totals_inputs(1.0, growth)
    with np.errstate(under="ignore"):
        factor = _component_factor(
            np.array([value]),
            np.array([base_weight]),
            np.array([aged_weight]),
            growth,
            "c",
        )
    exact = (
        Fraction(growth)
        * Fraction(base_weight)
        * Fraction(value)
        / (Fraction(aged_weight) * Fraction(value))
    )
    assert abs(Fraction(factor) - exact) > Fraction(SAME_SERIES_GROWTH_RTOL) * exact, (
        place
    )
    with pytest.raises(BackcastInputError, match=message):
        _require_normal_factors(
            base, aged, {"benefit": factor}, inputs, BASE, TARGET, "m"
        )


def test_the_normal_range_bounds_hold_at_each_place_and_sign():
    """The bounds of :func:`_require_normal_factors`, just inside and just
    outside: the growth times the base total at exactly 2**-1022 passes and
    just below it is refused; a factor just above 2**-1022 passes and one
    at it is refused (as a growth factor is); each sign of a signed factor is
    checked; a column of zeros is not read."""
    from microcosm.calibrate.backcast import _require_normal_factors
    from microcosm.frame import SignedScale

    codes = np.array([0], dtype=np.int64)
    base = _cell_frame(codes, [1.0], benefit=[2.0**-1021])
    # Just inside: the growth times the base total is exactly 2**-1022.
    _require_normal_factors(
        base, base, {"benefit": 0.5}, _totals_inputs(1.0, 0.5), BASE, TARGET, "m"
    )
    below = float(np.nextafter(0.5, 0))
    with pytest.raises(BackcastInputError, match="times the base total"):
        _require_normal_factors(
            base,
            base,
            {"benefit": below},
            _totals_inputs(1.0, below),
            BASE,
            TARGET,
            "m",
        )
    ones = _cell_frame(codes, [1.0], benefit=[1.0])
    inputs = _totals_inputs(1.0, 1.0)
    least = 2.0**-1022
    _require_normal_factors(
        ones, ones, {"benefit": np.nextafter(least, 1)}, inputs, BASE, TARGET, "m"
    )
    with pytest.raises(BackcastInputError, match="itself, not above a float's least"):
        _require_normal_factors(
            ones, ones, {"benefit": least}, inputs, BASE, TARGET, "m"
        )
    pair = np.array([0, 0], dtype=np.int64)
    signed = _cell_frame(pair, [1.0, 1.0], benefit=[-(2.0**-1021), 3.0])
    _require_normal_factors(
        signed,
        signed,
        {"benefit": SignedScale(positive=1.0, negative=1.0)},
        inputs,
        BASE,
        TARGET,
        "m",
    )
    tiny = _cell_frame(pair, [0.25, 1.0], benefit=[-(2.0**-1021), 3.0])
    with pytest.raises(BackcastInputError, match=r"\(negative values\)"):
        _require_normal_factors(
            tiny,
            tiny,
            {"benefit": SignedScale(positive=1.0, negative=1.0)},
            inputs,
            BASE,
            TARGET,
            "m",
        )
    zeros = _cell_frame(codes, [1.0], benefit=[0.0])
    _require_normal_factors(zeros, zeros, {"benefit": 1.0}, inputs, BASE, TARGET, "m")
    # The aged weight times a value: exactly 2**-1022 passes, just below is
    # refused.
    small = _cell_frame(codes, [1.0], benefit=[2.0**-1021])
    half = _cell_frame(codes, [0.5], benefit=[2.0**-1021])
    _require_normal_factors(small, half, {"benefit": 2.0}, inputs, BASE, TARGET, "m")
    under = _cell_frame(codes, [float(np.nextafter(0.5, 0))], benefit=[2.0**-1021])
    with pytest.raises(BackcastInputError, match="an aged weight times a value"):
        _require_normal_factors(
            small, under, {"benefit": 2.0}, inputs, BASE, TARGET, "m"
        )


def test_array_subclasses_and_numpy_temporals_are_refused_by_name():
    """Sol r21's P2s. A masked array passed the filter's missing-value check,
    which read its data and not its mask; NumPy's array check took any
    subclass. Filters and reports now read a NumPy array of that class
    exactly and refuse a subclass by name. A NumPy duration is an integer to
    isinstance, so a report wrote 1 ns as 1, and 1 s raised a raw error:
    NumPy dates and durations, scalars and arrays, are refused by name."""
    from microcosm.calibrate.backcast import _json_safe

    masked = np.ma.array(np.array([1, 2**53 + 1], dtype=np.uint64), mask=[False, True])
    with pytest.raises(BackcastInputError, match="MaskedArray"):
        Filter("code", values=(1,)).mask(masked)
    assert Filter("code", values=(1,)).mask(np.array([1, 2])).tolist() == [True, False]
    with pytest.raises(BackcastInputError, match="MaskedArray"):
        _json_safe({"x": masked})
    for value in (
        np.timedelta64(1, "ns"),
        np.timedelta64(1, "s"),
        np.datetime64("2024-01-01"),
        np.array([1, 2], dtype="m8[ns]"),
        [np.timedelta64(1, "ns")],
    ):
        with pytest.raises(BackcastInputError, match="date or duration"):
            _json_safe({"x": value})
    assert _json_safe({"x": np.array([1, 2])}) == {"x": [1, 2]}


def test_structured_arrays_and_non_sequences_are_refused_by_name():
    """Round-22 pre-review P2s. A structured array was written to a report
    as bare tuples, a nanosecond date field as its tick count; a filter read
    a string, mapping, set or table by iterating it (characters, keys,
    labels) and a two-dimensional array by broadcasting. Each is refused by
    name; a list, a tuple and a one-dimensional array are still read."""
    from microcosm.calibrate.backcast import _json_safe

    stamped = np.array([(5,)], dtype=[("at", "M8[ns]")])
    with pytest.raises(BackcastInputError, match="structured NumPy array"):
        _json_safe({"x": stamped})
    with pytest.raises(BackcastInputError, match="structured NumPy array"):
        _json_safe([np.zeros(2, dtype=[("a", "i8"), ("b", "f8")])])
    with pytest.raises(BackcastInputError, match="void NumPy array"):
        _json_safe({"x": np.zeros(2, dtype="V4")})
    keep = Filter("s", values=("a",))
    for given in (
        "ab",
        {"a": 1},
        {"a"},
        pd.DataFrame({"a": [1]}),
        np.array([["a"], ["b"]], dtype=object),
        stamped,
        range(2),
    ):
        with pytest.raises(BackcastInputError, match="a list or a tuple, not a"):
            keep.mask(given)
    assert keep.mask(["a", "b"]).tolist() == [True, False]
    assert keep.mask(("b", "a")).tolist() == [False, True]
    assert keep.mask(np.array(["a", "b"], dtype=object)).tolist() == [True, False]
    assert keep.mask(pd.Series(["a", "b"])).tolist() == [True, False]


def test_a_series_mapping_onto_ids_or_memberships_is_refused():
    """Sol r21's P2. Uniform growth scaled the household id and membership a
    series mapping named, returning float ids the harness then refuses to
    measure. Both methods now refuse a mapping onto an id or membership
    column before scaling anything."""
    frame = _cell_frame(np.array([0, 0], dtype=np.int64), [1, 1])
    for column in ("household_id", "person_household_id", "person_id"):
        inputs = _cell_inputs(
            [0],
            [2],
            [2],
            series=SeriesProjection(indices={"index": {BASE: 1.0, TARGET: 2.0}}),
            column_series={column: "index"},
        )
        for method in (uniform_growth(), static_aging_method(epochs=5)):
            with pytest.raises(BackcastInputError, match="ids or group memberships"):
                method.project(frame, BASE, TARGET, inputs)


def _per_capita_factor(population, totals, *, per_capita=True):
    """The factor uniform growth applies to a one-person frame's benefit
    column (benefit 1.0, weight 1.0) mapped to one total."""
    _, inputs, _ = _small_case()
    case = replace(
        inputs,
        population=population,
        series=SeriesProjection(totals={"benefit_total": totals}),
    )
    output = uniform_growth(per_capita=per_capita).project(
        _one_person(1.0, benefit=1.0), BASE, TARGET, case
    )
    return output.diagnostics["factors"]["benefit"]


def test_uniform_growth_rounds_its_per_capita_factor_once():
    """Round 22b (Sol r22): uniform growth per capita divided the total's
    rounded growth by the population's rounded growth, so it rounded three
    times: totals 3 to 11 and population 3 to 7 gave 1.5714285714285712, one
    float below 11/7. It now composes T_t·P_b/(T_b·P_t) from the four levels
    as fractions and rounds once. The aggregate factor is one ratio of two
    levels, rounded once already."""
    exact = Fraction(11 * 3, 3 * 7)
    factor = _per_capita_factor({BASE: 3.0, TARGET: 7.0}, {BASE: 3.0, TARGET: 11.0})
    assert factor == float(exact) == 1.5714285714285714
    assert (11.0 / 3.0) / (7.0 / 3.0) == 1.5714285714285712
    # The nearest float: each neighbour lies farther from the exact factor.
    for neighbour in (np.nextafter(factor, 0.0), np.nextafter(factor, 2.0)):
        assert abs(Fraction(float(neighbour)) - exact) > abs(Fraction(factor) - exact)
    aggregate = _per_capita_factor(
        {BASE: 3.0, TARGET: 7.0}, {BASE: 3.0, TARGET: 11.0}, per_capita=False
    )
    assert aggregate == 11.0 / 3.0


def test_uniform_growth_per_capita_factor_at_a_floats_edges():
    """Round 22b: the single-rounded per-capita factor at the float's edges.
    At the least normal float it is refused by name, and one float above it
    is applied. At the largest finite float it is applied; past it, where
    the exact quotient overflows a float, it is refused by the same named
    refusal, not by the conversion's own error."""
    tiny = 2.0**-1022
    with pytest.raises(
        BackcastInputError,
        match=re.escape(f"Uniform growth would scale column 'benefit' by {tiny!r}"),
    ):
        _per_capita_factor({BASE: 1.0, TARGET: 2.0}, {BASE: 1.0, TARGET: 2.0**-1021})
    above = float(np.nextafter(2.0**-1021, 1.0))
    assert _per_capita_factor(
        {BASE: 1.0, TARGET: 2.0}, {BASE: 1.0, TARGET: above}
    ) == float(np.nextafter(tiny, 1.0))
    largest = sys.float_info.max
    assert (
        _per_capita_factor({BASE: 1.0, TARGET: 1.0}, {BASE: 1.0, TARGET: largest})
        == largest
    )
    with pytest.raises(
        BackcastInputError,
        match="Uniform growth would scale column 'benefit' by inf .*, its growth "
        "over the population's growth of 0.5, not a finite factor",
    ):
        _per_capita_factor({BASE: 2.0, TARGET: 1.0}, {BASE: 1.0, TARGET: largest})


def test_a_filter_refuses_numpy_variable_width_strings_by_name():
    """Round 22b (Sol r22): a NumPy StringDType array passes the filter's
    shape check, then membership refused it by its dtype, and a missing
    marker that is itself a string (``na_object="NA"``) reads as text. It is
    refused by name for every condition, before the missing-value check,
    with or without a marker; fixed-width text still matches."""
    keep = Filter("group", values=("x",))
    assert keep.mask(np.array(["x", "y"])).tolist() == [True, False]
    refused = "Filter on 'group' cannot compare a NumPy StringDType"
    for dtype in (np.dtypes.StringDType(), np.dtypes.StringDType(na_object=None)):
        text = np.array(["x", "y"], dtype=dtype)
        for condition in (keep, Filter("group", low=0)):
            with pytest.raises(BackcastInputError, match=refused):
                condition.mask(text)
    holding_none = np.array(["x", None], dtype=np.dtypes.StringDType(na_object=None))
    with pytest.raises(BackcastInputError, match=refused):
        keep.mask(holding_none)
