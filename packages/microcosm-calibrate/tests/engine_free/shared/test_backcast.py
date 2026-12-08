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
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.calibrate.backcast import (
    AMOUNT,
    AVERAGE,
    COUNT,
    FORECAST,
    HELD_OUT,
    MIXED,
    REALIZED,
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
            Actual(quantity.name, BASE, period, base_values, SOURCE, series=series)
        )
        records.append(
            Actual(quantity.name, TARGET, period, target_values, SOURCE, series=series)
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
    }
    actuals = _actuals(frame, (RECIPIENTS, OLD), growth)
    result = backcast(
        frame,
        base_year=BASE,
        target_year=TARGET,
        methods=(uniform_growth(), uniform_growth(per_capita=False), STATIC),
        inputs=inputs,
        quantities=(RECIPIENTS, OLD),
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
    assert _row(result, "static_aging", "people_65_plus", COUNT)["role"] == TARGETED
    assert _row(result, "uniform_per_capita", "people_65_plus", COUNT)["role"] == (
        HELD_OUT
    )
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
    assert summary.loc[("static_aging", COUNT), "n_targeted"] == 1
    assert summary.loc[("static_aging", COUNT), "n_held_out"] == 1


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

    # The margin set passed in recovers both. The cell count it fitted is
    # tagged as targeted rather than counted as evidence; the count of
    # positive benefits is held out, since no cell decides "amount > 0".
    count = _row(result, "static_aging_recipient_margin", "benefit_recipients", COUNT)
    average = _row(
        result, "static_aging_recipient_margin", "benefit_recipients", AVERAGE
    )
    assert abs(count["log_growth_error"]) < 0.01
    assert abs(average["log_growth_error"]) < 0.01
    assert count["role"] == HELD_OUT
    cells = _row(result, "static_aging_recipient_margin", "recipient_cells", COUNT)
    assert cells["role"] == TARGETED
    assert _row(result, "static_aging", "recipient_cells", COUNT)["role"] == HELD_OUT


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
    assert report["schema_version"] == 2
    assert report["input_series"]["totals"] == {"benefit_total": SYNTHETIC}
    assert {row["method"] for row in report["common_summary"]} == {
        "uniform_per_capita",
        "uniform_aggregate",
        "static_aging",
    }
    assert {row["series"] for row in report["rows"]} == {SYNTHETIC}
    markdown = backcast_markdown(result)
    assert "## Summary (held-out rows)" in markdown
    assert "## Common summary (rows every method holds out)" in markdown
    assert "| static_aging | count |" in markdown


def test_common_summary_compares_methods_on_the_same_rows(demographic_shift):
    """Static aging fits the 65+ count, so its own summary drops that row
    while the uniform methods keep it. The common summary drops it for all."""
    result, _ = demographic_shift
    own = result.summary().set_index(["method", "metric"])
    common = result.common_summary().set_index(["method", "metric"])
    assert own.loc[("uniform_per_capita", COUNT), "n_held_out"] == 2
    assert own.loc[("static_aging", COUNT), "n_held_out"] == 1
    for method in ("uniform_per_capita", "uniform_aggregate", "static_aging"):
        assert common.loc[(method, COUNT), "n_held_out"] == 1
        assert bool(common.loc[(method, COUNT), "complete"])
    uniform_count = _row(result, "uniform_per_capita", "benefit_recipients", COUNT)
    assert common.loc[
        ("uniform_per_capita", COUNT), "mean_abs_log_growth_error"
    ] == pytest.approx(abs(uniform_count["log_growth_error"]))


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
    return backcast(frame, **arguments)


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
            a.quantity, a.year, "fiscal_year", a.values, a.source, series=a.series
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
        OLD.name, BASE, "calendar_year", {COUNT: 1.0}, SOURCE, series=SYNTHETIC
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
            OLD.name, BASE, "calendar_year", {COUNT: math.nan}, SOURCE, series=SYNTHETIC
        )
    with pytest.raises(BackcastInputError, match="no series identifier"):
        Actual(OLD.name, BASE, "calendar_year", {COUNT: 1.0}, SOURCE, series=" ")


def test_actual_derives_an_average_from_amount_and_count():
    actual = Actual(
        "q", BASE, "calendar_year", {COUNT: 4.0, AMOUNT: 10.0}, SOURCE, series=SYNTHETIC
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
    payments), the same rows are evidence."""
    frame, inputs, _ = _small_case()
    quantities = (EVERYONE, OLD, RECIPIENTS)
    growth = {
        (EVERYONE.name, COUNT): 1.04,
        (OLD.name, COUNT): 1.1,
        (RECIPIENTS.name, COUNT): 1.1,
        (RECIPIENTS.name, AMOUNT): 1.1,
        (RECIPIENTS.name, AVERAGE): 1.0,
    }
    fitted = [
        ("uniform_per_capita", EVERYONE.name, COUNT),
        ("uniform_per_capita", RECIPIENTS.name, AMOUNT),
        ("static_aging", OLD.name, COUNT),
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


def test_a_group_total_broadcast_to_persons_is_fitted_only_by_uniform_weights():
    """Static aging preserves a household column's total over household
    weights. The same amount broadcast to persons sums over person weights,
    which reweighting moves differently, so it is not fitted. Uniform growth
    scales every weight by one factor and preserves both."""
    frame = _frame()
    household = frame.table("household").copy()
    household["household_benefit"] = frame.person["benefit"].to_numpy()
    frame = Frame(
        {"person": frame.person, "household": household},
        SCHEMA,
        {"household": frame.weights_for("household")},
    )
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
    result = _run(
        frame,
        inputs,
        actuals,
        methods=(uniform_growth(), static_aging_method()),
        quantities=(per_person, per_household),
    )
    assert _row(result, "static_aging", "per_household", AMOUNT)["role"] == TARGETED
    assert _row(result, "static_aging", "per_person", AMOUNT)["role"] == HELD_OUT
    for name in ("per_person", "per_household"):
        assert _row(result, "uniform_per_capita", name, AMOUNT)["role"] == TARGETED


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
    with pytest.raises(ValueError, match="together, or neither"):
        static_aging_method("margin", demographics=inputs.demographics)
    with pytest.raises(ValueError, match="name their series in cell_series"):
        ProjectionMethod(name="own", project=lambda *a: a[0], reweights_to=("age",))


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
    # The cells came from the same survey, so static aging fitted the 65+
    # count: it is targeted, never evidence.
    assert _row(result, "static_aging", OLD.name, COUNT)["role"] == TARGETED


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
        forecast_series=frozenset({SYNTHETIC}),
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
        else Actual(a.quantity, a.year, a.period, a.values, a.source, series="other")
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
            a.quantity, a.year, a.period, {COUNT: 0.0}, a.source, series=a.series
        )
        for a in actuals
    ]
    with pytest.raises(BackcastInputError, match="non-positive"):
        _run(frame, inputs, zero)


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
    the common set; the failed method must still read as incomplete there."""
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
        methods=(STATIC, ProjectionMethod(name="vanish", project=vanish)),
        quantities=(EVERYONE, OLD),
    )
    assert _row(result, "static_aging", OLD.name, COUNT)["role"] == TARGETED
    common = result.common_summary().set_index(["method", "metric"])
    assert not bool(common.loc[("vanish", COUNT), "complete"])
    assert math.isnan(common.loc[("vanish", COUNT), "mean_abs_log_growth_error"])


def test_a_method_with_no_held_out_row_is_not_complete():
    frame, inputs, actuals = _small_case()
    result = _run(frame, inputs, actuals, methods=(uniform_growth(), STATIC))
    assert _row(result, "static_aging", OLD.name, COUNT)["role"] == TARGETED
    summary = result.summary().set_index(["method", "metric"])
    assert summary.loc[("static_aging", COUNT), "n_held_out"] == 0
    assert not bool(summary.loc[("static_aging", COUNT), "complete"])
    assert bool(summary.loc[("uniform_per_capita", COUNT), "complete"])


def test_a_forecast_input_never_fits_the_outturn():
    """A projection of a series is not its outturn. A method that preserves
    a projected total is scored on that total, not excused from it."""
    frame, inputs, _ = _small_case()
    growth = {
        (RECIPIENTS.name, COUNT): 1.0,
        (RECIPIENTS.name, AMOUNT): 1.1,
        (RECIPIENTS.name, AVERAGE): 1.1,
    }
    actuals = _actuals(frame, (RECIPIENTS,), growth)

    def amount_role(projection_inputs):
        result = _run(frame, projection_inputs, actuals, quantities=(RECIPIENTS,))
        return _row(result, "uniform_per_capita", RECIPIENTS.name, AMOUNT)["role"]

    assert amount_role(inputs) == TARGETED
    assert amount_role(replace(inputs, vintage=FORECAST)) == HELD_OUT
    assert (
        amount_role(
            replace(inputs, vintage=MIXED, forecast_series=frozenset({SYNTHETIC}))
        )
        == HELD_OUT
    )
    # Mixed inputs whose projected series is another one still fit this one.
    other_population = replace(
        inputs,
        vintage=MIXED,
        population_series="synthetic.population.forecast",
        forecast_series=frozenset({"synthetic.population.forecast"}),
    )
    assert amount_role(other_population) == TARGETED
    assert other_population.described()["forecast"] == ["synthetic.population.forecast"]
    with pytest.raises(BackcastInputError, match="must name their projected"):
        replace(inputs, vintage=MIXED)
    with pytest.raises(BackcastInputError, match="Realized inputs are outturns"):
        replace(inputs, forecast_series=frozenset({SYNTHETIC}))
    with pytest.raises(BackcastInputError, match="no input carries"):
        replace(inputs, vintage=MIXED, forecast_series=frozenset({"absent"}))


def test_static_aging_fitted_to_target_levels_does_not_target_cell_growth():
    """With anchor="projection" static aging fits the target year's cell
    levels, so a cell count's growth carries the frame's base-year gap and is
    evidence, not a fit."""
    frame, inputs, actuals = _small_case()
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
    result = _run(frame, inputs, actuals, methods=(STATIC, levels))
    fitted = _row(result, "static_aging", OLD.name, COUNT)
    assert fitted["role"] == TARGETED
    assert abs(fitted["log_growth_error"]) < 0.01
    # Fitting target-year levels carries the 10% base gap into the growth.
    held = _row(result, "static_aging_levels", OLD.name, COUNT)
    assert held["role"] == HELD_OUT
    assert held["log_growth_error"] == pytest.approx(math.log(1.1), abs=0.01)


def test_a_margin_set_from_several_sources_names_a_series_per_margin():
    margin = ProjectionMethod(
        name="margins",
        project=_carry_forward,
        reweights_to=("age", "is_female", "receives_benefit"),
        cell_series={
            ("age", "is_female"): "census.like",
            ("receives_benefit",): "ssa.like",
        },
    )
    frame, inputs, _ = _small_case()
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
    assert _row(result, method.name, OLD.name, COUNT)["role"] == TARGETED
    assert _row(result, method.name, "recipient_cells", COUNT)["role"] == TARGETED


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
        Actual("other", year, "calendar_year", {COUNT: 10.0}, SOURCE, series=SYNTHETIC)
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
