"""Behavioral contracts for the static-aging backcast harness.

Synthetic frames only. Each case builds actuals whose true growth is known,
so the scorecard's verdict can be checked against arithmetic:

* a demographic shift that uniform growth misses and reweighting recovers;
* recipient growth within demographic cells, which a demographics-only
  reweight leaves to the amount factor (right total, low count, high
  average), and which an added recipient margin recovers;
* fail-closed refusals: a missing actual, a year mismatch, a period-type
  mismatch, a method that does not stamp its year.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from microcosm.calibrate.backcast import (
    AMOUNT,
    AVERAGE,
    COUNT,
    HELD_OUT,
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
        records.append(Actual(quantity.name, BASE, period, base_values, SOURCE))
        records.append(Actual(quantity.name, TARGET, period, target_values, SOURCE))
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
    }
    recipients = Quantity(
        name="benefit_recipients",
        family="synthetic",
        entity="person",
        metrics=(COUNT, AMOUNT, AVERAGE),
        amount_columns=("benefit",),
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
        epochs=600,
        max_weight_ratio=3.0,
    )
    result = backcast(
        frame,
        base_year=BASE,
        target_year=TARGET,
        methods=(STATIC, with_margin),
        inputs=inputs,
        quantities=(recipients,),
        actuals=_actuals(frame, (recipients,), growth),
    )
    amount = _row(result, "static_aging", "benefit_recipients", AMOUNT)
    count = _row(result, "static_aging", "benefit_recipients", COUNT)
    average = _row(result, "static_aging", "benefit_recipients", AVERAGE)
    assert amount["growth_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert count["growth_ratio"] == pytest.approx(1 / 1.20, abs=0.01)
    assert average["growth_ratio"] == pytest.approx(1.20, abs=0.01)
    assert count["role"] == average["role"] == HELD_OUT

    # The margin set passed in recovers both, and the count it fitted is
    # tagged as targeted rather than counted as evidence.
    count = _row(result, "static_aging_recipient_margin", "benefit_recipients", COUNT)
    average = _row(
        result, "static_aging_recipient_margin", "benefit_recipients", AVERAGE
    )
    assert abs(count["log_growth_error"]) < 0.01
    assert abs(average["log_growth_error"]) < 0.01
    assert count["role"] == TARGETED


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
    markdown = backcast_markdown(result)
    assert "## Summary (held-out rows)" in markdown
    assert "| static_aging | count |" in markdown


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
        Actual(RECIPIENTS.name, year, "calendar_year", {COUNT: 1.0}, SOURCE)
        for year in (BASE, TARGET)
    ]
    with pytest.raises(BackcastInputError, match="lacks"):
        _run(frame, inputs, actuals, quantities=(RECIPIENTS,))


def test_refuses_a_period_type_that_changes_between_years():
    frame, inputs, actuals = _small_case()
    mixed = [
        a
        if a.year == BASE
        else Actual(a.quantity, a.year, "fiscal_year", a.values, a.source)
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
    actual = Actual(OLD.name, BASE, "calendar_year", {COUNT: 1.0}, SOURCE)
    with pytest.raises(BackcastInputError, match="Two actuals"):
        ActualSet([actual, actual])
    with pytest.raises(BackcastInputError, match="sha256"):
        Source(url=SOURCE.url, retrieved="2026-12-07", sha256="abc", locator="t")
    with pytest.raises(BackcastInputError, match="https"):
        Source(url="http://x.gov", retrieved="2026-12-07", sha256="0" * 64, locator="t")
    with pytest.raises(BackcastInputError, match="ISO date"):
        Source(url=SOURCE.url, retrieved="Dec 7", sha256="0" * 64, locator="t")
    with pytest.raises(BackcastInputError, match="non-finite"):
        Actual(OLD.name, BASE, "calendar_year", {COUNT: math.nan}, SOURCE)


def test_actual_derives_an_average_from_amount_and_count():
    actual = Actual("q", BASE, "calendar_year", {COUNT: 4.0, AMOUNT: 10.0}, SOURCE)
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
