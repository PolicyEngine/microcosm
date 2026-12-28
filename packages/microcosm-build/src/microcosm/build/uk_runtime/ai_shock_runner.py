"""End-to-end driver for ESRI-style UK AI shock scenario analysis.

Pipeline (frozen result dataclasses, lazy ``policyengine_uk`` imports behind
the ``uk`` extra, JSON/CSV writers):

1. Load a PolicyEngine-UK single-year H5 dataset
   (:func:`_load_uk_dataset`).
2. Extract the person shock table (age, employment/self-employment income,
   interest/dividend income, person weight) from a baseline simulation and
   attach AI exposure — either draws from
   :mod:`~microcosm.build.uk_runtime.exposure_imputation`, or the zero-model
   crosswalk baseline via
   :func:`~microcosm.build.uk_runtime.ai_exposure.exposure_for_major_group`
   from an observed ``soc_major_group`` column (FRS ``1000``-``9000``
   coding, normalised with
   :func:`~microcosm.build.uk_runtime.frs_occupation.frs_major_group_to_digit`).
3. Run scenarios — the :data:`~microcosm.build.uk_runtime.ai_shock_scenarios.PRESETS`
   and/or a 50-point grid on ESRI JR16's axes (:func:`build_scenario_grid`:
   employment loss 1-10% crossed with wage +1-5%, the +0.4pp capital-return
   shock always on) — through
   :func:`~microcosm.build.uk_runtime.ai_shock_scenarios.run_scenario_draws`.

   **Groups.** Job losses are allocated across the ``occupation_group`` given
   to the runner. JR16 uses two-digit occupations; the FRS file holds only
   the nine major groups, so those are used when they are all there is. Scores
   given without any group fall back to exposure quintiles.

   **Draws.** Who loses a job is random within a group, and JR16 (section
   3.4) averages its *results* over 50 draws. So steps 4 and 5 run once per
   draw and the outcomes are averaged, one tax-benefit simulation per draw. A
   single draw can be asked for by index. Results and exports say which.
4. Write the shocked person table back into a fresh ``policyengine_uk``
   Simulation with ``set_input``: ``employment_income`` (zero for displaced,
   complementarity-graded uplift for the rest) and every stream in
   :data:`~microcosm.build.uk_runtime.ai_shock_scenarios.DEFAULT_CAPITAL_COLUMNS`
   (capital-return uplift).

   **The lost job's other inputs.** :func:`lost_job_inputs` clears the inputs
   that only the lost job explains: its hours, employee and salary-sacrifice
   pension contributions, employer contributions, employment expenses,
   statutory sick and parental pay, company car, and reported student loan
   repayments. Reported contributory JSA goes too, because it lasts six months
   and ESRI treat displaced workers as unemployed for more than nine.
   Contributory ESA stays: it follows from illness, not from the lost job.
   Personal pension contributions, childcare spending and every other income
   stay as reported.

   **Mixed employment.** A displaced person with self-employment profit keeps
   the business and loses the employee job. The data hold one hours total, so
   they keep the share of it that self-employment profit was of their
   pre-shock earnings, and their status becomes self-employed (full-time from
   30 hours a week) instead of unemployed.

   **Displaced-worker expressibility note.** ESRI treat displaced workers as
   long-term unemployed. PolicyEngine-UK exposes ``employment_status`` as an
   input enum (set to ``UNEMPLOYED`` for displaced persons here), but the
   full ESRI contract — 9+ months unemployed, contributory benefits
   exhausted — is **only partially expressible**: PE-UK models entitlement
   from current-period inputs and does not carry an unemployment-duration
   input. The runner stands in for JSA exhaustion by clearing the reported
   award, and records in the result whether the status input was accepted
   (``employment_status_applied``); benefit-exhaustion nuances beyond that
   are a documented scope limitation.
5. Compute deltas versus baseline.

   * **Overall only:** Exchequer cost (change in ``gov_balance``), poverty
     rates (BHC and AHC, as the installed PE-UK model exposes them), and the
     Gini of equivalised household disposable income.
   * **By baseline income decile and by age band:** mean equivalised household
     income before and after, its change, and the weighted population. There
     is no fiscal, poverty or Gini split by decile or age. Decile rows are the
     JR16 replication view, with deciles fixed at their baseline assignment;
     age rows are the extension, using
     :data:`~microcosm.build.uk_runtime.ai_shock_scenarios.AGE_BANDS`, and
     leave out under-16s.

Everything summary-mathematical (:func:`gini`, :func:`weighted_mean`,
:func:`decile_ids`, :func:`decile_deltas`, :func:`age_band_deltas`,
:func:`build_scenario_grid`, the dataclasses and writers) is a pure function
importable and unit-testable without ``policyengine_uk`` installed or real
data; only :func:`run_ai_shock_analysis` / :func:`run_grid` touch the engine.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.ai_shock_scenarios import (
    AGE_BANDS,
    DEFAULT_CAPITAL_COLUMNS,
    DEFAULT_WEIGHT_COLUMN,
    DISPLACED_COLUMN,
    EMPLOYMENT_INCOME_COLUMN,
    OCCUPATION_GROUP_COLUMN,
    PRESETS,
    SELF_EMPLOYMENT_INCOME_COLUMN,
    ShockScenario,
    _employed_mask,
    rank_tolerance,
    require_finite_for_employees,
    run_scenario_draws,
)
from microcosm.build.uk_runtime.weekly_annualisation import WEEKS_IN_YEAR

__all__ = [
    "AgeBandDelta",
    "DecileDelta",
    "GRID_CAPITAL_RETURN_INCREASE",
    "GRID_DISPLACEMENT_RATES",
    "GRID_WAGE_UPLIFTS",
    "PopulationMetrics",
    "ScenarioResult",
    "age_band_deltas",
    "build_scenario_grid",
    "decile_deltas",
    "decile_ids",
    "gini",
    "lost_job_inputs",
    "run_ai_shock_analysis",
    "run_grid",
    "scenario_result_from_dict",
    "status_after_lost_job",
    "weighted_mean",
    "write_grid_csv",
    "write_grid_json",
]


def _load_uk_dataset(path: str | Path) -> Any:
    """Load a PolicyEngine-UK single-year H5 dataset lazily."""

    try:
        from policyengine_uk.data import UKSingleYearDataset
    except ImportError as exc:  # pragma: no cover - exercised only with engine absent
        raise ImportError(
            "Loading a UK H5 dataset requires policyengine-uk. Install the "
            "UK engine before running the AI shock analysis on a file path."
        ) from exc
    return UKSingleYearDataset(file_path=str(path))


#: Default grid margins: employment displacement 1-10% crossed with wage
#: changes of +1-5%, in whole points; the +0.4pp return-to-capital shock is
#: always on. JR16's text counts these 50, but its Figures 4.5-4.7 plot 121:
#: 0-10% by 0-5% in half points, zero axes included.
GRID_DISPLACEMENT_RATES = tuple(rate / 100 for rate in range(1, 11))
GRID_WAGE_UPLIFTS = tuple(uplift / 100 for uplift in range(1, 6))
GRID_CAPITAL_RETURN_INCREASE = 0.004

#: Person-level inputs written back into the shocked simulation.
SHOCKED_INPUT_COLUMNS = (EMPLOYMENT_INCOME_COLUMN, *DEFAULT_CAPITAL_COLUMNS)

HOURS_COLUMN = "hours_worked"
STUDENT_LOAN_COLUMN = "student_loan_repayments"

#: Annual person inputs that only the lost job explains, zero once it goes.
#: ``hours_worked`` is handled apart, because a self-employed person's total
#: also covers their business. A zero list price means no company car.
LOST_JOB_COLUMNS = (
    "employee_pension_contributions",
    "pension_contributions_via_salary_sacrifice",
    "pension_contributions_via_bonus_sacrifice",
    "employer_pension_contributions",
    "employment_expenses",
    "statutory_sick_pay",
    "statutory_maternity_pay",
    "statutory_paternity_pay",
    "company_car_list_price",
    STUDENT_LOAN_COLUMN,
)

#: Reported contributory awards a displaced worker has used up. New-style JSA
#: is paid for up to 182 days, and ESRI JR16 section 3.4 treats displaced
#: workers as unemployed for more than nine months.
EXHAUSTED_AWARD_COLUMNS = ("jsa_contrib_reported",)

#: Weekly hours from which work counts as full time in ``employment_status``.
FULL_TIME_WEEKLY_HOURS = 30


# ----------------------------------------------------------------------
# Pure summary math (no engine, no data files)
# ----------------------------------------------------------------------


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean, 0.0 on zero total weight."""

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    total = float(weights.sum())
    return float((values * weights).sum() / total) if total else 0.0


def gini(
    values: Sequence[float] | np.ndarray, weights: Sequence[float] | np.ndarray
) -> float:
    """Weighted Gini coefficient of ``values``.

    Standard weighted formulation: sort by value, then
    ``G = 1 - 2 * sum(w_i * (S_i - y_i*w_i/2)) / (W * S_n)`` with ``S_i`` the
    cumulative weighted income. Returns 0.0 for empty/zero-mass input.

    Raises:
        ValueError: On mismatched lengths, non-finite entries, or negative
            weights.
    """

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.shape != weights.shape or values.ndim != 1:
        raise ValueError("values and weights must be 1-D arrays of equal length.")
    if not (np.isfinite(values).all() and np.isfinite(weights).all()):
        raise ValueError("values and weights must be finite.")
    if (weights < 0).any():
        raise ValueError("weights must be non-negative.")
    total_weight = float(weights.sum())
    if len(values) == 0 or total_weight == 0.0:
        return 0.0
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_values * sorted_weights)
    total_income = float(cumulative[-1])
    if total_income == 0.0:
        return 0.0
    # Trapezoid area under the weighted Lorenz curve.
    lorenz_mass = float(
        (sorted_weights * (cumulative - sorted_values * sorted_weights / 2.0)).sum()
    )
    return float(1.0 - 2.0 * lorenz_mass / (total_weight * total_income))


def decile_ids(
    income: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    n_quantiles: int = 10,
) -> np.ndarray:
    """Weighted decile assignment (1..``n_quantiles``) per record.

    Each record is placed by the lower edge of its cumulative weighted-income
    rank (so a heavy record spanning several decile boundaries reports in the
    lowest decile it touches). A rank within rounding error of a boundary
    counts as on it, so scaling every weight by one factor changes nothing.
    This is the *baseline* assignment used for the
    JR16 replication view — the shocked deltas are reported within these
    fixed deciles.

    Raises:
        ValueError: On empty input, non-finite entries, or non-positive
            total weight.
    """

    income = np.asarray(income, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if income.ndim != 1 or income.shape != weights.shape or len(income) == 0:
        raise ValueError("income and weights must be equal-length, non-empty 1-D.")
    if not (np.isfinite(income).all() and np.isfinite(weights).all()):
        raise ValueError("income and weights must be finite.")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("weights must be non-negative with positive total.")

    order = np.argsort(income, kind="stable")
    cumulative = np.cumsum(weights[order])
    lower_edge = (cumulative - weights[order]) / cumulative[-1]
    interior = np.arange(1, n_quantiles) / n_quantiles
    lower_edge = lower_edge + rank_tolerance(len(income))
    bands = np.searchsorted(interior, lower_edge, side="right") + 1
    out = np.empty(len(income), dtype=int)
    out[order] = bands
    return out


@dataclass(frozen=True)
class DecileDelta:
    """Per-baseline-income-decile change in mean equivalised income.

    Incomes only: fiscal, poverty and Gini changes are overall results, on
    :class:`ScenarioResult`.
    """

    decile: int
    baseline_mean_income: float
    shocked_mean_income: float
    mean_income_change: float
    weighted_population: float


@dataclass(frozen=True)
class AgeBandDelta:
    """Per-age-band change in mean equivalised income (the JR16 extension).

    Incomes only, as for :class:`DecileDelta`. The income is the household's,
    so a band also moves with the jobs of the people its members live with.
    """

    age_band: str
    baseline_mean_income: float
    shocked_mean_income: float
    mean_income_change: float
    weighted_population: float


def decile_deltas(
    baseline_income: np.ndarray,
    shocked_income: np.ndarray,
    weights: np.ndarray,
    *,
    deciles: np.ndarray | None = None,
) -> tuple[DecileDelta, ...]:
    """Mean-income deltas by baseline income decile (JR16 replication view).

    Deciles are computed on (or supplied fixed at) the *baseline* income, so
    a household displaced into a lower income still reports within its
    pre-shock decile — exactly the JR16 incidence table shape.
    """

    baseline_income = np.asarray(baseline_income, dtype=float)
    shocked_income = np.asarray(shocked_income, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if deciles is None:
        deciles = decile_ids(baseline_income, weights)
    deciles = np.asarray(deciles, dtype=int)
    out = []
    for decile in range(1, int(deciles.max()) + 1 if len(deciles) else 1):
        mask = deciles == decile
        base = weighted_mean(baseline_income[mask], weights[mask])
        shocked = weighted_mean(shocked_income[mask], weights[mask])
        out.append(
            DecileDelta(
                decile=decile,
                baseline_mean_income=base,
                shocked_mean_income=shocked,
                mean_income_change=shocked - base,
                weighted_population=float(weights[mask].sum()),
            )
        )
    return tuple(out)


def age_band_deltas(
    age: np.ndarray,
    baseline_income: np.ndarray,
    shocked_income: np.ndarray,
    weights: np.ndarray,
) -> tuple[AgeBandDelta, ...]:
    """Mean-income deltas by :data:`AGE_BANDS` (the extension beyond JR16)."""

    age = np.asarray(age, dtype=float)
    baseline_income = np.asarray(baseline_income, dtype=float)
    shocked_income = np.asarray(shocked_income, dtype=float)
    weights = np.asarray(weights, dtype=float)
    out = []
    for lower, upper in AGE_BANDS:
        if upper is None:
            label, mask = f"{lower}+", age >= lower
        else:
            label, mask = f"{lower}-{upper - 1}", (age >= lower) & (age < upper)
        base = weighted_mean(baseline_income[mask], weights[mask])
        shocked = weighted_mean(shocked_income[mask], weights[mask])
        out.append(
            AgeBandDelta(
                age_band=label,
                baseline_mean_income=base,
                shocked_mean_income=shocked,
                mean_income_change=shocked - base,
                weighted_population=float(weights[mask].sum()),
            )
        )
    return tuple(out)


def build_scenario_grid(
    *,
    displacement_rates: Sequence[float] = GRID_DISPLACEMENT_RATES,
    wage_uplifts: Sequence[float] = GRID_WAGE_UPLIFTS,
    capital_return_increase: float = GRID_CAPITAL_RETURN_INCREASE,
    n_draws: int = 50,
    seed: int = 0,
    youth_displacement_multiplier: float = 1.0,
) -> tuple[ShockScenario, ...]:
    """A scenario grid on ESRI JR16's axes as :class:`ShockScenario` objects.

    The 50 defaults are the positive whole-point subset of the grid JR16
    plots: employment displacement 1-10% crossed with wage changes +1-5%, the
    +0.4pp capital shock always on. JR16's Figures 4.5-4.7 show 121 points,
    because they add zero on both axes and half-point wage steps. For those,
    pass ``displacement_rates=[d / 100 for d in range(11)]`` and
    ``wage_uplifts=[w / 200 for w in range(11)]``.
    Scenario names encode the point, e.g. ``"grid_emp7pct_wage2.6pct"``.
    """

    def _pct(value: float) -> str:
        percent = value * 100
        return f"{percent:g}pct"

    return tuple(
        ShockScenario(
            name=f"grid_emp{_pct(displacement)}_wage{_pct(wage)}",
            displacement_rate=float(displacement),
            wage_uplift=float(wage),
            capital_return_increase=float(capital_return_increase),
            youth_displacement_multiplier=youth_displacement_multiplier,
            n_draws=n_draws,
            seed=seed,
        )
        for displacement in displacement_rates
        for wage in wage_uplifts
    )


# ----------------------------------------------------------------------
# Result dataclasses and writers (pure)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class PopulationMetrics:
    """One simulation's headline distributional metrics.

    ``poverty_rate_bhc``/``poverty_rate_ahc`` are None where the installed
    PolicyEngine-UK model does not define the corresponding poverty flag. Any
    other failure to calculate one is raised.
    """

    gov_balance: float
    poverty_rate_bhc: float | None
    poverty_rate_ahc: float | None
    gini_equivalised_income: float


@dataclass(frozen=True)
class ScenarioResult:
    """Baseline-versus-shock deltas for one AI shock scenario.

    ``exchequer_cost`` is ``baseline.gov_balance - shocked.gov_balance``: a
    positive number is a cost to the Exchequer.

    ``draw_index`` is None when the shocked outcomes are averaged over random
    selection draws, and the draw's number when they come from that draw
    alone. ``n_draws_simulated`` counts the simulations behind them (one when
    the scenario displaces nobody, since all draws are then the same). An
    averaged Gini or poverty rate is the mean of the draws' values, not the
    value for an average population. ``employment_status_applied`` is False
    only where the installed model has no such input.
    """

    scenario: str
    displacement_rate: float
    wage_uplift: float
    capital_return_increase: float
    baseline: PopulationMetrics
    shocked: PopulationMetrics
    exchequer_cost: float
    poverty_rate_change_bhc: float | None
    poverty_rate_change_ahc: float | None
    gini_change: float
    by_decile: tuple[DecileDelta, ...]
    by_age_band: tuple[AgeBandDelta, ...]
    employment_status_applied: bool
    shock_summary: Mapping[str, Any]
    draw_index: int | None
    n_draws_simulated: int

    @property
    def draw_label(self) -> str:
        """``"average"``, or the single draw's number, as exports show it."""

        return "average" if self.draw_index is None else str(self.draw_index)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict (round-trips via
        :func:`scenario_result_from_dict`)."""

        return asdict(self) | {"shock_summary": dict(self.shock_summary)}


def scenario_result_from_dict(payload: Mapping[str, Any]) -> ScenarioResult:
    """Rebuild a :class:`ScenarioResult` from :meth:`ScenarioResult.to_dict`.

    A payload written before results named their draw is a single draw, whose
    number its employment summary holds.
    """

    data = dict(payload)
    if "draw_index" not in data:
        employment = data["shock_summary"].get("employment", {})
        data |= {
            "draw_index": employment.get("returned_draw", 0),
            "n_draws_simulated": 1,
        }
    data["baseline"] = PopulationMetrics(**data["baseline"])
    data["shocked"] = PopulationMetrics(**data["shocked"])
    data["by_decile"] = tuple(DecileDelta(**row) for row in data["by_decile"])
    data["by_age_band"] = tuple(AgeBandDelta(**row) for row in data["by_age_band"])
    return ScenarioResult(**data)


def _overall_rows(results: Sequence[ScenarioResult]) -> list[dict[str, Any]]:
    return [
        {
            "scenario": result.scenario,
            "draw": result.draw_label,
            "n_draws_simulated": result.n_draws_simulated,
            "displacement_rate": result.displacement_rate,
            "wage_uplift": result.wage_uplift,
            "capital_return_increase": result.capital_return_increase,
            "exchequer_cost": result.exchequer_cost,
            "poverty_rate_change_bhc": result.poverty_rate_change_bhc,
            "poverty_rate_change_ahc": result.poverty_rate_change_ahc,
            "gini_change": result.gini_change,
            "baseline_gini": result.baseline.gini_equivalised_income,
            "shocked_gini": result.shocked.gini_equivalised_income,
            "employment_status_applied": result.employment_status_applied,
        }
        for result in results
    ]


def write_grid_json(
    results: Sequence[ScenarioResult],
    path: str | Path,
) -> None:
    """Write full scenario results (deciles, age bands, summaries) as JSON."""

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps([result.to_dict() for result in results], indent=2, sort_keys=True)
    )


def write_grid_csv(
    results: Sequence[ScenarioResult],
    output_dir: str | Path,
    *,
    prefix: str = "ai_shock",
) -> dict[str, Path]:
    """Write overall / by-decile / by-age-band CSVs.

    Every row's ``draw`` is ``average`` or the number of the single draw. The
    decile and age files hold incomes only; fiscal, poverty and Gini changes
    are in the overall file.

    Returns the written paths keyed ``overall``, ``by_decile``,
    ``by_age_band``.
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "overall": out / f"{prefix}_overall.csv",
        "by_decile": out / f"{prefix}_by_decile.csv",
        "by_age_band": out / f"{prefix}_by_age_band.csv",
    }
    pd.DataFrame(_overall_rows(results)).to_csv(paths["overall"], index=False)
    pd.DataFrame(
        [
            {"scenario": result.scenario, "draw": result.draw_label, **asdict(row)}
            for result in results
            for row in result.by_decile
        ]
    ).to_csv(paths["by_decile"], index=False)
    pd.DataFrame(
        [
            {"scenario": result.scenario, "draw": result.draw_label, **asdict(row)}
            for result in results
            for row in result.by_age_band
        ]
    ).to_csv(paths["by_age_band"], index=False)
    return paths


# ----------------------------------------------------------------------
# Engine-facing pipeline (lazy policyengine_uk imports; `uk` extra)
# ----------------------------------------------------------------------

#: Person-level columns the shock table is built from (plus the weight): what
#: the shocks scale, and what a lost job clears.
_BASELINE_PERSON_VARIABLES = (
    "age",
    EMPLOYMENT_INCOME_COLUMN,
    SELF_EMPLOYMENT_INCOME_COLUMN,
    *DEFAULT_CAPITAL_COLUMNS,
    HOURS_COLUMN,
    *LOST_JOB_COLUMNS,
    *EXHAUSTED_AWARD_COLUMNS,
)


def _default_simulation_factory(dataset: Any) -> Any:
    try:
        from policyengine_uk import Microsimulation
    except ImportError as exc:  # pragma: no cover - engine-absent path
        raise ImportError(
            "AI shock analysis requires policyengine-uk. Install the UK "
            "engine (the `uk` extra) before calling run_ai_shock_analysis()."
        ) from exc
    return Microsimulation(dataset=dataset)


def _values(result: Any) -> np.ndarray:
    if hasattr(result, "values"):
        return np.asarray(result.values)
    return np.asarray(result)


def _calculate(sim: Any, variable: str, period: int | str, map_to: str) -> np.ndarray:
    return _values(sim.calculate(variable, period=period, map_to=map_to)).astype(float)


def _has_variable(sim: Any, variable: str) -> bool:
    """Whether the simulation's model defines ``variable``."""

    return variable in sim.tax_benefit_system.variables


def _poverty_rate(
    sim: Any, variable: str, period: int | str, weights: np.ndarray
) -> float | None:
    """Person-weighted poverty rate, or None if the model lacks the flag."""

    if not _has_variable(sim, variable):
        return None
    return weighted_mean(_calculate(sim, variable, period, "person"), weights)


def _population_metrics(
    sim: Any,
    period: int | str,
    *,
    person_weights: np.ndarray,
    household_weights: np.ndarray,
) -> tuple[PopulationMetrics, np.ndarray]:
    """Headline metrics plus person-level equivalised household income."""

    gov_balance = float(
        (_calculate(sim, "gov_balance", period, "household") * household_weights).sum()
    )
    equivalised_household = _calculate(
        sim, "equiv_household_net_income", period, "household"
    )
    equivalised_person = _calculate(sim, "equiv_household_net_income", period, "person")
    metrics = PopulationMetrics(
        gov_balance=gov_balance,
        poverty_rate_bhc=_poverty_rate(sim, "in_poverty_bhc", period, person_weights),
        poverty_rate_ahc=_poverty_rate(sim, "in_poverty_ahc", period, person_weights),
        gini_equivalised_income=gini(equivalised_household, household_weights),
    )
    return metrics, equivalised_person


def lost_job_inputs(
    persons: pd.DataFrame, displaced: np.ndarray
) -> dict[str, np.ndarray]:
    """Person inputs once the displaced lose their employee job.

    See "The lost job's other inputs" and "Mixed employment" in the module
    docstring for what is cleared, what stays, and why.

    Args:
        persons: The *pre-shock* person table (the hours split needs the wage
            the job paid).
        displaced: Boolean mask of the persons who lose their job.

    Returns:
        The full column for each of :data:`HOURS_COLUMN`,
        :data:`LOST_JOB_COLUMNS` and :data:`EXHAUSTED_AWARD_COLUMNS` present in
        ``persons``; everyone not displaced keeps their value.
    """

    displaced = np.asarray(displaced, dtype=bool)
    inputs: dict[str, np.ndarray] = {}
    for column in (*LOST_JOB_COLUMNS, *EXHAUSTED_AWARD_COLUMNS):
        if column in persons.columns:
            inputs[column] = np.where(
                displaced, 0.0, persons[column].to_numpy(dtype=float)
            )
    if HOURS_COLUMN in persons.columns:
        wage = persons[EMPLOYMENT_INCOME_COLUMN].to_numpy(dtype=float)
        profit = persons[SELF_EMPLOYMENT_INCOME_COLUMN].to_numpy(dtype=float)
        profit = np.maximum(profit, 0.0)
        earnings = wage + profit
        kept = np.divide(
            profit, earnings, out=np.zeros_like(profit), where=earnings > 0.0
        )
        hours = persons[HOURS_COLUMN].to_numpy(dtype=float)
        inputs[HOURS_COLUMN] = np.where(displaced, hours * kept, hours)
    return inputs


def status_after_lost_job(
    status: np.ndarray,
    *,
    displaced: np.ndarray,
    self_employment_income: np.ndarray,
    hours_worked: np.ndarray,
) -> np.ndarray:
    """``employment_status`` members once the displaced lose their job.

    ``hours_worked`` is annual and already net of the lost job (from
    :func:`lost_job_inputs`). A displaced person with self-employment profit
    becomes self-employed, anyone else displaced becomes unemployed, and
    everyone else keeps their status.
    """

    full_time = np.asarray(hours_worked) >= FULL_TIME_WEEKLY_HOURS * WEEKS_IN_YEAR
    after = np.where(
        np.asarray(self_employment_income) > 0.0,
        np.where(full_time, "FT_SELF_EMPLOYED", "PT_SELF_EMPLOYED"),
        "UNEMPLOYED",
    )
    return np.where(displaced, after, np.asarray(status).astype(str)).astype(object)


def _apply_shocked_inputs(
    sim: Any,
    persons: pd.DataFrame,
    shocked: pd.DataFrame,
    status: np.ndarray | None,
    period: int | str,
) -> bool:
    """Write the shocked person table into ``sim`` via ``set_input``.

    Sets the income inputs, clears the displaced persons' lost-job inputs
    (:func:`lost_job_inputs`), then sets their ``employment_status``
    (PE-UK's employment-status input enum; ``status`` holds the baseline
    members, or None where the model has no such variable). Returns whether
    the model has the status input — see the module docstring's
    expressibility note. An error while setting it is raised.
    """

    for column in SHOCKED_INPUT_COLUMNS:
        if column in shocked.columns:
            sim.set_input(column, period, shocked[column].to_numpy(dtype=float))
    displaced = shocked[DISPLACED_COLUMN].to_numpy(dtype=bool)
    if not displaced.any():
        return status is not None
    job_inputs = lost_job_inputs(persons, displaced)
    for column, values in job_inputs.items():
        # The engine works out repayments from pay unless the data report them.
        # Writing them would then freeze everyone's at the pre-shock amount.
        if column == STUDENT_LOAN_COLUMN and not (
            sim.get_holder(column).get_known_periods()
        ):
            continue
        if not np.array_equal(values, persons[column].to_numpy(dtype=float)):
            sim.set_input(column, period, values)
    if status is None:
        return False
    sim.set_input(
        "employment_status",
        period,
        status_after_lost_job(
            status,
            displaced=displaced,
            self_employment_income=persons[SELF_EMPLOYMENT_INCOME_COLUMN].to_numpy(),
            hours_worked=job_inputs[HOURS_COLUMN],
        ),
    )
    return True


def _mean_metrics(metrics: Sequence[PopulationMetrics]) -> PopulationMetrics:
    """Field-by-field mean; None where the model lacks the measure."""

    means = {}
    for field in fields(PopulationMetrics):
        values = [getattr(item, field.name) for item in metrics]
        means[field.name] = None if None in values else float(np.mean(values))
    return PopulationMetrics(**means)


def _mean_wage_summary(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The wage shock's summary with its amounts averaged over draws.

    The recipients are the people who keep their jobs, so counts and amounts
    differ by draw. A flag is set if any draw set it.
    """

    first = summaries[0]
    out: dict[str, Any] = {}
    for key, value in first.items():
        values = [summary[key] for summary in summaries]
        if isinstance(value, Mapping):
            out[key] = _mean_wage_summary(values)
        elif isinstance(value, bool):
            out[key] = any(values)
        elif isinstance(value, str):
            out[key] = value
        else:
            out[key] = float(np.mean(values))
    return out


def run_ai_shock_analysis(
    dataset: Any | str | Path,
    scenario: ShockScenario | str,
    *,
    exposure: Sequence[float] | np.ndarray | pd.Series | None = None,
    soc_major_group: Sequence[float] | np.ndarray | pd.Series | None = None,
    occupation_group: Sequence[Any] | np.ndarray | pd.Series | None = None,
    complementarity: Sequence[float] | np.ndarray | pd.Series | None = None,
    period: int | str | None = None,
    draw_index: int | None = None,
    simulation_factory: Callable[[Any], Any] | None = None,
) -> ScenarioResult:
    """Run one AI shock scenario end-to-end against a UK H5 dataset.

    By default the shocked population is simulated once for each of the
    scenario's ``n_draws`` selection draws and the outcomes are averaged, as
    JR16 does (section 3.4). That is ``n_draws`` tax-benefit simulations (50
    in the presets and the grid) plus the baseline. Pass ``draw_index`` for a
    quick look at one draw, or a scenario with fewer draws.

    Args:
        dataset: A ``UKSingleYearDataset`` (or its H5 path; loaded via
            :func:`_load_uk_dataset`).
        scenario: A :class:`ShockScenario` or a preset name from
            :data:`~microcosm.build.uk_runtime.ai_shock_scenarios.PRESETS`.
        exposure: One AI-exposure score (C-AIOE) per person, e.g. QRF draws
            from :mod:`~microcosm.build.uk_runtime.exposure_imputation`. When
            omitted, ``soc_major_group`` must be given and the zero-model
            crosswalk baseline
            (:func:`~microcosm.build.uk_runtime.ai_exposure.exposure_for_major_group`)
            is used. Persons outside the labour shocks (children, anyone
            without a wage) may be NaN; an eligible employee may not.
        soc_major_group: Observed major groups, as FRS codes
            (``1000``-``9000``; see
            :mod:`~microcosm.build.uk_runtime.frs_occupation`) or as the names
            in a Microcosm release's ``soc2020_major_group``, used to derive
            exposure — and complementarity, when not supplied — from the
            shipped crosswalk. Without ``occupation_group``, the nine groups
            also allocate the job losses, even when ``exposure`` is given, so
            an eligible employee must then have one.

            Survey data can hold a few employees with no recorded occupation.
            The run refuses them rather than guess. To keep them, choose their
            scores and pass ``exposure``, ``complementarity`` and
            ``occupation_group`` for everyone; a label of their own, such as
            ``"missing"``, is a valid group.
        occupation_group: One occupation group per person for allocating job
            losses (eq 3.4), of any label type; JR16 uses two-digit
            occupations, which a Microcosm release carries as
            ``soc2020_sub_major_group``. Its ``"NONE"`` (no occupation) counts
            as a label like any other. An eligible employee must have one.
            Without this and ``soc_major_group``, exposure quintiles stand in.
            In groups with few records, light-weight workers lose jobs more often than heavy
            ones, though the group's expected loss is right (see
            ``_draw_displaced`` in
            :mod:`~microcosm.build.uk_runtime.ai_shock_scenarios`).
        complementarity: Optional per-person theta for the eq 3.5 wage
            distribution; the scenario falls back per
            :mod:`~microcosm.build.uk_runtime.ai_shock_scenarios`.
        period: Simulation period; inferred from the dataset when omitted.
        draw_index: Simulate this employment-shock draw alone. None (the
            default) averages the outcomes over all draws.
        simulation_factory: Override for tests; defaults to
            ``policyengine_uk.Microsimulation``.

    Returns:
        A frozen :class:`ScenarioResult`.
    """

    dataset_obj = (
        _load_uk_dataset(dataset) if isinstance(dataset, (str, Path)) else dataset
    )
    run_period = _infer_period(dataset_obj, period)
    factory = simulation_factory or _default_simulation_factory

    baseline_sim = factory(dataset_obj)
    person_weights = _calculate(baseline_sim, "person_weight", run_period, "person")
    household_weights = _calculate(
        baseline_sim, "household_weight", run_period, "household"
    )
    persons = pd.DataFrame(
        {
            variable: _calculate(baseline_sim, variable, run_period, "person")
            for variable in _BASELINE_PERSON_VARIABLES
        }
    )
    persons[DEFAULT_WEIGHT_COLUMN] = person_weights
    persons = _attach_exposure_columns(
        persons,
        exposure=exposure,
        soc_major_group=soc_major_group,
        occupation_group=occupation_group,
        complementarity=complementarity,
    )

    baseline_metrics, baseline_equivalised = _population_metrics(
        baseline_sim,
        run_period,
        person_weights=person_weights,
        household_weights=household_weights,
    )
    age = persons["age"].to_numpy(dtype=float)

    status = (
        _values(baseline_sim.calculate("employment_status", period=run_period))
        if _has_variable(baseline_sim, "employment_status")
        else None
    )

    draw_metrics: list[PopulationMetrics] = []
    wage_summaries: list[dict[str, Any]] = []
    # Deciles and age bands are fixed at baseline and their rows are means, so
    # averaging each person's income first gives the average of the rows.
    income_sum = np.zeros(len(persons))
    for shocked_table, shock_summary in run_scenario_draws(
        persons,
        scenario,
        draw_indices=None if draw_index is None else (draw_index,),
    ):
        shocked_sim = factory(dataset_obj)
        employment_status_applied = _apply_shocked_inputs(
            shocked_sim, persons, shocked_table, status, run_period
        )
        metrics, equivalised = _population_metrics(
            shocked_sim,
            run_period,
            person_weights=person_weights,
            household_weights=household_weights,
        )
        draw_metrics.append(metrics)
        wage_summaries.append(shock_summary["wage"])
        income_sum += equivalised
    n_simulated = len(draw_metrics)
    shocked_metrics = _mean_metrics(draw_metrics)
    shocked_equivalised = income_sum / n_simulated
    if draw_index is None:
        shock_summary["employment"]["returned_draw"] = None
        shock_summary["wage"] = _mean_wage_summary(wage_summaries)

    scenario_name = str(shock_summary["scenario"])
    parameters = shock_summary["parameters"]
    return ScenarioResult(
        scenario=scenario_name,
        displacement_rate=float(parameters["displacement_rate"]),
        wage_uplift=float(parameters["wage_uplift"]),
        capital_return_increase=float(parameters["capital_return_increase"]),
        baseline=baseline_metrics,
        shocked=shocked_metrics,
        exchequer_cost=baseline_metrics.gov_balance - shocked_metrics.gov_balance,
        poverty_rate_change_bhc=_optional_delta(
            baseline_metrics.poverty_rate_bhc, shocked_metrics.poverty_rate_bhc
        ),
        poverty_rate_change_ahc=_optional_delta(
            baseline_metrics.poverty_rate_ahc, shocked_metrics.poverty_rate_ahc
        ),
        gini_change=shocked_metrics.gini_equivalised_income
        - baseline_metrics.gini_equivalised_income,
        by_decile=decile_deltas(
            baseline_equivalised, shocked_equivalised, person_weights
        ),
        by_age_band=age_band_deltas(
            age, baseline_equivalised, shocked_equivalised, person_weights
        ),
        employment_status_applied=employment_status_applied,
        shock_summary=shock_summary,
        draw_index=draw_index,
        n_draws_simulated=n_simulated,
    )


def run_grid(
    dataset: Any | str | Path,
    scenarios: Sequence[ShockScenario | str] | None = None,
    *,
    output_dir: str | Path | None = None,
    **kwargs: Any,
) -> tuple[ScenarioResult, ...]:
    """Run many scenarios (default: presets plus :func:`build_scenario_grid`).

    Loads the dataset once and forwards ``kwargs`` (exposure attachment,
    period, factory, ...) to :func:`run_ai_shock_analysis` per scenario.

    Outcomes are averaged over each scenario's draws, so the default run is
    54 scenarios of 50 simulations each. Pass ``draw_index`` for one draw per
    scenario, or scenarios with fewer ``n_draws``.

    With ``output_dir`` set, writes the JSON and CSV outputs via
    :func:`write_grid_json` / :func:`write_grid_csv`.
    """

    dataset_obj = (
        _load_uk_dataset(dataset) if isinstance(dataset, (str, Path)) else dataset
    )
    if scenarios is None:
        scenarios = (*PRESETS.values(), *build_scenario_grid())
    results = tuple(
        run_ai_shock_analysis(dataset_obj, scenario, **kwargs) for scenario in scenarios
    )
    if output_dir is not None:
        write_grid_json(results, Path(output_dir) / "ai_shock_results.json")
        write_grid_csv(results, output_dir)
    return results


def _optional_delta(baseline: float | None, shocked: float | None) -> float | None:
    if baseline is None or shocked is None:
        return None
    return shocked - baseline


def _infer_period(dataset: Any, period: int | str | None) -> int | str:
    if period is not None:
        return period
    for attr in ("time_period", "fiscal_year", "default_calculation_period"):
        value = getattr(dataset, attr, None)
        if value is not None:
            return value
    raise ValueError("period is required when it cannot be inferred from the dataset.")


def _attach_exposure_columns(
    persons: pd.DataFrame,
    *,
    exposure: Any,
    soc_major_group: Any,
    complementarity: Any,
    occupation_group: Any = None,
) -> pd.DataFrame:
    """Attach the scores and, where known, the groups that allocate losses.

    Adds ``ai_exposure``, ``ai_complementarity`` when derivable, and
    ``occupation_group`` from the argument or else from the major groups.
    """

    persons = persons.copy()
    if exposure is None and soc_major_group is None:
        raise ValueError(
            "Provide either per-person exposure scores (e.g. QRF draws from "
            "exposure_imputation) or the observed soc_major_group column "
            "(frs_occupation) to derive them from the crosswalk."
        )
    if exposure is not None:
        persons["ai_exposure"] = np.asarray(exposure, dtype=float)
    employed = _employed_mask(persons).to_numpy()
    groups_defaulted = False
    if soc_major_group is not None:
        from microcosm.build.uk_runtime.ai_exposure import exposure_for_major_group
        from microcosm.build.uk_runtime.frs_occupation import frs_major_group_to_digit

        digits = frs_major_group_to_digit(np.asarray(soc_major_group))
        coded = np.array([digit is not None for digit in digits], dtype=bool)

        def lookup(measure: str) -> np.ndarray:
            # Persons without a group stay NaN and in the table; only the
            # coded ones are looked up, so a child raises no match warning.
            scores = np.full(len(digits), np.nan)
            scores[coded] = exposure_for_major_group(digits[coded], measure)
            return scores

        if (employed & ~coded).any() and (exposure is None or complementarity is None):
            # No counts in the message: the rows can be licensed microdata.
            raise ValueError(
                "'soc_major_group' is missing or invalid for at least one "
                "eligible employee (aged 16+ with positive employment_income), "
                "so the crosswalk has no score for them. To keep them, choose "
                "their scores and pass 'exposure', 'complementarity' and "
                "'occupation_group' for everyone; a label of their own, such as "
                "'missing', is a valid group."
            )
        if occupation_group is None:
            occupation_group = digits
            groups_defaulted = True
        if exposure is None:
            persons["ai_exposure"] = lookup("c_aioe")
        if complementarity is None:
            persons["ai_complementarity"] = lookup("complementarity")
    if complementarity is not None:
        persons["ai_complementarity"] = np.asarray(complementarity, dtype=float)
    if occupation_group is not None:
        persons[OCCUPATION_GROUP_COLUMN] = np.asarray(occupation_group)
    for column in ("ai_exposure", "ai_complementarity"):
        if column in persons.columns:
            require_finite_for_employees(
                persons[column].to_numpy(dtype=float), employed, column
            )
    if groups_defaulted and (employed & ~coded).any():
        # No counts in the message: the rows can be licensed microdata.
        raise ValueError(
            "'soc_major_group' allocates the job losses when no "
            "'occupation_group' is passed, and it is missing or invalid for at "
            "least one eligible employee (aged 16+ with positive "
            "employment_income). Pass 'occupation_group', or leave out "
            "'soc_major_group' to use exposure quintiles (then pass "
            "'complementarity' too, if wage gains should follow it)."
        )
    return persons
