"""Reform validation: score policy reforms on the calibrated dataset and
compare the budget effect to the authority's (JCT's) official score.

Each row in ``reform_validation.json`` says whether it trained the weights.

* In-sample reforms help fit the weights.
* Scored-only JCT comparisons use the measured reform effect with zero weight.
* Other rows cover separate checks, including the provisions in
  ``obbba_reforms.json``.

The simulation is isolated behind an injected ``simulate`` callable so the
payload assembly is unit-testable without policyengine-us; the default factory
builds a ``Microsimulation`` over the freshly written release H5.
"""

from __future__ import annotations

import gc
import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from microcosm.build.us_runtime.fiscal_targets import (
    US_JCT_TAX_EXPENDITURE_REFORMS,
    SimpleTaxExpenditureReform,
)
from microcosm.calibrate.geography_constants import (
    US_STATE_POSTAL_TO_NUMERIC_FIPS,
)
from microcosm.frame.adapters.engine_release import release_engine_simulation

__all__ = [
    "REFORM_VALIDATION_SCHEMA_VERSION",
    "BaselineLevelSpec",
    "state_spm_poverty_level_specs",
    "ReformValidationSpec",
    "in_sample_reform_specs",
    "out_of_sample_reform_specs",
    "tax_expenditure_reform_specs",
    "soi_baseline_level_specs",
    "state_program_level_specs",
    "state_program_reform_specs",
    "state_reform_specs",
    "default_baseline_level_specs",
    "load_default_reform_specs",
    "reform_validation_payload",
    "write_reform_validation",
]

#: Schema version of reform_validation.json. The calibration-diagnostics
#: dashboard keys its reader on it; bump with any shape change.
REFORM_VALIDATION_SCHEMA_VERSION = 2

#: The budget effect of a reform is the weighted-sum change of this variable
#: between the reform and baseline simulations, unless a spec overrides it. For
#: income-tax provisions this is the simulated federal income-tax revenue change
#: — the quantity JCT scores (− = revenue loss / cost; + = revenue raised).
DEFAULT_BUDGET_MEASURE = "income_tax"


def _build_parameter_reform(parameter_changes: dict[str, Any]) -> Any:
    """The ``Reform.from_dict`` reform, carrying its parameter changes as its
    description (``post_export_requests.described_reform``)."""
    from policyengine_core.reforms import Reform

    # Imported here: post_export_requests imports ReformValidationSpec.
    from microcosm.build.us_runtime.post_export_requests import (
        ParameterChangesReform,
        described_reform,
    )

    reform = Reform.from_dict(parameter_changes, country_id="us")
    if not parameter_changes:
        return reform
    return described_reform(reform, ParameterChangesReform(parameter_changes))


@dataclass(frozen=True)
class ReformValidationSpec:
    """One reform to score on the dataset and compare to its JCT figure.

    Exactly one of ``neutralized_variable`` or ``parameter_changes`` defines
    the reform. The latter supplies a ``Reform.from_dict`` payload.
    """

    id: str
    name: str
    category: str
    in_sample: bool
    period: int
    # The published figure to compare against. None for provisions neither JCT
    # nor Treasury score (e.g. the regular standard deduction, which both treat
    # as baseline) — those rows publish the simulated magnitude with no error.
    jct_score: float | None
    jct_window: str
    jct_source: str
    jct_source_url: str
    jct_score_type: str = "conventional"
    # JCT's first full fiscal year (FY2027). FY2026 is a partial ramp year for
    # provisions effective 1/1/2026, so it understates the annual effect; the
    # dashboard shows this as the fairer like-for-like against calendar-year
    # microcosm liability.
    jct_score_fy2027: float | None = None
    budget_measure: str = DEFAULT_BUDGET_MEASURE
    description: str = ""
    neutralized_variable: str | list[str] | None = None
    parameter_changes: dict[str, Any] | None = None
    # How the budget effect is signed relative to the simulations. JCT scores a
    # *tax expenditure* as the revenue raised by repeal (reform − baseline, the
    # neutralize convention), but scores an *enacted provision* as the effect of
    # enacting it. OBBBA is already in the policyengine-us baseline, so its
    # provisions are validated by a counterfactual *revert* reform — there the
    # provision's effect is baseline − reform (JCT enactment sign).
    effect_direction: str = "reform_minus_baseline"
    scored_only: bool = False

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("ReformValidationSpec.id is required.")
        has_neutralize = bool(self.neutralized_variable)
        has_params = bool(self.parameter_changes)
        if has_neutralize == has_params:
            raise ValueError(
                f"{self.id}: provide exactly one of neutralized_variable or "
                "parameter_changes."
            )
        if self.effect_direction not in {
            "reform_minus_baseline",
            "baseline_minus_reform",
        }:
            raise ValueError(
                f"{self.id}: effect_direction must be 'reform_minus_baseline' or "
                "'baseline_minus_reform'."
            )

    def build_reform(self) -> Any:
        """Construct the policyengine reform object for this spec.

        Imports are lazy so the module (and its unit tests) load without
        policyengine-us installed. The reform carries this spec as its
        description (``post_export_requests.described_reform``).
        """
        from microcosm.build.us_runtime.post_export_requests import described_reform

        return described_reform(self._build_undescribed_reform(), self)

    def _build_undescribed_reform(self) -> Any:
        if self.neutralized_variable:
            from policyengine_core.reforms import Reform

            # A str neutralizes one variable; a list neutralizes each. The
            # list form exists for credits whose umbrella total is a derived
            # reporting variable the tax formula never reads (e.g. md_eitc =
            # md_refundable_eitc + md_non_refundable_eitc): repeal must
            # neutralize the components on the tax path, not the umbrella.
            variables = (
                [self.neutralized_variable]
                if isinstance(self.neutralized_variable, str)
                else list(self.neutralized_variable)
            )

            class _Neutralize(Reform):
                def apply(self) -> None:
                    for variable in variables:
                        self.neutralize_variable(variable)

            return _Neutralize

        return _build_parameter_reform(self.parameter_changes or {})


def _finite(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _is_obbba_spec(spec: ReformValidationSpec) -> bool:
    return (
        not spec.in_sample
        and spec.parameter_changes is not None
        and spec.category.strip().lower() == "obbba"
    )


def _merged_parameter_changes(specs: Iterable[ReformValidationSpec]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    owner: dict[str, str] = {}
    for spec in specs:
        for path, change in (spec.parameter_changes or {}).items():
            if path in merged and merged[path] != change:
                raise ValueError(
                    f"{spec.id}: OBBBA parameter path {path!r} conflicts with "
                    f"{owner[path]}."
                )
            merged[path] = change
            owner[path] = spec.id
    return merged


def in_sample_reform_specs(
    reforms: Iterable[SimpleTaxExpenditureReform] = US_JCT_TAX_EXPENDITURE_REFORMS,
    *,
    period: int,
    include_scored_only: bool = False,
) -> tuple[ReformValidationSpec, ...]:
    """JCT training rows and, on request, the comparisons measured with them."""
    specs: list[ReformValidationSpec] = []
    for reform in reforms:
        scored_only = bool(reform.scored_only_reason)
        if scored_only and not include_scored_only:
            continue
        specs.append(
            ReformValidationSpec(
                id=reform.target_name,
                name=reform.target_name,
                category="JCT tax expenditure",
                in_sample=not scored_only,
                scored_only=scored_only,
                description=reform.scored_only_reason,
                period=int(period),
                # The diagnostics supply the published score for both roles.
                jct_score=None,
                jct_window="annual",
                jct_source=reform.source
                or (
                    "JCT tax expenditure (comparison only)"
                    if scored_only
                    else "JCT tax-expenditure (calibration target)"
                ),
                jct_source_url="",
                budget_measure=reform.output_variable or DEFAULT_BUDGET_MEASURE,
                neutralized_variable=reform.neutralized_variable,
            )
        )
    return tuple(specs)


def _obbba_config_path() -> Path:
    return Path(str(files("microcosm.build.us").joinpath("obbba_reforms.json")))


def out_of_sample_reform_specs(
    path: Path | None = None,
    *,
    period: int,
) -> tuple[ReformValidationSpec, ...]:
    """Curated out-of-sample reforms (OBBBA provisions) from JSON config."""
    config_path = path or _obbba_config_path()
    if not config_path.exists():
        return ()
    payload = json.loads(config_path.read_text())
    specs: list[ReformValidationSpec] = []
    for raw in payload.get("reforms", ()):
        jct = raw.get("jct", {})
        specs.append(
            ReformValidationSpec(
                id=raw["id"],
                name=raw["name"],
                category=raw.get("category", "OBBBA"),
                in_sample=False,
                period=int(raw.get("period", period)),
                jct_score=(
                    float(jct["score"]) if jct.get("score") is not None else None
                ),
                jct_score_fy2027=(
                    float(jct["score_fy2027"])
                    if jct.get("score_fy2027") is not None
                    else None
                ),
                jct_window=str(jct.get("window", "")),
                jct_source=str(jct.get("source", "")),
                jct_source_url=str(jct.get("source_url", "")),
                jct_score_type=str(jct.get("score_type", "conventional")),
                budget_measure=str(raw.get("budget_measure", DEFAULT_BUDGET_MEASURE)),
                description=str(raw.get("description", "")),
                parameter_changes=raw["parameter_changes"],
                # OBBBA provisions are baked into the baseline, so the config
                # encodes a revert; the provision's effect is baseline − reform.
                effect_direction=str(
                    raw.get("effect_direction", "baseline_minus_reform")
                ),
            )
        )
    return tuple(specs)


def _tax_expenditure_config_path() -> Path:
    return Path(
        str(files("microcosm.build.us").joinpath("tax_expenditure_reforms.json"))
    )


def tax_expenditure_reform_specs(
    path: Path | None = None,
    *,
    period: int,
) -> tuple[ReformValidationSpec, ...]:
    """Big-provision tax-expenditure reforms from JSON config.

    Each is a ``neutralize_variable`` reform (repeal the provision) whose
    simulated revenue change is compared to a published tax-expenditure figure
    (JCT where it scores the provision, Treasury otherwise — recorded per row).
    The ``in_sample`` flag reflects whether the dataset is calibrated to that
    provision (e.g. EITC is, the standard deduction is not), so a consumer can
    weight the result accordingly.
    """
    config_path = path or _tax_expenditure_config_path()
    if not config_path.exists():
        return ()
    payload = json.loads(config_path.read_text())
    specs: list[ReformValidationSpec] = []
    for raw in payload.get("reforms", ()):
        bench = raw.get("benchmark", {})
        specs.append(
            ReformValidationSpec(
                id=raw["id"],
                name=raw["name"],
                category=raw.get("category", "Tax expenditure"),
                in_sample=bool(raw.get("in_sample", False)),
                period=int(raw.get("period", period)),
                jct_score=(
                    float(bench["score"]) if bench.get("score") is not None else None
                ),
                jct_window=str(bench.get("window", "")),
                jct_source=str(bench.get("source", "")),
                jct_source_url=str(bench.get("source_url", "")),
                jct_score_type=str(bench.get("score_type", "tax_expenditure")),
                budget_measure=str(raw.get("budget_measure", DEFAULT_BUDGET_MEASURE)),
                description=str(raw.get("description", "")),
                neutralized_variable=raw["neutralized_variable"],
                # Neutralizing the provision raises tax by the expenditure amount
                # (positive), matching the positive published figure.
                effect_direction="reform_minus_baseline",
            )
        )
    return tuple(specs)


def _state_program_reforms_config_path() -> Path:
    return Path(str(files("microcosm.build.us").joinpath("state_program_reforms.json")))


def state_program_reform_specs(
    path: Path | None = None,
    *,
    period: int,
) -> tuple[ReformValidationSpec, ...]:
    """State tax-credit repeal reforms scored against official state outlays.

    Each is a ``neutralize_variable`` repeal of a state credit, with the
    simulated change in ``state_income_tax`` compared to the state's published
    program cost. State credit variables are ``defined_for`` their state, so no
    geography filtering is needed — the national change IS the state change.
    For a refundable credit the repeal effect equals total payments; for a
    nonrefundable one it equals the amount actually used against liability,
    matching how revenue departments report claims. State program totals are
    not calibration targets, so these rows are out-of-sample.
    """
    config_path = path or _state_program_reforms_config_path()
    if not config_path.exists():
        return ()
    payload = json.loads(config_path.read_text())
    specs: list[ReformValidationSpec] = []
    for raw in payload.get("reforms", ()):
        bench = raw.get("benchmark", {})
        specs.append(
            ReformValidationSpec(
                id=raw["id"],
                name=raw["name"],
                category=raw.get("category", "State program"),
                in_sample=bool(raw.get("in_sample", False)),
                period=int(raw.get("period", period)),
                jct_score=(
                    float(bench["score"]) if bench.get("score") is not None else None
                ),
                jct_window=str(bench.get("window", "")),
                jct_source=str(bench.get("source", "")),
                jct_source_url=str(bench.get("source_url", "")),
                jct_score_type=str(bench.get("score_type", "actual")),
                budget_measure=str(raw.get("budget_measure", "state_income_tax")),
                description=str(raw.get("description", "")),
                neutralized_variable=raw["neutralized_variable"],
                # Repealing a credit raises state tax by the program's cost
                # (positive), matching the positive published figure.
                effect_direction="reform_minus_baseline",
            )
        )
    return tuple(specs)


def _state_reforms_config_path() -> Path:
    return Path(str(files("microcosm.build.us").joinpath("state_reforms.json")))


def state_reform_specs(
    path: Path | None = None,
    *,
    period: int,
) -> tuple[ReformValidationSpec, ...]:
    """State legislative reforms scored against official state fiscal notes.

    Each is a parametric bill from the PolicyEngine state-legislative-tracker:
    the reform's parameter changes are applied on top of current law and the
    change in the state's own income-tax variable (reform − baseline) is
    compared to the state's published fiscal note. State income-tax variables
    are ``defined_for`` their state, so the national delta IS the state delta.
    Unlike OBBBA provisions these bills are NOT in the policyengine-us
    baseline, so no revert/stacking applies — each is a plain enactment.
    State income taxes are not calibration targets, so every row is
    out-of-sample.
    """
    config_path = path or _state_reforms_config_path()
    if not config_path.exists():
        return ()
    payload = json.loads(config_path.read_text())
    specs: list[ReformValidationSpec] = []
    for raw in payload.get("reforms", ()):
        bench = raw.get("benchmark", {})
        specs.append(
            ReformValidationSpec(
                id=raw["id"],
                name=raw["name"],
                category=raw.get("category", "State reform"),
                in_sample=False,
                period=int(raw.get("period", period)),
                jct_score=(
                    float(bench["score"]) if bench.get("score") is not None else None
                ),
                jct_window=str(bench.get("window", "")),
                jct_source=str(bench.get("source", "")),
                jct_source_url=str(bench.get("source_url", "")),
                jct_score_type=str(bench.get("score_type", "fiscal_note")),
                budget_measure=str(raw.get("budget_measure", "state_income_tax")),
                description=str(raw.get("description", "")),
                parameter_changes=raw["parameter_changes"],
                # An enacted bill's effect is reform − baseline (a rate cut
                # yields a negative delta, matching the fiscal note's sign).
                # A bill that has since become baseline law (e.g. GA HB1001 via
                # HB463) is validated as a counterfactual revert instead and
                # declares baseline_minus_reform, like the OBBBA provisions.
                effect_direction=str(
                    raw.get("effect_direction", "reform_minus_baseline")
                ),
            )
        )
    return tuple(specs)


@dataclass(frozen=True)
class BaselineLevelSpec:
    """A baseline total compared to a published actual (no counterfactual).

    Unlike a reform, a level row needs no reform simulation: the microcosm value
    is the plain baseline weighted total of ``variable`` at ``period``, so
    every level shares the one baseline simulation. A level is an independent
    test only when the build doesn't calibrate the same quantity. The config
    marks the others ``in_sample``.
    """

    id: str
    name: str
    # One variable, or a list summed together (for benchmarks that cover
    # mutually exclusive elections reported as one unsplit official figure,
    # e.g. Virginia's Sec. 58.1-339.8 low-income credit / EITC elections).
    variable: str | list[str]
    period: int
    benchmark_value: float
    benchmark_year: str
    source: str
    source_url: str
    description: str = ""
    # Restrict the weighted total to households in one state (two-letter
    # code). Used by the federal-EITC-by-state cross-check, where the measured
    # variable (eitc) is national but the benchmark is an IRS state total.
    state: str | None = None
    # SOI credit columns report the amount USED to offset tax (liability-
    # limited), while PE per-credit variables are the amount AVAILABLE. For
    # nonrefundable-credit lines, set cap_variable (income_tax_before_credits)
    # to compare min(available, cap) per tax unit — an approximation that
    # ignores IRS credit-ordering, so the microcosm side remains a slight upper
    # bound.
    cap_variable: str | None = None
    # Row grouping shown on the dashboard. SOI lines keep the historical
    # default; state-program lines override it per config file.
    category: str = "IRS SOI actual"
    # 'actual' for published administrative totals; 'approximation' for derived
    # benchmarks (e.g. state match-rate × IRS federal EITC in the state, or
    # eligible children × credit amount).
    benchmark_score_type: str = "actual"
    # "total" (default): weighted sum of ``variable``. "rate": weighted share
    # of persons for whom ``variable`` is truthy among the ``mask_variable``
    # population (all persons when mask_variable is None), computed at person
    # level and sliced to ``state`` when set. Used by the Census state-SPM
    # poverty backtests, whose benchmarks are rates rather than dollar totals.
    statistic: str = "total"
    # Person-level boolean restricting a rate's population (e.g. ``is_child``
    # for child poverty). Only meaningful with statistic="rate".
    mask_variable: str | None = None
    # The build calibrates the same quantity, so a close match is no
    # independent evidence.
    in_sample: bool = False

    def __post_init__(self) -> None:
        if not self.id or not self.variable:
            raise ValueError("BaselineLevelSpec requires id and variable.")
        if self.statistic not in ("total", "rate"):
            raise ValueError(f"Unknown statistic {self.statistic!r} in {self.id}.")
        if self.statistic == "rate" and not isinstance(self.variable, str):
            raise ValueError(f"Rate level {self.id} requires a single variable.")
        if self.statistic == "rate" and self.cap_variable:
            raise ValueError(f"Rate level {self.id} cannot use cap_variable.")


def _soi_baseline_levels_config_path() -> Path:
    return Path(str(files("microcosm.build.us").joinpath("soi_baseline_levels.json")))


def _baseline_level_specs_from_config(
    config_path: Path, *, default_category: str
) -> tuple[BaselineLevelSpec, ...]:
    if not config_path.exists():
        return ()
    payload = json.loads(config_path.read_text())
    specs: list[BaselineLevelSpec] = []
    for raw in payload.get("levels", ()):
        bench = raw.get("benchmark", {})
        specs.append(
            BaselineLevelSpec(
                id=raw["id"],
                name=raw["name"],
                variable=raw["variable"],
                period=int(raw["period"]),
                state=raw.get("state") or None,
                benchmark_value=float(bench["value"]),
                benchmark_year=str(bench.get("year", "")),
                source=str(bench.get("source", "")),
                source_url=str(bench.get("source_url", "")),
                description=str(raw.get("description", "")),
                cap_variable=raw.get("cap_variable") or None,
                category=str(raw.get("category", default_category)),
                benchmark_score_type=str(bench.get("score_type", "actual")),
                statistic=str(raw.get("statistic", "total")),
                mask_variable=raw.get("mask_variable") or None,
                in_sample=bool(raw.get("in_sample", False)),
            )
        )
    return tuple(specs)


def soi_baseline_level_specs(
    path: Path | None = None,
) -> tuple[BaselineLevelSpec, ...]:
    """Curated SOI-actual baseline levels from JSON config."""
    return _baseline_level_specs_from_config(
        path or _soi_baseline_levels_config_path(),
        default_category="IRS SOI actual",
    )


def _state_program_levels_config_path() -> Path:
    return Path(str(files("microcosm.build.us").joinpath("state_program_levels.json")))


def state_program_level_specs(
    path: Path | None = None,
) -> tuple[BaselineLevelSpec, ...]:
    """State tax-credit baseline levels vs official state statistics.

    Each line compares the microcosm baseline total of a state credit variable
    (defined_for its state, so the national weighted sum IS the state total) to
    a published state figure — a Department of Revenue statistical report where
    one exists (score_type 'actual'), or a documented approximation such as the
    state match-rate × IRS federal EITC claimed in the state (score_type
    'approximation'). None of these totals are calibration targets, so every
    row is genuinely out-of-sample.
    """
    return _baseline_level_specs_from_config(
        path or _state_program_levels_config_path(),
        default_category="State program actual",
    )


def _federal_eitc_by_state_config_path() -> Path:
    return Path(str(files("microcosm.build.us").joinpath("federal_eitc_by_state.json")))


def federal_eitc_state_level_specs(
    path: Path | None = None,
) -> tuple[BaselineLevelSpec, ...]:
    """Federal EITC totals per state vs IRS EITC Central TY2024 actuals.

    The measured variable is the national federal ``eitc`` sliced to each
    state's households (``state`` field). Flat-match state EITCs inherit this
    geography mechanically, so the cross-check isolates federal-geography
    error from state-rule error in the state-program suite.
    """
    return _baseline_level_specs_from_config(
        path or _federal_eitc_by_state_config_path(),
        default_category="Federal EITC by state",
    )


def _state_spm_poverty_levels_config_path() -> Path:
    return Path(
        str(files("microcosm.build.us").joinpath("state_spm_poverty_levels.json"))
    )


def state_spm_poverty_level_specs(
    path: Path | None = None,
) -> tuple[BaselineLevelSpec, ...]:
    """Census state SPM poverty rates (overall and child) vs the baseline.

    Each line is a statistic="rate" level: the weighted share of persons in
    SPM poverty (``in_poverty``), optionally restricted to children
    (``mask_variable: is_child``), sliced to one state — compared to the
    Census P60-287 2022–2024 three-year-average state SPM rates. Poverty is
    nowhere in the calibration target surface, so these are genuinely
    out-of-sample; the person/child *counts* in each state are calibrated,
    which pins the denominators but not the rates.
    """
    return _baseline_level_specs_from_config(
        path or _state_spm_poverty_levels_config_path(),
        default_category="Census state SPM",
    )


def default_baseline_level_specs() -> tuple[BaselineLevelSpec, ...]:
    """All shipped backtests: SOI + state programs + EITC geo + SPM rates."""
    return (
        *soi_baseline_level_specs(),
        *state_program_level_specs(),
        *federal_eitc_state_level_specs(),
        *state_spm_poverty_level_specs(),
    )


def load_default_reform_specs(
    *,
    period: int,
    obbba_path: Path | None = None,
    tax_expenditure_path: Path | None = None,
    state_program_path: Path | None = None,
    state_reforms_path: Path | None = None,
) -> tuple[ReformValidationSpec, ...]:
    """In-sample JCT tax expenditures + out-of-sample OBBBA provisions + the
    big-provision tax-expenditure reforms (CTC/EITC/CDCC/standard/itemized) +
    state-program repeal reforms scored against official state outlays +
    state legislative reforms scored against official state fiscal notes."""
    return (
        *in_sample_reform_specs(period=period, include_scored_only=True),
        *out_of_sample_reform_specs(obbba_path, period=period),
        *tax_expenditure_reform_specs(tax_expenditure_path, period=period),
        *state_program_reform_specs(state_program_path, period=period),
        *state_reform_specs(state_reforms_path, period=period),
    )


# A simulate(reform_or_None) -> object with .calculate(measure, period).sum().
SimulateFn = Callable[[Any], Any]


def _weighted_total(simulation: Any, measure: str, period: int) -> float:
    """Weighted population total of ``measure`` (MicroSeries .sum() is
    weight-aware in policyengine-us)."""
    return float(simulation.calculate(measure, period).sum())


def _capped_weighted_total(
    simulation: Any, measure: str, cap_measure: str, period: int
) -> float:
    """Weighted total of ``min(measure, cap_measure)`` per unit.

    Used for SOI credit columns, which report the amount USED to offset tax
    rather than the amount available. Weights are applied explicitly because
    elementwise numpy ops do not reliably preserve MicroSeries weights.
    """
    import numpy as np

    values = simulation.calculate(measure, period)
    caps = simulation.calculate(cap_measure, period)
    capped = np.minimum(np.asarray(values), np.asarray(caps))
    weights = getattr(values, "weights", None)
    if weights is None:
        return float(capped.sum())
    return float((capped * np.asarray(weights)).sum())


# The SPM measurement selection every US release simulation declares.
#
# PolicyEngine-US 2.0.0 stopped inferring SPM geography from an absent county:
# an SPM-dependent variable raises ``SPMInputError(SPM_GEOGRAPHY_REQUIRED)``
# unless the caller supplies five-digit string county FIPS or explicitly
# selects national (or a fixed metro area).  The release H5 carries observed
# county FIPS -- ``county_fips`` is a ``required`` column of the release input
# coverage manifest -- so county measurement is the correct selection here, and
# it is the engine's current default.  Naming it makes the release's geography
# intent a declaration rather than an inherited default, so a later change to
# the engine default cannot silently reinterpret the 104 state SPM poverty
# levels this factory feeds.
US_RELEASE_SPM_SELECTION: dict[str, object] = {"geography_kind": "county"}


def _released_engine_state(simulation: Any) -> bool:
    """Release a finished simulation; True if it held engine state to sweep.

    Callers run a full collection after releasing an object with a populations
    dict (microcosm#456). The release tool's household-batched adapter releases
    and collects its own batch engines; it and the engine-free recorder expose
    no populations dict requiring another collection here.
    """
    holds_engine_state = isinstance(getattr(simulation, "populations", None), dict)
    release_engine_simulation(simulation)
    return holds_engine_state


def default_simulate_factory(dataset_path: Path) -> SimulateFn:
    """Build a simulate() that runs a Microsimulation over the release H5."""

    def simulate(reform: Any) -> Any:
        from policyengine_us import Microsimulation
        from policyengine_us.data import USSingleYearDataset

        dataset = USSingleYearDataset(file_path=str(dataset_path))
        if reform is None:
            return Microsimulation(dataset=dataset, spm=US_RELEASE_SPM_SELECTION)
        return Microsimulation(
            dataset=dataset,
            reform=reform,
            spm=US_RELEASE_SPM_SELECTION,
        )

    return simulate


def _request_period(request: tuple[str, int]) -> int:
    """The period of a ``(measure, period)`` weighted-total request."""

    measure, at_period = request
    return at_period


def _repeals(
    specs: Sequence[ReformValidationSpec], targets: dict[str, float], period: int
) -> Iterable[tuple[ReformValidationSpec, dict[str, Any] | None]]:
    """Use only matching individual tax expenditures, never enactment scores."""
    by_id = {s.id: s for s in specs}
    for variable in (
        "salt_deduction",
        "medical_expense_deduction",
        "charitable_deduction",
        "deductible_mortgage_interest",
        "qualified_business_income_deduction",
    ):
        key = f"jct.tax_expenditures.fy2024.{variable}.revenue_loss"
        spec = by_id.get(key)
        if spec is None:
            continue
        amount = targets.get(key)
        if (
            spec.neutralized_variable != variable
            or spec.period != period
            or spec.budget_measure != "income_tax"
            or spec.effect_direction != "reform_minus_baseline"
            or not spec.jct_source.strip()
            or (
                amount is not None
                and (type(amount) not in (int, float) or not math.isfinite(amount))
            )
        ):
            raise ValueError(f"Invalid repeal benchmark for {key}")
        benchmark = None
        if amount is not None:
            benchmark = {
                "amount": amount,
                "source": spec.jct_source,
                "target": key,
                "fiscal_year": 2024,
                "scope": "individual tax expenditure, revenue loss (USD)",
            }
        yield spec, benchmark
    if any(key.startswith("jct.tax_expenditures.fy2024.") for key in by_id):
        for variable in (
            "casualty_loss_deduction",
            "tip_income_deduction",
            "overtime_income_deduction",
        ):
            spec = ReformValidationSpec(
                id=f"repeal_{variable}",
                name=variable,
                period=period,
                category="Independent repeal",
                in_sample=False,
                neutralized_variable=variable,
                jct_score=None,
                jct_source="",
                jct_source_url="",
                jct_window="",
            )
            yield spec, None


def _repeal_totals(simulation, period, high_income):
    import numpy as np

    tax = simulation.calculate("income_tax", period)
    weighted = np.asarray(tax, dtype=float) * np.asarray(getattr(tax, "weights", 1))
    if weighted.shape != high_income.shape or not np.isfinite(weighted).all():
        raise ValueError("Invalid income tax vector")
    return float(weighted.sum()), float(weighted[high_income].sum())


def reform_validation_payload(
    specs: Sequence[ReformValidationSpec],
    *,
    period: int,
    simulate: SimulateFn | None = None,
    in_sample_estimates: dict[str, float] | None = None,
    in_sample_targets: dict[str, float] | None = None,
    include_repeals: bool = False,
    baseline_levels: Sequence[BaselineLevelSpec] = (),
    release_id: str | None = None,
) -> dict[str, Any]:
    """Score each reform on the dataset and render the JSON-stable payload.

    Training and scored-only JCT rows reuse the calibrated estimate from
    ``in_sample_estimates`` and the published score from ``in_sample_targets``.
    Other reforms and missing estimates need a simulation. Without one,
    the budget effect for those rows is null.

    With ``include_repeals``, the release also scores eight standalone
    neutralizations against the shared baseline. Only this extra report
    catches per-row simulation errors. A failed worker or a broken request
    plan can still stop the pooled scorer. Share the baseline AGI mask so
    the same tax units enter both sides of each high-income comparison.

    OBBBA rows are special because
    policyengine-us already carries OBBBA in its baseline, while JCX-35-25
    scores enactment relative to a pre-OBBBA present-law baseline. For those
    rows, each spec's ``parameter_changes`` is the counterfactual repeal patch;
    scoring merges all repeals into a pre-OBBBA baseline, then enacts the
    provisions one at a time in JCX order and scores each *stacked* — the
    incremental effect given the lines above it — so the per-line effects sum to
    the bill total, matching JCT (see ``stacked_obbba_effects``). The shape
    matches the calibration-diagnostics dashboard's reform_validation reader.

    A ``simulate`` whose
    :data:`~microcosm.build.us_runtime.post_export_requests.RECORDS_REQUESTS_ONLY`
    attribute is true only records requests (the release tool's post-export
    dry run). It receives each reform's description in place of the built
    reform: the spec for a row simulated on its own, and a
    :class:`~microcosm.build.us_runtime.post_export_requests.ParameterChangesReform`
    for each cumulative OBBBA state. No reform is built.
    """
    # Imported here: post_export_requests imports ReformValidationSpec.
    from microcosm.build.us_runtime.post_export_requests import (
        RECORDS_REQUESTS_ONLY,
        ParameterChangesReform,
    )

    estimates = in_sample_estimates or {}
    targets = in_sample_targets or {}
    baseline: Any = None
    baseline_totals: dict[tuple[int, str], float] = {}
    obbba_specs = tuple(spec for spec in specs if _is_obbba_spec(spec))
    obbba_pre_baseline_changes = _merged_parameter_changes(obbba_specs)
    obbba_stacked: dict[str, tuple[float, float, float]] | None = None
    records_requests_only = getattr(simulate, RECORDS_REQUESTS_ONLY, False) is True

    def baseline_total(measure: str, at_period: int) -> float:
        nonlocal baseline
        if baseline is None:
            baseline = simulate(None)  # type: ignore[misc]
        key = (at_period, measure)
        if key not in baseline_totals:
            baseline_totals[key] = _weighted_total(baseline, measure, at_period)
        return baseline_totals[key]

    def simulation_for_parameter_changes(changes: dict[str, Any]) -> Any:
        if not changes:
            return simulate(None)  # type: ignore[misc]
        if records_requests_only:
            return simulate(ParameterChangesReform(changes))  # type: ignore[misc]
        return simulate(_build_parameter_reform(changes))  # type: ignore[misc]

    def released_weighted_totals(
        transient_simulation: Any, requests: tuple[tuple[str, int], ...]
    ) -> dict[tuple[str, int], float]:
        """Weighted totals of a single-use reform simulation, then release it.

        ``requests`` are ``(measure, period)`` pairs, read in ascending period
        order: policyengine-us 2.2.1 can fail to compute an earlier period
        after a later one on the same simulation (microcosm#956). A simulation
        offering ``prefetch`` (the release tool's household-batched reform)
        scores them all in one pass before any total is read.

        microcosm#456: every out-of-sample score builds a full-release-sized
        engine simulation whose object graph stays reachable after the local
        name dies (system backref, branch-clone cycles). Release it and sweep
        so the smoke phase runs at one-simulation footprint.
        """
        ascending = tuple(sorted(dict.fromkeys(requests), key=_request_period))
        try:
            prefetch = getattr(transient_simulation, "prefetch", None)
            if prefetch is not None:
                prefetch(ascending)
            return {
                (measure, at_period): _weighted_total(
                    transient_simulation, measure, at_period
                )
                for measure, at_period in ascending
            }
        finally:
            if _released_engine_state(transient_simulation):
                gc.collect()

    def released_weighted_total(
        transient_simulation: Any, measure: str, at_period: int
    ) -> float:
        """One weighted total of a single-use reform simulation, then release it."""
        request = (measure, at_period)
        return released_weighted_totals(transient_simulation, (request,))[request]

    def stacked_obbba_effects() -> dict[str, tuple[float, float, float]]:
        """Score the OBBBA provisions *stacked* in their JCX-35-25 order.

        JCT presents each provision's budget effect incrementally — given the
        provisions above it in the document — so the line items sum to the
        bill's total. We mirror that: starting from the pre-OBBBA baseline (all
        provisions reverted), enact the provisions one at a time in ``specs``
        order, and score each as the change in its budget measure from enacting
        it on top of the lines already enacted. The per-line effects then
        telescope to the true total OBBBA effect, rather than each being
        measured in isolation against pre-OBBBA law (which ignores the
        interactions between provisions, e.g. the standard deduction and the
        personal-exemption repeal).

        Provisions are stacked per (budget_measure, period) group: the
        income-tax provisions form one cumulative stack in JCX order, while a
        provision scored on a different measure — e.g. the estate exemption,
        whose budget_measure is estate_tax because estate tax is not a
        component of income_tax — stacks within its own group (a single-member
        group reduces to enacting that provision alone). The pre-OBBBA baseline
        always merges every provision's revert, so each group is scored in the
        context of the whole bill; measures are disjoint taxes, so cross-group
        interactions are nil by construction. Every group therefore starts
        from the same state, which one simulation scores for all groups.
        """
        if simulate is None or not obbba_specs:
            return {}
        groups: dict[tuple[str, int], list[ReformValidationSpec]] = {}
        for spec in obbba_specs:
            groups.setdefault((spec.budget_measure, spec.period), []).append(spec)
        # state 0: pre-OBBBA (every provision reverted, across all groups),
        # each group's (measure, period) read from one simulation.
        state_zero_totals = released_weighted_totals(
            simulation_for_parameter_changes(obbba_pre_baseline_changes),
            tuple(groups),
        )
        effects: dict[str, tuple[float, float, float]] = {}
        for (measure, period), group in groups.items():
            prev_total = state_zero_totals[(measure, period)]
            enacted: set[str] = set()
            for spec in group:
                # Enacting a provision means dropping its repeal from the
                # baseline; other groups' provisions stay reverted throughout.
                enacted |= set((spec.parameter_changes or {}).keys())
                state_changes = {
                    path: change
                    for path, change in obbba_pre_baseline_changes.items()
                    if path not in enacted
                }
                cur_total = released_weighted_total(
                    simulation_for_parameter_changes(state_changes), measure, period
                )
                effects[spec.id] = (cur_total - prev_total, prev_total, cur_total)
                prev_total = cur_total
        return effects

    def simulated_effect(
        spec: ReformValidationSpec,
    ) -> tuple[float | None, float | None, float | None]:
        nonlocal obbba_stacked
        if simulate is None:
            return None, None, None
        if _is_obbba_spec(spec):
            if obbba_stacked is None:
                obbba_stacked = stacked_obbba_effects()
            return obbba_stacked.get(spec.id, (None, None, None))
        base = baseline_total(spec.budget_measure, spec.period)
        reform = spec if records_requests_only else spec.build_reform()
        reform_total = released_weighted_total(
            simulate(reform), spec.budget_measure, spec.period
        )
        raw = reform_total - base
        # A counterfactual revert measures the provision as baseline − reform.
        effect = raw if spec.effect_direction == "reform_minus_baseline" else -raw
        return effect, base, reform_total

    rows: list[dict[str, Any]] = []
    for spec in specs:
        # The calibration diagnostics also hold the zero-weight reform rows.
        measured = spec.in_sample or spec.scored_only
        if measured and spec.id in estimates:
            effect: float | None = float(estimates[spec.id])
            base_total: float | None = None
            reform_total: float | None = None
        else:
            effect, base_total, reform_total = simulated_effect(spec)
        effective_jct = spec.jct_score
        if effective_jct is None and measured and spec.id in targets:
            effective_jct = targets[spec.id]
        rows.append(
            {
                "id": spec.id,
                "name": spec.name,
                "category": spec.category,
                "in_sample": spec.in_sample,
                "scored_only": spec.scored_only,
                "period": spec.period,
                "description": spec.description or None,
                "jct": {
                    "score": None if effective_jct is None else _finite(effective_jct),
                    "score_fy2027": (
                        None
                        if spec.jct_score_fy2027 is None
                        else _finite(spec.jct_score_fy2027)
                    ),
                    "score_type": spec.jct_score_type,
                    "window": spec.jct_window or None,
                    "source": spec.jct_source or None,
                    "source_url": spec.jct_source_url or None,
                },
                "microcosm": {
                    "budget_effect": None if effect is None else _finite(effect),
                    "period": spec.period,
                    "window": spec.jct_window or None,
                    "measure": spec.budget_measure,
                    "baseline_total": None
                    if base_total is None
                    else _finite(base_total),
                    "reform_total": None
                    if reform_total is None
                    else _finite(reform_total),
                },
            }
        )

    # Self-describing flag so a null out-of-sample row can be told apart from a
    # genuinely-zero one, and so a release built with simulation skipped is
    # never mistaken for one where the dataset simply failed the fidelity test.
    # False only when out-of-sample reforms exist but no simulate() was given.
    # Baseline-level backtest rows (SOI actuals): no counterfactual — every
    # level reads the shared baseline simulation, so together they cost one
    # extra measure per line, not one simulation per line.
    def _state_sliced_total(variable: str, state: str, period: int) -> float:
        """Weighted total of ``variable`` over households in ``state``.

        Values are mapped to household level (numeric maps aggregate across
        entities; string state codes do not, which is why the slice happens
        on the household side).
        """
        nonlocal baseline
        import numpy as np

        if baseline is None:
            baseline = simulate(None)  # type: ignore[misc]
        values = baseline.calculate(variable, period, map_to="household")
        states = np.asarray(baseline.calculate("state_code_str", period))
        mask = states == state
        return float(
            (np.asarray(values)[mask] * np.asarray(values.weights)[mask]).sum()
        )

    def _person_rate(level: BaselineLevelSpec) -> float | None:
        """Weighted share of persons measured as ``variable == 1`` among the
        *observed* mask population, sliced to ``state`` when set.

        Everything is computed at person level: spm_unit/household variables
        broadcast down to persons, and the numeric ``state_fips`` broadcasts
        where the string ``state_code_str`` cannot.

        The indicator is read as nullable. A person whose indicator is
        missing is neither poor nor non-poor: they leave the numerator *and*
        the denominator, and a slice with no observed person yields ``None``
        (serialized as JSON ``null``), never ``0.0``. Under a Boolean
        indicator -- ``in_poverty`` is ``value_type = bool`` on the pinned
        engine -- nothing is missing, so this is numerically identical to the
        previous ``> 0`` share.
        """
        nonlocal baseline
        import numpy as np

        if baseline is None:
            baseline = simulate(None)  # type: ignore[misc]
        values = baseline.calculate(level.variable, level.period, map_to="person")
        weights = np.asarray(values.weights)
        # Do not cast the indicator to bool or select on it directly: ``NaN >
        # 0`` is False, which would silently read an unmeasured person as not
        # poor. Compare the observed indicator with 1, and keep missingness as
        # its own mask.
        raw = np.asarray(values).astype(float)
        observed = ~np.isnan(raw)
        flags = raw == 1
        mask = observed.copy()
        if level.mask_variable:
            mask &= (
                np.asarray(
                    baseline.calculate(
                        level.mask_variable, level.period, map_to="person"
                    )
                )
                > 0
            )
        if level.state:
            fips = np.asarray(
                baseline.calculate("state_fips", level.period, map_to="person")
            )
            mask &= fips == US_STATE_POSTAL_TO_NUMERIC_FIPS[level.state]
        denominator = float(weights[mask].sum())
        if denominator == 0:
            # No observed person in the slice: the rate is missing, not zero.
            return None
        return float((flags[mask] * weights[mask]).sum() / denominator)

    def _level_total(level: BaselineLevelSpec) -> float | None:
        nonlocal baseline
        if level.statistic == "rate":
            return _person_rate(level)
        variables = (
            [level.variable]
            if isinstance(level.variable, str)
            else list(level.variable)
        )
        if level.state:
            return sum(
                _state_sliced_total(v, level.state, level.period) for v in variables
            )
        if level.cap_variable:
            if baseline is None:
                baseline = simulate(None)  # type: ignore[misc]
            return sum(
                _capped_weighted_total(baseline, v, level.cap_variable, level.period)
                for v in variables
            )
        return sum(baseline_total(v, level.period) for v in variables)

    for level in baseline_levels:
        total = None if simulate is None else _level_total(level)
        rows.append(
            {
                "id": level.id,
                "name": level.name,
                "category": level.category,
                "in_sample": level.in_sample,
                "scored_only": False,
                "period": level.period,
                "unit": "percent" if level.statistic == "rate" else "currency-USD",
                "description": level.description or None,
                "jct": {
                    "score": _finite(level.benchmark_value),
                    "score_fy2027": None,
                    "score_type": level.benchmark_score_type,
                    "window": level.benchmark_year or None,
                    "source": level.source or None,
                    "source_url": level.source_url or None,
                },
                "microcosm": {
                    "budget_effect": None if total is None else _finite(total),
                    "period": level.period,
                    "window": level.benchmark_year or None,
                    "measure": level.variable,
                    "baseline_total": None if total is None else _finite(total),
                    "reform_total": None,
                },
            }
        )

    repeal_rows = []
    base = None
    for spec, benchmark in _repeals(specs, targets, period):
        if not include_repeals:
            continue
        row = {
            "variable": spec.neutralized_variable,
            "benchmark": benchmark,
            "revenue": None,
            "agi_at_least_1m_revenue": None,
            "difference_pct": None,
        }
        repeal_rows.append(row)
        if simulate is None:
            continue
        try:
            if base is None:
                import numpy as np

                if baseline is None:
                    baseline = simulate(None)
                agi = np.asarray(baseline.calculate("adjusted_gross_income", period))
                high_income = agi >= 1_000_000
                base = _repeal_totals(baseline, period, high_income)
            reform = spec if records_requests_only else spec.build_reform()
            transient = simulate(reform)
            try:
                total, high = _repeal_totals(transient, period, high_income)
            finally:
                sweep = _released_engine_state(transient)
                transient = None
                if sweep:
                    gc.collect()
        except Exception as error:
            if records_requests_only:
                raise
            row["error"] = type(error).__name__
            continue
        revenue = total - base[0]
        row["revenue"] = revenue
        row["agi_at_least_1m_revenue"] = high - base[1]
        if benchmark and (amount := benchmark["amount"]):
            row["difference_pct"] = _finite(100 * (revenue - amount) / abs(amount))

    # microcosm#456: the shared baseline simulation has served every reform row
    # and baseline-level row by now; release it before assembling the payload.
    if baseline is not None:
        sweep = _released_engine_state(baseline)
        baseline = None
        if sweep:
            gc.collect()

    has_out_of_sample = any(not spec.in_sample for spec in (*specs, *baseline_levels))
    out_of_sample_simulated = simulate is not None or not has_out_of_sample
    payload: dict[str, Any] = {
        "schema_version": REFORM_VALIDATION_SCHEMA_VERSION,
        "baseline_period": int(period),
        "scoring_window": "see per-reform jct.window",
        "out_of_sample_simulated": out_of_sample_simulated,
        "repeal_revenue": {
            "tax_year": period,
            "scope": "Federal income tax change in USD, all units and baseline AGI >= $1M",
            "simulated": len(repeal_rows) == 8
            and not records_requests_only
            and all(r["revenue"] is not None for r in repeal_rows),
            "rows": repeal_rows,
        },
        "reforms": rows,
    }
    if release_id is not None:
        payload["release_id"] = release_id
    return payload


def write_reform_validation(payload: dict[str, Any], path: Path | str) -> Path:
    """Write the reform-validation payload as ``reform_validation.json``."""
    path = Path(path)
    path.write_text(json.dumps(payload, indent=1, allow_nan=False))
    return path
