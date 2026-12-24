"""UK FRS benefit-unit stochastic take-up assignments."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import (
    assign_binary_from_rate,
    assign_binary_with_anchored_residual,
    clipped_normal_from_uniforms,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime.dfe_spring_term import dfe_age_at_31_december
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.national_frame import (
    UK_NATIONAL_SCHEMA,
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_DISCLOSURE_FLOOR,
    distinct_count,
    extreme_count,
    record_source_households,
    small_cell_share,
    support_band,
)
from microcosm.build.uk_runtime.take_up_contract import (
    UKTakeUpContract,
    load_uk_take_up_contract,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

FRS_TAKE_UP_OUTPUT_COLUMNS = (
    "would_claim_child_benefit",
    "child_benefit_opts_out",
    "would_claim_pc",
    "would_claim_uc",
    "would_claim_tfc",
    "would_claim_extended_childcare",
    "would_claim_universal_childcare",
    "would_claim_targeted_childcare",
    "would_claim_uc_childcare",
    "maximum_extended_childcare_hours_usage",
)
# A child under 2 in a benefit unit that claims the working-parent hours uses
# them at its own age's contract rate: DfE registers far fewer of the youngest
# eligible children than of those aged 2 to 4, and fewer at 9 to 11 months
# than at age 1, mostly for parental leave, so one family rate fitted at 2 to 4
# would fund too many of them. A child that does not use them gets no funded
# hours from the engine (max_free_entitlement_hours_used 0); every other person
# keeps the engine's default of 30. The draw is keyed on the person (seed 0,
# salt the output) at the rate of the child's DfE age (0 or 1): its age on 31
# December of the fit's model year, the age DfE counts registrations by;
# ``childcare_copy_take_up`` re-draws the copies' children against their own
# unit's flag. The stage manifest declares one operation per age;
# ``assert_under_two_usage_declaration`` refuses a manifest that drops either.
UK_UNDER_TWO_USAGE_OUTPUT = "max_free_entitlement_hours_used"
#: The usage rate's contract key by DfE age (``dfe_age_at_31_december``).
UK_UNDER_TWO_USAGE_KEYS = {
    0: "extended_childcare_age_0_usage",
    1: "extended_childcare_age_1_usage",
}
#: The take-up signal gate's name for the draw: its target is the population's
#: weighted mean of the two age rates.
UK_UNDER_TWO_USAGE_SIGNAL_KEY = "extended_childcare_under_2_usage"
UK_UNDER_TWO_AGE = 2
UK_ENGINE_FREE_HOURS_DEFAULT = 30.0
FRS_TAKE_UP_PERSON_OUTPUT_COLUMNS = (UK_UNDER_TWO_USAGE_OUTPUT,)
FRS_TAKE_UP_NONNEGATIVE_OUTPUT_COLUMNS = (
    "maximum_extended_childcare_hours_usage",
    UK_UNDER_TWO_USAGE_OUTPUT,
)
UK_TAKE_UP_ANCHOR_AGGREGATES = {
    "child_benefit_reported_anchor": "child_benefit_reported",
    "pension_credit_reported_anchor": "pension_credit_reported",
    "universal_credit_reported_anchor": "universal_credit_reported",
}
UK_TAKE_UP_DECLARED_SEEDS = {
    output: 0
    for output in (*FRS_TAKE_UP_OUTPUT_COLUMNS, *FRS_TAKE_UP_PERSON_OUTPUT_COLUMNS)
}
# Universal Credit is claimable only by a benefit unit whose claimant or
# partner meets its age conditions: policyengine-uk 2.180.0's ``is_uc_eligible``
# (capital aside) needs a single or joint claimant, taken from
# ``is_uc_claimant``, who meets UC's minimum age and has not reached Pension
# Credit qualifying age. From 2.173.2 that claimant must also meet the
# condition of not receiving education (``meets_uc_education_condition``),
# which reads ``is_in_full_time_education``: ``frs_education`` sets it from the
# FRS full-time education answer (microcosm#1095). The draw's population is
# the units with a UC claimant or partner aged 18 or over and under that age;
# any other unit is never drawn (#882, microcosm#867, microcosm#1095). The
# bounds come from the engine at the build instant through
# ``uk_take_up_population_policy``: the qualifying age is the State Pension age
# the ``gov.dwp.state_pension.age`` timetable sets for the cohort reaching it
# in the build year, which equals the engine's Pension Credit qualifying age at
# 2024 and 2025, and the minimum age is UC's 18. Four engine cases are not
# mirrored, and the lockstep test names them: 16- and 17-year-old claimants
# under the UC Regs 2013 reg 8 exceptions, whom the engine includes; mixed-age
# couples on the Pension Credit route, whom it excludes; from 2.128.0, a
# pension-age family moved onto Universal Credit when its legacy benefit
# closes, whom it includes (SI 2014/1230 reg 60A; whether such a family
# claims is ``would_claim_uc_at_legacy_closure``, which
# ``uc_legacy_closure_take_up`` draws, microcosm#1095); and a unit whose
# working-age claimants all receive education with no exception, whom it
# excludes. Such a unit's flag moves nothing while it is ineligible:
# ``uc_take_up`` redraws only units the engine entitles (microcosm#1334).
# The stage manifest declares the same population on the ``would_claim_uc``
# operation; ``assert_take_up_stage_population_declaration`` refuses a manifest
# that stops saying so, so the declaration and the code cannot drift apart.
UK_ENGINE_ADULT_AGE = 18
UK_UC_AGE_ELIGIBLE_AGGREGATE = "uc_age_eligible"
UK_UC_AGE_ELIGIBLE_METHOD = "any_uc_claimant_aged_18_under_pension_credit_age"
UK_UC_AGE_ELIGIBLE_SOURCE = "age"
UK_UC_AGE_ELIGIBLE_ROLE = "is_uc_claimant"
UK_UC_TAKE_UP_OUTPUT = "would_claim_uc"
# The universal 15 hours are nested under the working-parent entitlement: a
# benefit unit that claims the extended (working-parent) hours claims the
# universal hours with them, and a unit that does not claims them at the
# contract's universal_childcare rate, which is the rate conditional on not
# claiming the extended hours. policyengine-uk allocates a working-parent
# child's first 15 hours to the universal entitlement when the unit's
# standalone universal flag is false, so two independent draws let a unit over
# the £100k limit gain universal hours when the limit is removed. The stage
# manifest declares the nesting on the universal operation
# (``nested_under``); ``assert_universal_childcare_nesting_declaration``
# refuses a manifest that stops saying so. ``childcare_copy_take_up``
# re-draws the copies through the same helper.
UK_EXTENDED_CHILDCARE_OUTPUT = "would_claim_extended_childcare"
UK_UNIVERSAL_CHILDCARE_OUTPUT = "would_claim_universal_childcare"
UK_UNIVERSAL_CHILDCARE_NESTED_UNDER = UK_EXTENDED_CHILDCARE_OUTPUT
# The childcare draws, in the order they are drawn: the flag outputs with
# their contract keys, then the extended-hours usage distribution.
UK_CHILDCARE_TAKE_UP_FLAGS = (
    ("would_claim_tfc", "tax_free_childcare"),
    (UK_EXTENDED_CHILDCARE_OUTPUT, "extended_childcare"),
    (UK_UNIVERSAL_CHILDCARE_OUTPUT, "universal_childcare"),
    ("would_claim_targeted_childcare", "targeted_childcare"),
)
UK_CHILDCARE_HOURS_OUTPUT = "maximum_extended_childcare_hours_usage"
UK_CHILDCARE_TAKE_UP_OUTPUTS = (
    *(output for output, _ in UK_CHILDCARE_TAKE_UP_FLAGS),
    UK_CHILDCARE_HOURS_OUTPUT,
)
# The Universal Credit childcare element is claimed at one rate per family
# type (DWP publishes the single / couple split of the households receiving
# it); the couple rate applies where the benefit unit is a couple (#882).
UK_UC_CHILDCARE_RATE_KEYS = {
    "single": "uc_childcare_single",
    "couple": "uc_childcare_couple",
}
# would_claim_pc is redrawn after the SPI chain by ``pension_credit_take_up``,
# whose rates are shares of the entitled units the engine finds; its stage
# gate measures them, so the terminal signal gate does not (microcosm#1069 R9).
# would_claim_child_benefit and child_benefit_opts_out are redrawn by
# ``child_benefit_take_up`` against HMRC's claim rates of eligible children and
# opted-out share of registered families; its stage gate measures them
# (microcosm#1063). would_claim_uc is redrawn after the SPI chain by
# ``uc_take_up`` by award band and family type against DWP's caseloads; its
# stage gate measures it, so it is no longer one share of the age population
# (microcosm#1334). household_owns_tv and would_evade_tv_licence_fee are
# ``tv_licence_holding``'s: the diary's licence payments, which
# ``lcfs_consumption`` fits, levelled to the BBC's holding share after Pension
# Credit take-up, with the evaders a share of the households that need a
# licence, not of all. Its receipt records their shares, a diagnostic, so the
# signal gate does not measure them (microcosm#2040).
UK_TAKE_UP_SIGNAL_OUTPUTS = (
    ("benunit", "would_claim_tfc", "tax_free_childcare"),
    ("benunit", "would_claim_extended_childcare", "extended_childcare"),
    ("benunit", "would_claim_universal_childcare", "universal_childcare"),
    ("benunit", "would_claim_targeted_childcare", "targeted_childcare"),
    ("benunit", "would_claim_uc_childcare", "uc_childcare"),
    ("person", UK_UNDER_TWO_USAGE_OUTPUT, UK_UNDER_TWO_USAGE_SIGNAL_KEY),
    ("person", "would_claim_marriage_allowance", "marriage_allowance"),
    ("person", "would_claim_scp", "scp"),
    # The two purchase flags are drawn from each household's own rate, a
    # stored column, which is the row's key here (microcosm#1521).
    (
        "household",
        "main_residential_property_purchased_is_first_home",
        "main_residence_first_purchase_share",
    ),
    ("household", "property_purchased", "main_residence_purchase_probability"),
)
#: The signal keys that name a stored rate column: the flag's target is the
#: column's weighted mean, not a contract rate.
UK_TAKE_UP_SIGNAL_RATE_COLUMNS = frozenset(
    {"main_residence_first_purchase_share", "main_residence_purchase_probability"}
)


def take_up_signal_outputs(columns: Iterable[str]) -> tuple[tuple[str, str, str], ...]:
    """The signal gate's flags among a stage's outputs, in the gate's order.

    Each flag is checked again where it is drawn, at the stage's weights before
    calibration (María's ruling of 2026-10-29, microcosm#1095): ``frs_take_up``
    draws the childcare flags and the under-2 usage, ``frs_person_draws`` the
    Marriage Allowance and Scottish Child Payment flags, and
    ``property_purchases`` the two purchase flags.
    """

    names = set(columns)
    return tuple(row for row in UK_TAKE_UP_SIGNAL_OUTPUTS if row[1] in names)


@dataclass(frozen=True)
class UKTakeUpPopulationPolicy:
    """Engine bounds of the Universal Credit take-up population at one instant.

    ``adult_age`` is UC's minimum age and ``state_pension_age`` the age the
    engine's ``gov.dwp.state_pension.age`` timetable sets for the cohort
    attaining it in the build year, which equals its Pension Credit qualifying
    age at 2024 and 2025. ``working_age`` is the age half of the population;
    ``uc_age_eligible_benunits`` adds the claimant role.
    """

    adult_age: int
    state_pension_age: int
    instant: str
    source: str

    def working_age(self, age: pd.Series | np.ndarray) -> np.ndarray:
        values = np.asarray(age, dtype=float)
        return (values >= self.adult_age) & (values < self.state_pension_age)


def uk_take_up_population_policy(build_period: int | str) -> UKTakeUpPopulationPolicy:
    """Read the working-age bounds from the engine at ``{year}-01-01``."""

    try:
        import policyengine_uk
        from policyengine_core.parameters import ParameterNode
    except ImportError as exc:
        raise ImportError(
            "UK take-up population bounds require `uv sync --all-packages --extra uk`."
        ) from exc

    parameters = ParameterNode(
        directory_path=str(Path(policyengine_uk.__file__).parent / "parameters")
    )
    year = int(build_period)
    instant = f"{year}-01-01"
    timetable = parameters.gov.dwp.state_pension.age.age_by_birth_date(instant)
    # From policyengine-uk 2.112.0 State Pension age follows the statutory
    # timetable by date of birth (in months; zero where the statute sets a
    # day instead). The population needs one whole-year age: the age at which
    # everyone born in a single calendar year attains it, for the cohort that
    # attains it in the build year.
    ages = [
        age
        for age in range(UK_ENGINE_ADULT_AGE, 100)
        if (timetable.calc(_birth_dates_in_year(year - age)) == age * 12).all()
    ]
    if len(ages) != 1:
        raise ValueError(
            "the take-up population needs one State Pension age for every adult "
            f"at {instant}; the engine's timetable gives {ages or 'none'}, so the "
            "stage must consume dates of birth before it can form the population"
        )
    return UKTakeUpPopulationPolicy(
        adult_age=UK_ENGINE_ADULT_AGE,
        state_pension_age=ages[0],
        instant=instant,
        source="policyengine-uk parameters " + metadata.version("policyengine-uk"),
    )


def _birth_dates_in_year(year: int) -> np.ndarray:
    """Every date of ``year`` as the YYYYMMDD numbers the timetable is keyed by."""

    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    return (days.year * 10_000 + days.month * 100 + days.day).to_numpy()


def assert_take_up_stage_population_declaration(stage: SourceStageSpec) -> None:
    """Refuse a manifest whose declared UC population differs from the code's."""

    declared_aggregate = any(
        op.kind == "aggregate_person_to_benunit"
        and op.parameters.get("method") == UK_UC_AGE_ELIGIBLE_METHOD
        and dict(op.parameters.get("aggregates") or {})
        == {UK_UC_AGE_ELIGIBLE_AGGREGATE: UK_UC_AGE_ELIGIBLE_SOURCE}
        and op.parameters.get("role_column") == UK_UC_AGE_ELIGIBLE_ROLE
        for op in stage.operations
    )
    declared_population = any(
        op.kind == "assign_binary_with_anchored_residual"
        and op.parameters.get("output") == UK_UC_TAKE_UP_OUTPUT
        and op.parameters.get("population") == UK_UC_AGE_ELIGIBLE_AGGREGATE
        for op in stage.operations
    )
    if not (declared_aggregate and declared_population):
        seen = [
            (op.kind, dict(op.parameters))
            for op in stage.operations
            if op.kind == "aggregate_person_to_benunit"
            or op.parameters.get("output") == UK_UC_TAKE_UP_OUTPUT
        ]
        raise ValueError(
            f"stage {stage.stage!r} must declare the {UK_UC_AGE_ELIGIBLE_AGGREGATE!r} "
            f"aggregate ({UK_UC_AGE_ELIGIBLE_METHOD} over "
            f"{UK_UC_AGE_ELIGIBLE_SOURCE}, role {UK_UC_AGE_ELIGIBLE_ROLE}) and "
            f"population={UK_UC_AGE_ELIGIBLE_AGGREGATE!r} "
            f"on the {UK_UC_TAKE_UP_OUTPUT!r} operation; the code draws Universal "
            "Credit take-up over that population and refuses a manifest that says "
            f"otherwise (declared: {seen!r})"
        )


def assert_universal_childcare_nesting_declaration(stage: SourceStageSpec) -> None:
    """Refuse a manifest that does not nest universal under extended take-up."""

    declared = [
        dict(op.parameters)
        for op in stage.operations
        if op.parameters.get("output") == UK_UNIVERSAL_CHILDCARE_OUTPUT
    ]
    if not declared or any(
        params.get("nested_under") != UK_UNIVERSAL_CHILDCARE_NESTED_UNDER
        for params in declared
    ):
        raise ValueError(
            f"stage {stage.stage!r} must declare "
            f"nested_under={UK_UNIVERSAL_CHILDCARE_NESTED_UNDER!r} on the "
            f"{UK_UNIVERSAL_CHILDCARE_OUTPUT!r} operation; the code draws "
            "universal take-up as extended OR (u < the conditional universal "
            f"rate) and refuses a manifest that says otherwise (declared: {declared!r})"
        )


def assert_under_two_usage_declaration(stage: SourceStageSpec) -> None:
    """Refuse a manifest that does not declare the under-2 usage draw."""

    declared = [
        dict(op.parameters)
        for op in stage.operations
        if op.parameters.get("output") == UK_UNDER_TWO_USAGE_OUTPUT
    ]
    rate_keys = sorted(str(params.get("rate_key")) for params in declared)
    if rate_keys != sorted(UK_UNDER_TWO_USAGE_KEYS.values()) or any(
        params.get("assignment_unit") != "person" for params in declared
    ):
        raise ValueError(
            f"stage {stage.stage!r} must declare one {UK_UNDER_TWO_USAGE_OUTPUT!r} "
            "operation per DfE age with assignment_unit person and the rate "
            f"keys {sorted(UK_UNDER_TWO_USAGE_KEYS.values())!r}; the code draws "
            f"whether each child under {UK_UNDER_TWO_AGE} in a unit claiming the "
            "working-parent hours uses them at its age's rate and refuses a "
            f"manifest that says otherwise (declared: {declared!r})"
        )


@dataclass(frozen=True)
class UKFRSTakeUpStageTransform:
    """Whole-stage callable for UK benefit-unit take-up assignments."""

    contract: UKTakeUpContract
    stage: SourceStageSpec
    population_policy: UKTakeUpPopulationPolicy | None = None
    last_receipt: Mapping[str, object] | None = field(default=None, init=False)

    def __call__(self, frame: Frame) -> Frame:
        assert_take_up_stage_population_declaration(self.stage)
        assert_universal_childcare_nesting_declaration(self.stage)
        assert_under_two_usage_declaration(self.stage)
        policy = self.population_policy or uk_take_up_population_policy(
            uk_time_period(frame)
        )
        result = add_frs_take_up(
            frame, contract=self.contract, population_policy=policy
        )
        object.__setattr__(
            self,
            "last_receipt",
            uk_take_up_signal_receipt(
                result,
                outputs=take_up_signal_outputs(self.output_columns()),
                contract=self.contract,
            ),
        )
        return result

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return (*FRS_TAKE_UP_OUTPUT_COLUMNS, *FRS_TAKE_UP_PERSON_OUTPUT_COLUMNS)

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_receipt is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {
            "evidence": {
                "stage": "frs_take_up",
                "take_up_signal": dict(self.last_receipt),
            }
        }


@fragmentation_warnings_silenced()
def add_frs_take_up(
    frame: Frame,
    *,
    contract: UKTakeUpContract,
    population_policy: UKTakeUpPopulationPolicy,
) -> Frame:
    person = copy_for_pandas_writes(frame.table("person"))
    benunit = copy_for_pandas_writes(frame.table("benunit"))
    anchors = aggregate_person_reported_to_benunit(person, benunit)
    uc_age_eligible = uc_age_eligible_benunits(person, benunit, population_policy)
    derived = derive_frs_take_up(
        benunit,
        anchors=anchors,
        contract=contract,
        uc_age_eligible=uc_age_eligible,
        # Each unit's household's clone, read through the person table's
        # memberships; None on a frame without household_clone_index.
        clone_index=geographic_clone_indices(frame, "benunit"),
    )
    for column in FRS_TAKE_UP_OUTPUT_COLUMNS:
        benunit[column] = derived[column].to_numpy()
    person[UK_UNDER_TWO_USAGE_OUTPUT] = derive_under_two_childcare_usage(
        person,
        claiming=person_unit_flag(
            person, benunit, benunit[UK_EXTENDED_CHILDCARE_OUTPUT].to_numpy()
        ),
        contract=contract,
    )
    result = uk_national_frame(
        person=person,
        benunit=benunit,
        household=frame.table("household"),
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )
    validate_uk_national_frame(result)
    return result


def aggregate_person_reported_to_benunit(
    person: pd.DataFrame, benunit: pd.DataFrame
) -> pd.DataFrame:
    """Return anchor booleans by benefit unit for positive reported amounts."""

    grouped = pd.DataFrame(index=benunit["benunit_id"])
    for output, source in UK_TAKE_UP_ANCHOR_AGGREGATES.items():
        if source not in person.columns:
            raise KeyError(
                f"take-up anchor source column {source!r} is missing from the "
                "person table; anchored assignment refuses to run without it"
            )
        reporter_ids = person.loc[
            pd.to_numeric(person[source], errors="coerce").fillna(0) > 0,
            "person_benunit_id",
        ]
        grouped[output] = grouped.index.isin(reporter_ids)
    return grouped.reset_index(drop=True)


def uc_age_eligible_benunits(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    policy: UKTakeUpPopulationPolicy,
) -> np.ndarray:
    """True where a UC claimant or partner of the unit is within ``policy``'s ages."""

    missing = [
        column
        for column in (UK_UC_AGE_ELIGIBLE_SOURCE, UK_UC_AGE_ELIGIBLE_ROLE)
        if column not in person.columns
    ]
    if missing:
        raise KeyError(
            f"person columns {missing} are missing; the Universal Credit take-up "
            "population cannot be formed without them"
        )
    age = pd.to_numeric(person[UK_UC_AGE_ELIGIBLE_SOURCE], errors="coerce").fillna(0)
    claimant = person[UK_UC_AGE_ELIGIBLE_ROLE].to_numpy(dtype=bool)
    eligible_adult = policy.working_age(age) & claimant
    eligible_ids = set(person.loc[eligible_adult, "person_benunit_id"])
    return benunit["benunit_id"].isin(eligible_ids).to_numpy(dtype=bool)


def derive_frs_take_up(
    benunit: pd.DataFrame,
    *,
    anchors: pd.DataFrame,
    contract: UKTakeUpContract,
    uc_age_eligible: np.ndarray,
    clone_index: np.ndarray | None = None,
) -> pd.DataFrame:
    """The stage's benefit-unit outputs, each drawn on ``benunit_id`` under
    the output's own salt.

    The Child Benefit, Pension Credit and Universal Credit flags fill their
    anchored residuals within each geographic clone (microcosm#931):
    ``clone_index``, aligned with ``benunit``, gives each unit's clone and is
    the anchored draws' ``strata``. Clone 0's units have a one-clone spine's
    ids, anchors and population, so they take its flags exactly at any clone
    count; one count over every clone would round the target once over all
    of them and move clone 0's threshold. ``None``, for a frame without the
    clone index, counts over every unit, as clone indices that are all 0 do.
    """

    ids = benunit["benunit_id"].to_numpy()
    values = pd.DataFrame(index=benunit.index)
    population = np.asarray(uc_age_eligible, dtype=bool)
    if population.shape != ids.shape:
        raise ValueError("uc_age_eligible must align with the benefit-unit table")
    strata = None if clone_index is None else np.asarray(clone_index)
    if strata is not None and strata.shape != ids.shape:
        raise ValueError("clone_index must align with the benefit-unit table")
    values["would_claim_child_benefit"] = assign_binary_with_anchored_residual(
        _draws(ids, "would_claim_child_benefit"),
        contract.rate("child_benefit"),
        anchors["child_benefit_reported_anchor"].to_numpy(dtype=bool),
        strata=strata,
    )
    values["child_benefit_opts_out"] = assign_binary_from_rate(
        _draws(ids, "child_benefit_opts_out"),
        contract.rate("child_benefit_opts_out_rate"),
    )
    values["would_claim_pc"] = assign_binary_with_anchored_residual(
        _draws(ids, "would_claim_pc"),
        contract.rate("pension_credit"),
        anchors["pension_credit_reported_anchor"].to_numpy(dtype=bool),
        strata=strata,
    )
    values["would_claim_uc"] = assign_binary_with_anchored_residual(
        _draws(ids, "would_claim_uc"),
        contract.rate("universal_credit"),
        anchors["universal_credit_reported_anchor"].to_numpy(dtype=bool),
        population=population,
        strata=strata,
    )
    childcare = derive_childcare_take_up(ids, contract=contract)
    for output, _ in UK_CHILDCARE_TAKE_UP_FLAGS:
        values[output] = childcare[output]
    values["would_claim_uc_childcare"] = _draws(
        ids, "would_claim_uc_childcare"
    ) < uc_childcare_rates(benunit, contract)
    values[UK_CHILDCARE_HOURS_OUTPUT] = childcare[UK_CHILDCARE_HOURS_OUTPUT]
    return values


def nest_universal_childcare(
    extended: np.ndarray, draws: np.ndarray, conditional_rate: float
) -> np.ndarray:
    """Universal take-up nested under the working-parent flag.

    A unit that claims the extended hours claims the universal hours; any
    other unit claims them where its universal draw falls under
    ``conditional_rate``, the universal rate among units not claiming the
    extended hours. P(universal | extended) is 1 by construction.
    """

    return np.asarray(extended, dtype=bool) | assign_binary_from_rate(
        draws, conditional_rate
    )


def derive_childcare_take_up(
    ids: np.ndarray, *, contract: UKTakeUpContract
) -> dict[str, np.ndarray]:
    """The childcare take-up flags and extended-hours usage keyed on ``ids``.

    Each output draws its own identity stream (seed 0, salt the output name):
    Tax-Free Childcare, extended and targeted at their contract rates, the
    universal flag nested under the extended one (``nest_universal_childcare``)
    and the extended-hours usage from the contract's clipped normal. Both
    ``frs_take_up`` (keyed on FRS benefit units) and ``childcare_copy_take_up``
    (keyed on the copies' own benefit units) draw through it.
    """

    values: dict[str, np.ndarray] = {}
    for output, key in UK_CHILDCARE_TAKE_UP_FLAGS:
        if output == UK_UNIVERSAL_CHILDCARE_OUTPUT:
            values[output] = nest_universal_childcare(
                values[UK_UNIVERSAL_CHILDCARE_NESTED_UNDER],
                _draws(ids, output),
                contract.rate(key),
            )
        else:
            values[output] = assign_binary_from_rate(
                _draws(ids, output), contract.rate(key)
            )
    distribution = contract.continuous_entry(UK_CHILDCARE_HOURS_OUTPUT)
    values[UK_CHILDCARE_HOURS_OUTPUT] = clipped_normal_from_uniforms(
        _draws(ids, UK_CHILDCARE_HOURS_OUTPUT),
        mean=float(distribution["mean"]),
        sd=float(distribution["sd"]),
        lower=float(distribution["lower"]),
        upper=float(distribution["upper"]),
    )
    return values


def person_unit_flag(
    person: pd.DataFrame, benunit: pd.DataFrame, flag: np.ndarray
) -> np.ndarray:
    """Each person's benefit-unit ``flag``, through ``person_benunit_id``."""

    lookup = pd.Series(
        np.asarray(flag, dtype=bool), index=benunit["benunit_id"].to_numpy()
    )
    mapped = lookup.reindex(person["person_benunit_id"].to_numpy())
    if mapped.isna().any():
        raise ValueError("every person must belong to a benefit unit in the frame")
    return mapped.to_numpy(dtype=bool)


def person_dfe_age(person: pd.DataFrame) -> np.ndarray:
    """Each person's DfE age at the fit's model year, from the stored age and
    months since the last birthday, as the engine places the date of birth."""

    columns = {}
    for name in ("age", "months_since_last_birthday"):
        if name not in person.columns:
            raise KeyError(f"person.{name} is missing; the under-2 usage draw needs it")
        values = pd.to_numeric(person[name], errors="coerce")
        if values.isna().any():
            raise ValueError(
                f"person.{name} must be numeric for the under-2 usage draw"
            )
        columns[name] = values.to_numpy(dtype=float)
    return dfe_age_at_31_december(columns["age"], columns["months_since_last_birthday"])


def under_two_children(person: pd.DataFrame) -> np.ndarray:
    """Persons of DfE age under ``UK_UNDER_TWO_AGE``."""

    return person_dfe_age(person) < UK_UNDER_TWO_AGE


def under_two_usage_rates(
    person: pd.DataFrame, contract: UKTakeUpContract
) -> np.ndarray:
    """Each person's usage rate by DfE age (age 1's rate from 1 up)."""

    return np.where(
        person_dfe_age(person) < 1,
        contract.rate(UK_UNDER_TWO_USAGE_KEYS[0]),
        contract.rate(UK_UNDER_TWO_USAGE_KEYS[1]),
    )


def derive_under_two_childcare_usage(
    person: pd.DataFrame, *, claiming: np.ndarray, contract: UKTakeUpContract
) -> np.ndarray:
    """``max_free_entitlement_hours_used`` for every person in ``person``.

    A child of DfE age under 2 whose unit claims the working-parent hours uses them where
    its draw (keyed on ``person_id``) falls under its DfE age's usage
    rate and gets 0 hours otherwise; every other person keeps the engine's
    default.
    """

    ids = person["person_id"].to_numpy()
    uses = _draws(ids, UK_UNDER_TWO_USAGE_OUTPUT) < under_two_usage_rates(
        person, contract
    )
    drawn = under_two_children(person) & np.asarray(claiming, dtype=bool)
    return np.where(drawn & ~uses, 0.0, UK_ENGINE_FREE_HOURS_DEFAULT)


def universal_childcare_marginal_rate(contract: UKTakeUpContract) -> float:
    """The universal flag's expected share: r_e + (1 - r_e) * r_u_cond."""

    extended = contract.rate("extended_childcare")
    return extended + (1.0 - extended) * contract.rate("universal_childcare")


def uc_childcare_rates(benunit: pd.DataFrame, contract: UKTakeUpContract) -> np.ndarray:
    """Per-unit childcare-element take-up rate: the couple or single contract rate."""

    if "is_married" not in benunit.columns:
        raise KeyError(
            "benunit.is_married is missing; the Universal Credit childcare "
            "take-up rate is drawn by family type"
        )
    couple = benunit["is_married"].fillna(False).to_numpy(dtype=bool)
    return np.where(
        couple,
        contract.rate(UK_UC_CHILDCARE_RATE_KEYS["couple"]),
        contract.rate(UK_UC_CHILDCARE_RATE_KEYS["single"]),
    )


def _draws(ids: np.ndarray, output: str) -> np.ndarray:
    return stable_identity_uniforms(
        ids, seed=UK_TAKE_UP_DECLARED_SEEDS[output], salt=output
    )


def uk_take_up_signal_gate(
    frame: Frame,
    *,
    contract: UKTakeUpContract | None = None,
    maximum_share_deviation: float = 0.05,
    under_two_usage_maximum_share_deviation: float | None = None,
    diagnostic_outputs: Iterable[str] = (),
) -> GateResult:
    """Require non-constant UK stochastic flags near contract target shares.

    The under-2 usage share takes ``under_two_usage_maximum_share_deviation``
    when it is given, every other flag ``maximum_share_deviation``: the DfE
    9-to-11-month row binds a thin cell of that draw's children, so the
    calibrated weights move the share further from its rates than they move
    any other flag's.

    A flag named in ``diagnostic_outputs`` (``entity.output``) is measured and
    recorded like every other, but it never fails the gate: what would have
    failed it is listed under its details' ``diagnostic_findings``. The
    packaged gate names the two main-home purchase flags (María's ruling of
    2026-12-21, microcosm#1521). A name the gate does not measure is refused.
    """

    if isinstance(diagnostic_outputs, str):
        raise ValueError(
            "diagnostic_outputs must list flags as entity.output, not one string."
        )
    diagnostic = frozenset(str(name) for name in diagnostic_outputs)
    unmeasured = sorted(
        diagnostic
        - {f"{entity}.{output}" for entity, output, _ in UK_TAKE_UP_SIGNAL_OUTPUTS}
    )
    if unmeasured:
        raise ValueError(
            f"diagnostic_outputs names {unmeasured}, which the take-up signal "
            "gate does not measure."
        )
    resolved = contract if contract is not None else load_uk_take_up_contract()
    failures: list[str] = []
    details: dict[str, object] = {}
    for entity, output, key in UK_TAKE_UP_SIGNAL_OUTPUTS:
        name = f"{entity}.{output}"
        # A diagnostic flag's defects are recorded, never failed on.
        found: list[str] = []
        measured = _measure_take_up_signal(frame, entity, output, key, resolved)
        if isinstance(measured, str):
            found.append(f"{name}: {measured}")
            if name in diagnostic:
                details[name] = {"diagnostic": True, "diagnostic_findings": found}
            else:
                failures.extend(found)
            continue
        share, target = measured.share, measured.target
        bound = (
            under_two_usage_maximum_share_deviation
            if key == UK_UNDER_TWO_USAGE_SIGNAL_KEY
            and under_two_usage_maximum_share_deviation is not None
            else maximum_share_deviation
        )
        row: dict[str, object] = {
            "weighted_share": share,
            "target": target,
            "absolute_deviation": abs(share - target),
            "maximum_share_deviation": bound,
            "unique_count": measured.unique_count,
            "population_units": int(measured.population.sum()),
        }
        details[name] = row
        if measured.nested_violations is not None:
            violations = measured.nested_violations
            row["extended_without_universal_units"] = violations
            if violations:
                found.append(
                    f"{name}: {violations} benefit unit(s) claim the "
                    "extended hours without the universal hours; the universal "
                    "flag is nested under would_claim_extended_childcare."
                )
        if measured.unique_count < 2:
            found.append(
                f"{name}: constant column; stochastic take-up "
                "assignment must not collapse to a universal default."
            )
        if abs(share - target) > bound:
            found.append(
                f"{name}: weighted share {share:.3f} differs from "
                f"contract target {target:.3f} by more than {bound:.3f}."
            )
        if name in diagnostic:
            row["diagnostic"] = True
            row["diagnostic_findings"] = found
        else:
            failures.extend(found)
    return GateResult(
        name="take_up_signal",
        passed=not failures,
        failures=tuple(failures),
        details=details,
    )


def geographic_clone_zero_rows(frame: Frame, entity: str) -> np.ndarray:
    """Whether each ``entity`` row belongs to geographic clone 0 (microcosm#931).

    A row's clone is its household's ``household_clone_index``: a person's
    household, or the household a benefit unit's members share. A frame
    without the index is one clone, every row clone 0's. A count a receipt
    takes in clone 0's rows does not grow with the clone count, and on a
    one-clone spine it is the count over every row.
    """

    household = frame.table("household")
    column = ladder_clone_index_column("household")
    if column not in household.columns:
        return np.ones(len(frame.table(entity)), dtype=bool)
    return np.asarray(
        _household_values_on_rows(frame, entity, household[column].to_numpy() == 0),
        dtype=bool,
    )


def geographic_clone_indices(frame: Frame, entity: str) -> np.ndarray | None:
    """Each ``entity`` row's geographic clone, or ``None`` (microcosm#931).

    A row's clone is its household's ``household_clone_index``, as
    :func:`geographic_clone_zero_rows` reads it: a person's household's, or
    that of the household a benefit unit's members share, through the person
    table's memberships, which a stage's frame always carries.
    ``frs_take_up`` and ``frs_person_draws`` consume the household column
    alone, so their draws count within each clone without reading another
    table's index. A frame without the column (a unit fixture) is one clone
    and gives ``None``.
    """

    household = frame.table("household")
    column = ladder_clone_index_column("household")
    if column not in household.columns:
        return None
    return _household_values_on_rows(frame, entity, household[column].to_numpy())


def _household_values_on_rows(
    frame: Frame, entity: str, values: np.ndarray
) -> np.ndarray:
    """``values``, one per household row, on each ``entity`` row: a person's
    household's, or that of the household a benefit unit's members share.
    The refusals name no id, count or value."""

    household = frame.table("household")
    by_household = pd.Series(
        values, index=household[UK_NATIONAL_SCHEMA.id_column("household")].to_numpy()
    )
    if entity == "household":
        return by_household.to_numpy()
    person = frame.table(UK_NATIONAL_SCHEMA.person_entity)
    on_person = person[UK_NATIONAL_SCHEMA.membership_column("household")].map(
        by_household
    )
    if on_person.isna().any():
        raise ValueError(
            "Every person needs a household on the frame to read its geographic clone."
        )
    if entity == UK_NATIONAL_SCHEMA.person_entity:
        return on_person.to_numpy()
    by_unit = (
        pd.Series(
            on_person.to_numpy(),
            index=person[UK_NATIONAL_SCHEMA.membership_column(entity)].to_numpy(),
        )
        .groupby(level=0)
        .first()
    )
    table = frame.table(entity)
    on_unit = table[UK_NATIONAL_SCHEMA.id_column(entity)].map(by_unit)
    if on_unit.isna().any():
        raise ValueError(f"A {entity} without members has no geographic clone to read.")
    return on_unit.to_numpy()


@dataclass(frozen=True)
class _TakeUpSignal:
    """One flag's weighted share over its draw's population.

    ``nested_rows`` marks the units that claim the extended hours without the
    universal hours, and ``nested_violations`` counts them, for the nested
    flag only.
    """

    share: float
    target: float
    unique_count: int
    population: np.ndarray
    weights: np.ndarray
    nested_violations: int | None
    nested_rows: np.ndarray | None = None


def _measure_take_up_signal(
    frame: Frame,
    entity: str,
    output: str,
    key: str,
    contract: UKTakeUpContract,
    clone_zero: np.ndarray | None = None,
) -> _TakeUpSignal | str:
    """One flag's share at the frame's weights, or why it cannot be measured.

    The flag's distinct values are counted in geographic clone 0's rows,
    ``clone_zero``, as one clone counts them (microcosm#931); without it, in
    every row, as the terminal gate counts them.
    """

    table = frame.table(entity)
    if output not in table.columns:
        return "missing stochastic column."
    values = np.asarray(table[output], dtype=bool)
    counted = values if clone_zero is None else values[clone_zero]
    unique_count = int(pd.Series(counted).nunique(dropna=False))
    weights = np.asarray(frame.resolve_weights(entity).values, dtype=np.float64)
    population = np.ones(values.shape, dtype=bool)
    if key == UK_UNDER_TWO_USAGE_SIGNAL_KEY:
        # The rate is a share of the children under 2 in units that claim
        # the working-parent hours; every other person keeps 30 hours.
        benunit_table = frame.table("benunit")
        population = under_two_children(table) & person_unit_flag(
            table,
            benunit_table,
            benunit_table[UK_EXTENDED_CHILDCARE_OUTPUT].to_numpy(),
        )
    if not population.any() or float(weights[population].sum()) <= 0.0:
        return (
            "no unit in the draw's population carries weight; the take-up "
            "share cannot be measured."
        )
    share = float(
        np.average(values[population].astype(float), weights=weights[population])
    )
    if key == UK_UNDER_TWO_USAGE_SIGNAL_KEY:
        # Each child's rate is its age's: the target is their weighted mean.
        target = float(
            np.average(
                under_two_usage_rates(table, contract)[population],
                weights=weights[population],
            )
        )
    else:
        target = _target_share(table, key, contract, weights)
    nested = None
    nested_rows = None
    if (
        output == UK_UNIVERSAL_CHILDCARE_OUTPUT
        and UK_UNIVERSAL_CHILDCARE_NESTED_UNDER in table.columns
    ):
        # Nested draw: P(universal | extended) = 1, so no benefit unit
        # claims the extended hours without the universal ones.
        extended = np.asarray(table[UK_UNIVERSAL_CHILDCARE_NESTED_UNDER], dtype=bool)
        nested_rows = extended & ~values
        nested = int(nested_rows.sum())
    return _TakeUpSignal(
        share=share,
        target=target,
        unique_count=unique_count,
        population=population,
        weights=weights,
        nested_violations=nested,
        nested_rows=nested_rows,
    )


def uk_take_up_signal_receipt(
    frame: Frame,
    *,
    outputs: Iterable[tuple[str, str, str]],
    contract: UKTakeUpContract | None,
) -> dict[str, object]:
    """The drawn flags' shares at the stage's weights, for its stage gate.

    ``contract`` may be None where every output's target is a stored rate
    column (:data:`UK_TAKE_UP_SIGNAL_RATE_COLUMNS`).

    The terminal ``uk_take_up_signal`` gate measures the same flags at the
    calibrated weights; a stage gate reads this receipt so that a draw defect
    fails where it is drawn, apart from calibration's drift (María's ruling of
    2026-10-29, microcosm#1095). The receipt is aggregate-only (UKDS disclosure
    control): a share or a target is given only where three or more source
    households carry the flag's population, whose support is a band.

    The population's support and the flag's distinct values are counted in
    geographic clone 0's rows (:func:`geographic_clone_zero_rows`;
    microcosm#931): each clone draws its own flags, and the under-2 usage
    population with them, so a count over every clone would grow with the
    clone count. The share and the target are measured over every clone, so
    each is withheld where one or two source households carry the population
    in clone 0's rows or over every clone: clone 0 can carry none of a
    population that one or two households carry in the other clones.
    """

    sources: dict[str, np.ndarray] = {}
    clone_zero: dict[str, np.ndarray] = {}
    flags: list[dict[str, object]] = []
    for entity, output, key in outputs:
        row: dict[str, object] = {"output": f"{entity}.{output}", "rate_key": key}
        if key == UK_UNDER_TWO_USAGE_SIGNAL_KEY:
            row["under_two_usage"] = True
        if entity not in clone_zero:
            clone_zero[entity] = geographic_clone_zero_rows(frame, entity)
        measured = _measure_take_up_signal(
            frame, entity, output, key, contract, clone_zero[entity]
        )
        if isinstance(measured, str):
            row["unmeasured"] = measured
            flags.append(row)
            continue
        if entity not in sources:
            # On the clone-first spine geographic_expand writes
            # source_household_id before this stage runs, so the shared reader
            # counts a household's geographic clones once; a frame without the
            # column or copy lineage (unit fixtures) counts each household as
            # its own source (microcosm#931).
            sources[entity] = record_source_households(
                frame, entity, stage="The take-up signal receipt", before_copies=True
            )
        support = distinct_count(
            sources[entity],
            measured.population & clone_zero[entity],
            measured.weights,
        )
        carriers = distinct_count(
            sources[entity], measured.population, measured.weights
        )
        # The figures are measured over every clone: withheld on either count.
        withheld_on = carriers if 0 < carriers < UK_DISCLOSURE_FLOOR else support
        row["population_support"] = support_band(support)
        row["target"] = small_cell_share(measured.target, withheld_on)
        row["weighted_share"] = small_cell_share(measured.share, withheld_on)
        row["distinct_values"] = measured.unique_count
        if measured.nested_rows is not None:
            # The source households whose units break the nesting, over every
            # clone: zero exactly when no unit does (microcosm#931).
            row["extended_without_universal_units"] = extreme_count(
                distinct_count(sources[entity], measured.nested_rows)
            )
        flags.append(row)
    return {
        "weights": "household weights at the stage, before calibration",
        "flags": flags,
    }


def _target_share(
    table: pd.DataFrame,
    key: str,
    contract: UKTakeUpContract | None,
    weights: np.ndarray,
) -> float:
    if key in UK_TAKE_UP_SIGNAL_RATE_COLUMNS:
        # The flag is drawn from the row's own rate (microcosm#1521).
        rates = pd.to_numeric(table[key], errors="raise").to_numpy(dtype=float)
        return float(np.average(rates, weights=weights))
    if contract is None:
        raise ValueError(f"The take-up signal target {key!r} needs the contract.")
    if key == "uc_childcare":
        return float(np.average(uc_childcare_rates(table, contract), weights=weights))
    if key == "universal_childcare":
        # The contract rate is conditional on not claiming the extended
        # hours; the flag's share is the nested draw's marginal.
        return universal_childcare_marginal_rate(contract)
    if key != "scp":
        return contract.rate(key)
    age = pd.to_numeric(table["age"], errors="coerce").fillna(0).to_numpy()
    targets = np.where(
        age < 6,
        contract.rate("scp_under_6"),
        contract.rate("scp_6_plus"),
    )
    return float(np.average(targets, weights=weights))
