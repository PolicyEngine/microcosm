"""UK steps build their result without copying their input frame's tables.

Each step function used to copy the tables of its input frame and pass the
copies to ``uk_national_frame``, which copied them again. A step now takes a
table it writes to from ``copy_for_pandas_writes``, a new DataFrame over the
same data, and passes a table it only reads as it is, so under pandas
copy-on-write the result holds the input's memory for every column the step
does not write.

For every function in :data:`STEPS`, the tests run it on synthetic records and
check that:

- each column the step leaves unchanged is the input's memory;
- the input frame's contents are what they were before the step;
- the result's mass log starts with the input's, and its metadata is what
  ``uk_national_frame`` builds for the input's time period;
- the result's contents have the digest recorded at the commit before the step
  stopped copying, so no value, data type or row order moved.

A step that fits a model, or whose values go through a BLAS product, can round
its last digit differently on another machine. Its digest is recorded per
operating system and machine, and its check skips where none is recorded or
the libraries that compute it have other versions than it was recorded with.
Every other digest holds on every platform. Two of those steps draw childcare
hours from SciPy's normal quantile, whose last bit depends on the machine, so
their results' floats are rounded before they are digested.

Three steps also hand the rules engine a frame of their own, which no result
shows; those frames are checked to share the input's memory too.
"""

from __future__ import annotations

import platform
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import (
    carers_allowance_take_up,
    child_benefit_take_up,
    childcare_copy_take_up,
    frs_annual_income,
    frs_council_tax,
    frs_disability,
    frs_education,
    frs_education_grants,
    frs_employment,
    frs_household_draws,
    frs_legacy_proxies,
    frs_person_draws,
    frs_relationships,
    frs_take_up,
    legacy_closure_take_up,
    pension_credit_take_up,
    pip_points,
    private_school_attendance,
    student_loans,
    trading_allowance_receipts,
    tv_licence_holding,
    uc_capital_coherence,
    uc_deduction_attributes,
    uc_housing_costs_claim,
    uc_limited_capability,
    uc_new_claimant_draw,
    uc_reporter_redraw,
    uc_take_up,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame, uk_time_period
from microcosm.frame import Frame
from test_support.locked_versions import locked_versions
from test_support.microcosm_build import (
    uk_child_benefit_take_up as child_benefit_fixtures,
)
from test_support.microcosm_build import uk_frs_disability as disability_fixtures
from test_support.microcosm_build import uk_frs_stochastic as stochastic_fixtures
from test_support.microcosm_build import uk_student_loans as student_loan_fixtures
from test_support.microcosm_build.fragmented_tables import (
    fragmentation_warning_messages,
    with_fragmented_table,
)
from test_support.microcosm_build.frame_contents import (
    frame_columns_in_other_memory,
    frame_contents_sha256,
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.uk_survey_population import (
    FRS_TABS,
    StandInUKEngine,
    survey_population,
    survey_stage,
)

#: The variables the steps ask the engine for at the benefit unit or household.
_ENGINE_ENTITIES = {
    **dict.fromkeys(
        (
            "child_benefit_entitlement",
            "guarantee_credit",
            "is_pension_credit_eligible",
            "legacy_benefits_closed",
            "pension_credit_assessable_capital",
            "pension_credit_deemed_income",
            "has_mixed_age_couple_pension_credit_saving",
            "savings_credit",
            "uc_LCWRA_element",
            "uc_housing_costs_element",
            "uc_income_reduction",
            "uc_maximum_amount",
            "universal_credit",
        ),
        "benunit",
    ),
    **dict.fromkeys(
        (
            "hbai_household_net_income",
            "household_benefits",
            "household_equivalisation_bhc",
            "household_market_income",
            "tv_licence_free_licence_share",
        ),
        "household",
    ),
}
_CHILD_FLAGS = (
    "age_under_18",
    "is_child_or_qualifying_young_person_for_child_benefit",
    "is_child_or_qualifying_young_person_for_universal_credit",
)


# The one branch of the engine's parameters a step reads: private school
# attendance by income percentile.
_ENGINE_PARAMETERS = SimpleNamespace(
    gov=SimpleNamespace(
        simulation=SimpleNamespace(
            private_school_vat=SimpleNamespace(
                private_school_attendance_rate={
                    str(percentile): percentile / 100 for percentile in range(0, 101, 5)
                },
                private_school_factor=0.5,
            )
        )
    )
)


class _Engine(StandInUKEngine):
    """The stand-in engine, keeping each frame a step hands it."""

    def __init__(self) -> None:
        answers = {
            **dict.fromkeys(
                _CHILD_FLAGS,
                lambda frame: frame.table("person")["age"].to_numpy() < 16,
            ),
            "attends_private_school_random_draw": lambda frame: frame.table("person")[
                "attends_private_school_random_draw"
            ].to_numpy(),
            "household_weight": lambda frame: (
                frame.weights_for("household").values * 1_000.0
            ),
            "household_equivalisation_bhc": lambda frame: np.ones(
                len(frame.table("household"))
            ),
        }
        super().__init__(
            entities=_ENGINE_ENTITIES, answers=answers, parameters=_ENGINE_PARAMETERS
        )
        self.frames: list[Frame] = []

    def materialize(self, frame, variables, period, *, dataset_period=None):
        self.frames.append(frame)
        return super().materialize(
            frame, variables, period, dataset_period=dataset_period
        )

    def simulation_batches(self, frame) -> int:
        return 2


class _Contract(stochastic_fixtures._Contract):
    """Invented take-up rates for every key the steps read."""

    rates = {
        **stochastic_fixtures._Contract.rates,
        "carers_allowance_newly_entitled": 0.6,
        "pension_credit_guarantee_credit": 0.69,
        "pension_credit_newly_entitled": 0.5,
        "pension_credit_savings_credit_only": 0.37,
        "tv_licence_evasion_rate": 0.12,
        "tv_licence_required_rate": 0.9,
    }


_CONTRACT = _Contract()
_POPULATION_POLICY = frs_take_up.UKTakeUpPopulationPolicy(
    adult_age=18, state_pension_age=66, instant="2024-01-01", source="fixture"
)


@dataclass(frozen=True)
class _Step:
    """One step function: how to call it and the contents its result had.

    ``digest`` is the recorded SHA-256 of the result's contents, or one per
    ``(platform.system(), platform.machine())``. ``on_copies`` is whether the
    step runs after the steps that copy households, and ``without`` names the
    input columns to leave out. ``digest_rounded`` is whether the result's
    floats are rounded before they are digested.
    """

    run: Callable[[Frame, _Engine], Frame]
    digest: str | dict[tuple[str, str], str]
    on_copies: bool = True
    without: tuple[str, ...] = ()
    digest_rounded: bool = False

    def input_frame(self) -> Frame:
        return with_receipts(
            with_platform_independent_floats(
                survey_population(copies=self.on_copies, without=self.without)
            )
        )

    def contents_sha256(self, result: Frame) -> str:
        if self.digest_rounded:
            result = with_platform_independent_floats(result)
        return frame_contents_sha256(result)


def _add_frs_education_grant_split(frame: Frame, engine: _Engine) -> Frame:
    names = frs_education_grants.UK_EDUCATION_GRANT_CAPACITY_PREDICTORS
    return frs_education_grants.add_frs_education_grant_split(
        frame,
        capacities=engine.materialize(frame, names, "2024"),
        policy=frs_education_grants.UKDSAPolicy(0.0, "2024-01-01", "fixture"),
        policy_year=2024,
    )


def _add_frs_legacy_proxies(frame: Frame, engine: _Engine) -> Frame:
    return frs_legacy_proxies.add_frs_legacy_proxies(
        frame,
        FRS_TABS,
        stage=survey_stage("frs_legacy_proxies"),
        state_pension_age=np.full(len(frame.table("person")), 66.0),
        policy=frs_legacy_proxies.UKLegacyJSAPolicy(16.0, "2024-01-01", "fixture"),
    )


def _add_frs_person_draws(frame: Frame, engine: _Engine) -> Frame:
    # Where policyengine-uk is installed the step reads its thresholds too.
    with mock.patch.object(frs_person_draws, "_installed_uk_system", lambda: None):
        return frs_person_draws.add_frs_person_draws(frame, contract=_CONTRACT)


def _level_scottish_council_tax(frame: Frame, engine: _Engine) -> Frame:
    return frs_council_tax.UKScottishCouncilTaxLevelStageTransform(
        stage=survey_stage("scottish_council_tax_level"),
        level=frs_council_tax.ScottishCouncilTaxLevel(total=50_000_000.0, receipt={}),
    )(frame)


def _redraw_carers_allowance_take_up(frame: Frame, engine: _Engine) -> Frame:
    return carers_allowance_take_up.redraw_carers_allowance_take_up(
        frame,
        engine=engine,
        contract=_CONTRACT,
        policy=carers_allowance_take_up.UKCarersAllowancePolicy(
            min_hours=35.0,
            earnings_limit=151.0,
            weekly_rate=81.9,
            instant="2024-04-30",
            source="fixture",
        ),
    ).frame


def _redraw_child_benefit_take_up(frame: Frame, engine: _Engine) -> Frame:
    return child_benefit_take_up.redraw_child_benefit_take_up(
        frame,
        engine=engine,
        statistics=child_benefit_fixtures._statistics(
            {age: 0.7 + age / 100 for age in range(16)}
        ),
        # Within the stand-in engine's incomes, so families differ by charge.
        thresholds=child_benefit_take_up.UKChildBenefitChargeThresholds(
            phase_out_start=2_000.0, phase_out_end=5_000.0
        ),
        minimum_source_households=1,
    ).frame


def _redraw_uc_take_up(frame: Frame, engine: _Engine) -> Frame:
    targets = {
        (family, band): 2_000.0
        for family, _ in uc_take_up.UC_FAMILY_TYPES
        for band in range(len(uc_take_up.UC_AWARD_BAND_LABELS))
    }
    return uc_take_up.redraw_uc_take_up(
        frame,
        engine=engine,
        population_policy=_POPULATION_POLICY,
        targets=targets,
        closure_rates={"all": 0.8},
        minimum_pool_sources=1,
    ).frame


def _store_pip_points(frame: Frame, engine: _Engine) -> Frame:
    groups = [name for name, _, _ in pip_points.PIP_AGE_GROUPS]
    totals = {
        "daily_living": np.arange(pip_points.PIP_OPEN_BAND_POINTS + 1),
        "mobility": np.asarray(pip_points.PIP_MOBILITY_TOTALS),
    }
    equal_shares = {
        component: (points, np.full(len(points), 100.0 / len(points)))
        for component, points in totals.items()
    }
    return pip_points.store_pip_points(
        frame,
        distributions={
            component: dict.fromkeys((*groups, pip_points.PIP_ALL_AGES), shares)
            for component, shares in equal_shares.items()
        },
    ).frame


def _store_private_school_attendance(frame: Frame, engine: _Engine) -> Frame:
    # microdf ranks incomes where the engine is installed; a person's income
    # rank among these people stands in for it.
    def percentiles(net_income: np.ndarray, weights: np.ndarray) -> np.ndarray:
        ranks = np.argsort(np.argsort(net_income, kind="stable"), kind="stable")
        return ranks * 100 // len(ranks)

    with mock.patch.object(
        private_school_attendance, "_net_income_percentiles", percentiles
    ):
        return private_school_attendance.store_private_school_attendance(
            frame, engine=engine, calibration_year=2025
        ).frame


def _assign_tv_licence_holding(frame: Frame, engine: _Engine) -> Frame:
    answers = engine.materialize(
        frame,
        (
            "tv_licence_free_licence_share",
            "hbai_household_net_income",
            "household_equivalisation_bhc",
        ),
        "2024",
    )
    free = answers["tv_licence_free_licence_share"] > 0
    recipient = pd.DataFrame(
        {**answers, "tv_licence_free_licence_share": free.astype(float)}
    )
    return tv_licence_holding.assign_tv_licence_holding(
        frame, recipient=recipient, contract=_CONTRACT
    ).frame


STEPS: dict[str, _Step] = {
    "frs_annual_income.add_frs_annual_income_spells": _Step(
        lambda frame, engine: (
            frs_annual_income.add_frs_annual_income_spells(
                frame, FRS_TABS, stage=survey_stage("frs_annual_income_spells")
            ).frame
        ),
        digest="60e61337b6442749814f35dbc2381523ada05217827e44325664c60979c03890",
        on_copies=False,
    ),
    "frs_council_tax.add_frs_council_tax": _Step(
        lambda frame, engine: frs_council_tax.add_frs_council_tax(
            frame, FRS_TABS, stage=survey_stage("frs_council_tax")
        ),
        digest="74f61c367c431126f05b063bc6ebec57ce6c1f2045794418f508ef0b6821d138",
        on_copies=False,
        without=("council_tax",),
    ),
    "frs_council_tax.UKScottishCouncilTaxLevelStageTransform.__call__": _Step(
        _level_scottish_council_tax,
        digest={
            (
                "Darwin",
                "arm64",
            ): "0e38fa4783c336b302d97bc67c09065472768d4a06704d9303efa93a090e7d46"
        },
        on_copies=False,
    ),
    "frs_disability.add_frs_disability": _Step(
        lambda frame, engine: frs_disability.add_frs_disability(
            frame,
            category_rates=disability_fixtures._category_rates(),
            flag_rates=disability_fixtures._flags(),
            carer_min_hours=35.0,
        ),
        digest="00a8445b0afb141574353ea5ada5405c6ba6785bace19a38d377f3528a5a53be",
        on_copies=False,
        without=(
            "cares_for_severely_disabled_person",
            "pip_dl_category",
            "pip_m_category",
        ),
    ),
    "frs_education.add_frs_education": _Step(
        lambda frame, engine: frs_education.add_frs_education(
            frame, FRS_TABS, stage=survey_stage("frs_education")
        ),
        digest="e9762d860e06365734f03175c9a5c496db9f1c1780565f70d4cfd71ad2dab8fd",
        on_copies=False,
        without=frs_education.FRS_EDUCATION_OUTPUT_COLUMNS,
    ),
    "frs_education_grants.add_frs_education_grant_split": _Step(
        _add_frs_education_grant_split,
        digest="7780bf4e8f33465cbe85cd248489c2ee7f4203ddd491a674da841d1447d2b31f",
        on_copies=False,
    ),
    "frs_employment.add_frs_employment": _Step(
        lambda frame, engine: frs_employment.add_frs_employment(
            frame, FRS_TABS, stage=survey_stage("frs_employment")
        ),
        digest="acab0c93e3efba193ee2aee61db5fd3addb44a6e66516d22b2b93e66bc2ddbee",
        on_copies=False,
        without=("employment_status",),
    ),
    "frs_household_draws.add_frs_household_draws": _Step(
        lambda frame, engine: frs_household_draws.add_frs_household_draws(
            frame, contract=_CONTRACT
        ),
        digest="37e38105d882e6fe17be7a050abd66ad1c0ecd13cd850861eabef64ae935f964",
        on_copies=False,
    ),
    "frs_legacy_proxies.add_frs_legacy_proxies": _Step(
        _add_frs_legacy_proxies,
        digest="2d9c00d5552981a46a1ffb45e413c3375fb71b7561ce677f9e210ceda07c7ffe",
        on_copies=False,
    ),
    "frs_person_draws.add_frs_person_draws_with_receipt": _Step(
        _add_frs_person_draws,
        digest="f81ee575b0068de0efcf4d5ae74b7794a08caaf73bab25d92fee93047a25ad71",
        on_copies=False,
        without=("attends_private_school_random_draw",),
    ),
    "frs_relationships.add_frs_relationships": _Step(
        lambda frame, engine: frs_relationships.add_frs_relationships(
            frame, FRS_TABS, stage=survey_stage("frs_relationships")
        )[1],
        digest="9fe788642a9b171271f73cc95d42ec6dd366cf6d8c77ac3727eca8b88e2b60dc",
        on_copies=False,
    ),
    "frs_take_up.add_frs_take_up": _Step(
        lambda frame, engine: frs_take_up.add_frs_take_up(
            frame, contract=_CONTRACT, population_policy=_POPULATION_POLICY
        ),
        digest="b6a5dd45b8ae670f0192dcb0b8f794bcad495080b274c3d23fa700e73249ca80",
        on_copies=False,
        without=(
            *frs_take_up.FRS_TAKE_UP_OUTPUT_COLUMNS,
            frs_take_up.UK_UNDER_TWO_USAGE_OUTPUT,
        ),
        digest_rounded=True,
    ),
    "carers_allowance_take_up.redraw_carers_allowance_take_up": _Step(
        _redraw_carers_allowance_take_up,
        digest="5483aa6b8789c68d54f4aea3193b7ea2a6510f2042972dc2d06cdbe1b3efcf3e",
    ),
    "child_benefit_take_up.redraw_child_benefit_take_up": _Step(
        _redraw_child_benefit_take_up,
        digest="c1dd73273c9ff2202799c223fdc4bc0f971e4e6abc76ba714b892f3768f8a552",
    ),
    "childcare_copy_take_up.redraw_childcare_copy_take_up": _Step(
        lambda frame, engine: childcare_copy_take_up.redraw_childcare_copy_take_up(
            frame, contract=_CONTRACT
        ),
        digest="0594a4ffa518b6b774548da7e17315b43cb3b42ff54d6ae5101e0eac9e07063f",
        digest_rounded=True,
    ),
    "legacy_closure_take_up.assign_uc_claim_at_legacy_closure": _Step(
        lambda frame, engine: (
            legacy_closure_take_up.assign_uc_claim_at_legacy_closure(
                frame, rates={"all": 0.8}
            ).frame
        ),
        digest="9f8178e193479c8284e38d50933c66d24c3c202e293ebe2a3a1dd80b03e26663",
    ),
    "pension_credit_take_up.redraw_pension_credit_take_up": _Step(
        lambda frame, engine: (
            pension_credit_take_up.redraw_pension_credit_take_up(
                frame, engine=engine, contract=_CONTRACT
            ).frame
        ),
        digest="3b4d28ee9d7e938e78a917376fcb62dd7cbf1cf8e657f523ed48e8086d8e3de2",
    ),
    "pip_points.store_pip_points": _Step(
        _store_pip_points,
        digest="01b3eacbc1c2dd97939d557e7f8561048b2c179297a07f26ccd37c38135760c2",
    ),
    "private_school_attendance.store_private_school_attendance": _Step(
        _store_private_school_attendance,
        digest="a56815f0bcd6f0f4eb1c05d57929f70237e8904efb7e483f86badee7072adc9b",
    ),
    "student_loans.assign_student_loan_plans": _Step(
        lambda frame, engine: (
            student_loans.assign_student_loan_plans(
                frame,
                stocks=student_loan_fixtures._stocks(plan_2=40_000.0, plan_5=10_000.0),
                year=2025,
            ).frame
        ),
        digest="854d5f512406821dd186f4540b583e29ff23bacda6bda6b067cec882d2be1c28",
    ),
    "trading_allowance_receipts.store_trading_allowance_claim_status": _Step(
        lambda frame, engine: (
            trading_allowance_receipts.store_trading_allowance_claim_status(frame).frame
        ),
        digest="a8af35b1ca7557e5bf99ce23c088d6a38fa801075ba56ab5904e74f242c068cc",
    ),
    "tv_licence_holding.assign_tv_licence_holding": _Step(
        _assign_tv_licence_holding,
        digest={
            (
                "Darwin",
                "arm64",
            ): "9b43bfb2f68660b2d5875679cdd77fcedc37bb1bd696490aae1ffc0bed344d16"
        },
    ),
    "uc_capital_coherence.cohere_uc_capital": _Step(
        lambda frame, engine: (
            uc_capital_coherence.cohere_uc_capital(frame, minimum_cell_donors=1).frame
        ),
        digest="823b9cfe450e8cc67355ffd149df6212301654370b34981ff438b46a8858a1a2",
    ),
    "uc_deduction_attributes.assign_uc_deduction_attributes": _Step(
        lambda frame, engine: (
            uc_deduction_attributes.assign_uc_deduction_attributes(
                frame,
                resource=uc_deduction_attributes.load_uc_deduction_distributions(),
            ).frame
        ),
        digest="4695ba5013637daac19ed0db72e5d9065615c30ccab78e49d651947832d3eacf",
    ),
    "uc_housing_costs_claim.assign_uc_housing_costs_claim": _Step(
        lambda frame, engine: (
            uc_housing_costs_claim.assign_uc_housing_costs_claim(
                frame,
                engine_answers=engine.materialize(
                    frame,
                    uc_housing_costs_claim.UC_HOUSING_COSTS_CLAIM_ENGINE_VARIABLES,
                    "2024",
                ),
            ).frame
        ),
        digest="a4815d079d6060b0f72066e71bd0f0adf3bad18adf6912d3f783f63102620d28",
    ),
    "uc_limited_capability.assign_uc_limited_capability": _Step(
        lambda frame, engine: (
            uc_limited_capability.assign_uc_limited_capability(
                frame,
                engine_answers=engine.materialize(
                    frame,
                    uc_limited_capability.UC_LIMITED_CAPABILITY_ENGINE_VARIABLES,
                    "2024",
                ),
            ).frame
        ),
        digest="db3fdaec3828cc1dd12f6cf42cef40179b8b17aceb0cb7db3d69de2eb69d20ee",
    ),
    "uc_new_claimant_draw.assign_uc_new_claimant_draw": _Step(
        lambda frame, engine: (
            uc_new_claimant_draw.assign_uc_new_claimant_draw(
                frame,
                engine_answers=engine.materialize(
                    frame, uc_new_claimant_draw.UC_NEW_CLAIMANT_ENGINE_VARIABLES, "2024"
                ),
            ).frame
        ),
        digest="ce290515636ee426e8892f8a7f3a015ab1f052f24236f7137afa605523f8c226",
    ),
    "uc_reporter_redraw.redraw_spi_reported_uc": _Step(
        lambda frame, engine: (
            uc_reporter_redraw.redraw_spi_reported_uc(frame, engine=engine).frame
        ),
        digest={
            (
                "Darwin",
                "arm64",
            ): "c58687c74930b65e977dfd70e5b55ffc55dc31603b7ff68b7cea77e4ea60ac95"
        },
    ),
    "uc_take_up.redraw_uc_take_up": _Step(
        _redraw_uc_take_up,
        digest="e048f0adecf431b28f4972ab26d6ec23bcda4783dc9559ad7ab37e2e0a9a0b19",
    ),
}


#: The libraries the digests recorded per machine were computed with.
_RECORDED_DEPENDENCIES = {
    "numpy": "2.4.6",
    "pandas": "3.0.3",
    "scipy": "1.17.1",
    "scikit-learn": "1.9.1",
    "quantile-forest": "1.5.0",
}


@pytest.fixture(params=STEPS)
def step_name(request) -> str:
    return request.param


def _recorded_digest(name: str, observed: str) -> str:
    """The digest recorded for step ``name`` on this machine, or a skip."""

    recorded = STEPS[name].digest
    if isinstance(recorded, str):
        return recorded
    here = (platform.system(), platform.machine())
    if here not in recorded:
        warnings.warn(
            f"No digest of {name} is recorded for {here}; it gave {observed}.",
            stacklevel=2,
        )
        pytest.skip(f"The digest of {name} is recorded on {sorted(recorded)} only.")
    installed = {library: version(library) for library in _RECORDED_DEPENDENCIES}
    if installed != _RECORDED_DEPENDENCIES:
        pytest.skip(
            f"The digest of {name} was recorded with {_RECORDED_DEPENDENCIES}, "
            f"not {installed}."
        )
    return recorded[here]


def test_the_machine_digests_were_recorded_with_the_locked_library_versions() -> None:
    """A lock change that moves these libraries must record those digests again,
    which would otherwise only skip."""

    assert _RECORDED_DEPENDENCIES == locked_versions(_RECORDED_DEPENDENCIES)


def test_step_result_shares_the_columns_it_leaves_unchanged(step_name: str) -> None:
    step = STEPS[step_name]
    source = step.input_frame()

    result = step.run(source, _Engine())

    assert frame_columns_in_other_memory(result, source) == {}


def test_step_leaves_its_input_unchanged_and_carries_its_receipts(
    step_name: str,
) -> None:
    step = STEPS[step_name]
    source = step.input_frame()
    before = frame_contents_sha256(source)

    result = step.run(source, _Engine())

    assert frame_contents_sha256(source) == before
    assert frame_contents_sha256(result) != before
    assert result.mass_log[: len(source.mass_log)] == source.mass_log
    rebuilt = uk_national_frame(
        person=result.table("person"),
        benunit=result.table("benunit"),
        household=result.table("household"),
        household_weights=result.weights_for("household").values,
        time_period=uk_time_period(source),
    )
    assert result.metadata == rebuilt.metadata


def test_step_adds_columns_to_a_table_of_many_blocks_without_a_warning(
    step_name: str,
) -> None:
    """pandas warns when a column is inserted into a table of over 100 blocks.

    A build's person and household tables can hold one block per column, and a
    table from ``copy_for_pandas_writes`` keeps them.
    """

    step = STEPS[step_name]
    source = step.input_frame()

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        for entity in ("person", "household"):
            step.run(with_fragmented_table(source, entity), _Engine())

    assert fragmentation_warning_messages(recorded) == []


def test_step_result_has_the_recorded_contents(step_name: str) -> None:
    step = STEPS[step_name]

    observed = step.contents_sha256(step.run(step.input_frame(), _Engine()))

    assert observed == _recorded_digest(step_name, observed)


@pytest.mark.parametrize(
    "engine_step_name",
    [
        "pension_credit_take_up.redraw_pension_credit_take_up",
        "uc_reporter_redraw.redraw_spi_reported_uc",
        "uc_take_up.redraw_uc_take_up",
    ],
)
def test_frame_a_step_hands_the_engine_shares_the_input_columns(
    engine_step_name: str,
) -> None:
    step = STEPS[engine_step_name]
    source = step.input_frame()
    engine = _Engine()

    step.run(source, engine)

    own_frames = [frame for frame in engine.frames if frame is not source]
    assert own_frames
    for frame in own_frames:
        assert frame_columns_in_other_memory(frame, source) == {}
