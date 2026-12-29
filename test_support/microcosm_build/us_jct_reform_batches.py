"""JCT reform batches against policyengine-us: the fixture households and the
comparison each reform runs.

``engine_workflow/us/test_us_jct_reform_batches.py`` counts system clones and
exercises the two refusals. The comparison of each shipped JCT reform with the
construction that passed ``reform=`` as well runs once per reform, spread over
``test_us_jct_reform_batches_part_1.py`` to ``_part_3.py`` by
``JCT_REFORM_PARTS``; each file runs in its own pytest process, so the US
engine job can run them side by side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
)

#: The positions in ``US_JCT_TAX_EXPENDITURE_REFORMS`` of the reforms each
#: part file compares, part 1 first. ``test_us_jct_reform_batches.py`` checks
#: that they hold each shipped reform once and that each part has its file.
JCT_REFORM_PARTS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10))


#: (state_fips, persons, tax-unit HSA deduction, SPM-unit childcare). One tax
#: unit, SPM unit and family per household; the first two persons of a
#: household are its head and spouse. Each JCT reform's variable is nonzero
#: for at least one household.
_JCT_HOUSEHOLDS = (
    (
        6,
        (
            {
                "age": 45,
                "employment_income_before_lsr": 300_000.0,
                "real_estate_taxes": 12_000.0,
                "home_mortgage_interest": 20_000.0,
                "charitable_cash_donations": 8_000.0,
                "other_medical_expenses": 40_000.0,
            },
            {"age": 44},
        ),
        0.0,
        0.0,
    ),
    (
        36,
        (
            {
                "age": 50,
                "self_employment_income_before_lsr": 120_000.0,
                # Self-employed premiums are defined only for people marked
                # self-employed.
                "is_self_employed": True,
                "health_insurance_premiums": 9_000.0,
                "self_employed_pension_contributions_desired": 10_000.0,
            },
        ),
        0.0,
        0.0,
    ),
    (
        48,
        (
            {
                "age": 29,
                "employment_income_before_lsr": 60_000.0,
                "student_loan_interest": 2_500.0,
                "traditional_ira_contributions_desired": 6_000.0,
            },
        ),
        3_000.0,
        0.0,
    ),
    (
        6,
        (
            {"age": 38, "employment_income_before_lsr": 70_000.0},
            {"age": 36, "employment_income_before_lsr": 40_000.0},
            {"age": 4},
            {"age": 7},
        ),
        0.0,
        8_000.0,
    ),
    (
        24,
        (
            {
                "age": 61,
                "employment_income_before_lsr": 95_000.0,
                "charitable_cash_donations": 30_000.0,
                "real_estate_taxes": 9_000.0,
                "home_mortgage_interest": 15_000.0,
            },
        ),
        0.0,
        0.0,
    ),
)
#: Boolean person inputs and the value of a person who does not set one.
_BOOLEAN_INPUTS = {"is_self_employed": False}
#: Five households in batches of two: three batch engines per reform.
_BATCH_SIZE = 2
_BATCHES = 3
#: The 11-reform comparison runs two batches, which keeps its cost down: the
#: construction it compares with clones the reform's system once per batch.
_IDENTITY_BATCH_SIZE = 3


def _jct_frame() -> Frame:
    input_columns = sorted(
        {
            column
            for _, persons, _, _ in _JCT_HOUSEHOLDS
            for person in persons
            for column in person
        }
        - {"age"}
    )
    rows = []
    for household_id, (_, persons, _, _) in enumerate(_JCT_HOUSEHOLDS, start=1):
        for position, person in enumerate(persons):
            rows.append(
                {
                    "person_id": len(rows) + 1,
                    "person_household_id": household_id,
                    "person_tax_unit_id": household_id * 10,
                    "person_spm_unit_id": household_id * 100,
                    "person_family_id": household_id * 1_000,
                    # Head and spouse share a marital unit.
                    "person_marital_unit_id": household_id * 10_000
                    + max(position - 1, 0),
                    "age": float(person["age"]),
                    **{
                        column: person.get(column, _BOOLEAN_INPUTS.get(column, 0.0))
                        for column in input_columns
                    },
                }
            )
    person = pd.DataFrame(rows)
    for column in input_columns:
        person[column] = person[column].astype(
            bool if column in _BOOLEAN_INPUTS else np.float64
        )
    household_ids = np.arange(1, len(_JCT_HOUSEHOLDS) + 1, dtype="int64")
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {
                    "household_id": household_ids,
                    "state_fips": np.asarray(
                        [state for state, _, _, _ in _JCT_HOUSEHOLDS], "int64"
                    ),
                }
            ),
            "tax_unit": pd.DataFrame(
                {
                    "tax_unit_id": household_ids * 10,
                    "health_savings_account_ald": [
                        hsa for _, _, hsa, _ in _JCT_HOUSEHOLDS
                    ],
                }
            ),
            "spm_unit": pd.DataFrame(
                {
                    "spm_unit_id": household_ids * 100,
                    "spm_unit_pre_subsidy_childcare_expenses": [
                        childcare for _, _, _, childcare in _JCT_HOUSEHOLDS
                    ],
                }
            ),
            "family": pd.DataFrame({"family_id": household_ids * 1_000}),
            "marital_unit": pd.DataFrame(
                {
                    "marital_unit_id": np.unique(
                        person["person_marital_unit_id"].to_numpy()
                    )
                }
            ),
        },
        US_SCHEMA,
        {
            "household": Weights(
                np.ones(len(_JCT_HOUSEHOLDS), dtype=np.float64), WeightKind.DESIGN
            )
        },
    )


def _income_tax_given_reform_argument(
    builder, frame: Frame, reform_spec, system, *, batch_size: int
) -> np.ndarray:
    """The household income tax as each batch engine computed it when given
    ``reform=`` as well as the reform's system (the construction before
    microcosm 1.6 · 1). As there, the reform's batches share one reform
    system, built here and used by nothing else, so a later batch's clone
    copies only what earlier batches of this construction left in it. Each
    engine carries a ``baseline`` branch; at the installed engine's zero
    default elasticities it scores no labor-supply or capital-gains response,
    which a batch engine without that branch scores as zero too."""

    from policyengine_us import Microsimulation

    reform = builder._make_zero_variable_reform(
        system, reform_spec.neutralized_variable
    )
    reform_system = Microsimulation.default_tax_benefit_system(reform=reform)
    assert (
        builder._moved_behavioral_response_parameters(
            reform_system,
            Microsimulation.default_tax_benefit_system_instance,
            builder.PERIOD,
        )
        == []
    ), reform_spec.measure
    n_households = frame.n("household")
    income_tax = np.zeros(n_households, dtype=np.float64)
    for positions in builder.household_position_batches(n_households, batch_size):
        batch_frame = builder.select_households_by_position(frame, positions)
        simulation = Microsimulation(
            tax_benefit_system=reform_system,
            dataset=builder._dataset_from_frame(
                batch_frame,
                zero_variables=(reform_spec.neutralized_variable,),
                system=system,
                assert_no_formula_owned_columns=False,
                through_year=builder.PERIOD,
            ),
            reform=reform,
        )
        try:
            assert simulation.baseline is not None
            income_tax[positions] = builder._collapse_tax_unit(
                builder._calculate_array(simulation, "income_tax"),
                builder._tax_unit_to_household_positions(batch_frame),
                batch_frame.n("household"),
            )
            for response in builder.POST_EXPORT_BEHAVIORAL_RESPONSE_PARAMETERS:
                values = builder._calculate_array(simulation, response)
                assert not np.any(values), (reform_spec.measure, response)
        finally:
            builder.release_engine_simulation(simulation)
    return income_tax


def _count_system_clones(monkeypatch) -> list[int]:
    """Count whole tax-benefit-system clones (policyengine-core's
    ``TaxBenefitSystem.clone``, which policyengine-us 2.2.1's
    ``clone_spm_system`` calls)."""

    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

    clones = [0]
    real_clone = TaxBenefitSystem.clone

    def counting_clone(self, *args, **kwargs):
        clones[0] += 1
        return real_clone(self, *args, **kwargs)

    monkeypatch.setattr(TaxBenefitSystem, "clone", counting_clone)
    return clones


def _count_parameter_tree_copies(monkeypatch) -> list[int]:
    """Count private copies of a shared parameter tree: policyengine-us 2.2.1's
    ``SharedParameterPolicy.detach_parameters`` returning true. An engine that
    shares its system's policy copies the tree when a reform reaches it."""

    from policyengine_us.spm import SharedParameterPolicy

    copies = [0]
    real_detach = SharedParameterPolicy.detach_parameters

    def counting_detach(self, *args, **kwargs):
        copied = real_detach(self, *args, **kwargs)
        copies[0] += bool(copied)
        return copied

    monkeypatch.setattr(SharedParameterPolicy, "detach_parameters", counting_detach)
    return copies


@dataclass(frozen=True)
class JctBaseline:
    """What every reform's comparison in one part file shares: the release
    builder, the fixture frame, the baseline tax-benefit system and the
    baseline household income tax."""

    builder: object
    frame: Frame
    system: object
    n_households: int
    income_tax: np.ndarray


def jct_baseline() -> JctBaseline:
    """Build the baseline the comparisons share, on the fixture households in
    two batches."""

    builder = _load_builder_module()
    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    frame = _jct_frame()
    n_households = frame.n("household")
    assert (
        len(
            tuple(
                builder.household_position_batches(n_households, _IDENTITY_BATCH_SIZE)
            )
        )
        == 2
    )
    system = CountryTaxBenefitSystem()
    builder._assert_no_formula_owned_columns(frame)
    baseline = Microsimulation(
        dataset=builder._dataset_from_frame(
            frame, assert_no_formula_owned_columns=False, through_year=builder.PERIOD
        )
    )
    try:
        income_tax = builder._collapse_tax_unit(
            builder._calculate_array(baseline, "income_tax"),
            builder._tax_unit_to_household_positions(frame),
            n_households,
        )
    finally:
        builder.release_engine_simulation(baseline)
    return JctBaseline(builder, frame, system, n_households, income_tax)


def assert_reform_batches_match_the_reform_argument_construction(
    baseline: JctBaseline, reform_index: int
) -> None:
    """The shipped JCT reform at ``reform_index`` scores the same household
    income tax, byte for byte, on batch engines given the reform's system
    alone as on batch engines given ``reform=`` as well, and changes income
    tax for at least one fixture household."""

    from policyengine_us import Microsimulation

    builder = baseline.builder
    reform_spec = builder.US_JCT_TAX_EXPENDITURE_REFORMS[reform_index]
    expected = _income_tax_given_reform_argument(
        builder,
        baseline.frame,
        reform_spec,
        baseline.system,
        batch_size=_IDENTITY_BATCH_SIZE,
    )
    observed = builder._reform_household_income_tax(
        base_frame=baseline.frame,
        reform_spec=reform_spec,
        system=baseline.system,
        microsimulation_cls=Microsimulation,
        n_households=baseline.n_households,
        batch_size=_IDENTITY_BATCH_SIZE,
    )
    assert observed.dtype == expected.dtype == np.float64
    assert observed.tobytes() == expected.tobytes(), (
        reform_spec.measure,
        observed,
        expected,
    )
    assert np.any(observed != baseline.income_tax), (
        f"{reform_spec.measure}: the fixture does not reach "
        f"{reform_spec.neutralized_variable}"
    )
