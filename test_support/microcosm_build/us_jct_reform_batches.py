"""JCT reform branches against policyengine-us: the fixture households and the
comparison each reform runs.

Target compilation scores each JCT tax-expenditure reform in a temporary branch
of each household batch's current-law simulation, with the reform's variable
set to zero. ``engine_workflow/us/test_us_jct_reform_batches.py`` counts the
tax-benefit systems built and cloned during the branches and exercises the
refusals. The comparison of each shipped JCT reform's branches with batch
simulations given the reform that replaces the variable's formula with zero, as
``reform=`` as well as through their system, runs once per reform, spread over
``test_us_jct_reform_batches_part_1.py`` to ``_part_3.py`` by
``JCT_REFORM_PARTS``; each file runs in its own pytest process, so the US
engine job can run them side by side.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
    _soi,
)

#: The positions in ``US_JCT_TAX_EXPENDITURE_REFORMS`` of the reforms each
#: part file compares, part 1 first. ``test_us_jct_reform_batches.py`` checks
#: that they hold each shipped reform once and that each part has its file.
JCT_REFORM_PARTS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10))


#: (state_fips, persons, tax-unit HSA deduction, SPM-unit childcare). One tax
#: unit, SPM unit and family per household; the first two persons of a
#: household are its head and spouse, unless the second has the tax-unit role
#: of a dependent. Each JCT reform's variable is nonzero for at least one
#: household.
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
    # A dependent's traditional IRA deduction. policyengine-us 2.180.7's IRA
    # formulas count a value set on a branch with ``set_input`` as supplied,
    # so a branch for ``traditional_ira_contributions`` scores this tax unit
    # as the reform does only when the batch simulation calculated that
    # variable before the branch; otherwise the dependent's deduction becomes
    # 0 and the unit's income tax rises.
    (
        48,
        (
            {
                "age": 40,
                "employment_income_before_lsr": 60_000.0,
                "tax_unit_role_input": "HEAD",
            },
            {
                "age": 72,
                "employment_income_before_lsr": 4_800.0,
                "social_security_retirement": 42_000.0,
                "traditional_ira_contributions_desired": 2_000.0,
                "tax_unit_role_input": "DEPENDENT",
            },
        ),
        0.0,
        0.0,
    ),
)
#: Boolean person inputs and the value of a person who does not set one.
_BOOLEAN_INPUTS = {"is_self_employed": False}
#: Text person inputs and the value of a person who does not set one. A tax
#: unit's roles hold for its members when every member has one;
#: ``UNSPECIFIED`` leaves the engine to assign them by age, as no column does.
_TEXT_INPUTS = {"tax_unit_role_input": "UNSPECIFIED"}
_DEFAULT_INPUTS = {**_BOOLEAN_INPUTS, **_TEXT_INPUTS}
#: The tax-unit inputs IRS SOI rows require (``require_soi_filer_inputs``), at
#: policyengine-us 2.180.7's defaults.
_SOI_FILER_INPUTS = {
    "would_file_taxes_voluntarily": False,
    "takes_up_aca_if_eligible": True,
}
#: The target specs of the comparison's base pass. An IRS SOI row makes the
#: base pass calculate the SOI filer variable before household income tax, in
#: the order a build calculates them.
JCT_TARGET_SPECS = (
    _soi("agi_amount", "adjusted_gross_income"),
    _soi("taxable_returns", "count", taxable_only="true"),
)
#: Six households in batches of two: three batch simulations.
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
            dependent = person.get("tax_unit_role_input") == "DEPENDENT"
            rows.append(
                {
                    "person_id": len(rows) + 1,
                    "person_household_id": household_id,
                    "person_tax_unit_id": household_id * 10,
                    "person_spm_unit_id": household_id * 100,
                    "person_family_id": household_id * 1_000,
                    # Head and spouse share a marital unit; a dependent has
                    # one of its own.
                    "person_marital_unit_id": household_id * 10_000
                    + (position if dependent else max(position - 1, 0)),
                    "age": float(person["age"]),
                    **{
                        column: person.get(column, _DEFAULT_INPUTS.get(column, 0.0))
                        for column in input_columns
                    },
                }
            )
    person = pd.DataFrame(rows)
    for column in input_columns:
        if column in _TEXT_INPUTS:
            continue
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
                    **{
                        column: np.full(len(_JCT_HOUSEHOLDS), value, dtype=bool)
                        for column, value in _SOI_FILER_INPUTS.items()
                    },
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


def _zero_formula_reform(system, variable_name: str):
    """The reform that replaces ``variable_name``'s formula with zero, as the
    release builder built each JCT reform before it scored the reforms in
    branches of the batch simulation."""

    from policyengine_us.model_api import Reform, Variable

    original = system.variables[variable_name]

    class NeutralizedVariable(Variable):
        value_type = original.value_type
        entity = original.entity
        label = f"Neutralized {variable_name}"
        definition_period = original.definition_period
        unit = getattr(original, "unit", None)
        adds = None
        subtracts = None
        uprating = None

        def formula(self, period, parameters):
            return 0

    NeutralizedVariable.__name__ = variable_name

    class NeutralizeVariableReform(Reform):
        def apply(self):
            self.replace_variable(NeutralizedVariable)

    NeutralizeVariableReform.__name__ = f"neutralize_{variable_name}"
    return NeutralizeVariableReform


def _with_zeroed_input(frame: Frame, system, variable_name: str) -> Frame:
    """``frame`` with ``variable_name``'s column set to 0 where its entity's
    table holds the variable as an input, and unchanged otherwise."""

    entity = system.variables[variable_name].entity.key
    if variable_name not in frame.table(entity):
        return frame
    tables = {name: frame.table(name).copy() for name in frame.entities}
    tables[entity][variable_name] = 0
    return Frame(tables, frame.schema, {"household": frame.weights_for("household")})


def _income_tax_given_reform_argument(
    builder, frame: Frame, reform_spec, system, *, batch_size: int
) -> np.ndarray:
    """The household income tax as each batch simulation computed it when
    given the zero-formula reform as ``reform=`` as well as through its
    system, on a dataset whose input column of the variable, if any, is 0 (the
    construction before microcosm 1.6 · 1). As there, the reform's batches
    share one reform system, built here and used by nothing else, so a later
    batch's clone copies only what earlier batches of this construction left
    in it. Each simulation carries a ``baseline`` branch; at the installed
    engine's zero default elasticities it scores no labor-supply or
    capital-gains response, which a simulation without that branch scores as
    zero too."""

    from policyengine_us import Microsimulation

    reform = _zero_formula_reform(system, reform_spec.neutralized_variable)
    reform_system = Microsimulation.default_tax_benefit_system(reform=reform)
    assert (
        builder._moved_behavioral_response_parameters(
            reform_system,
            Microsimulation.default_tax_benefit_system_instance,
            builder.PERIOD,
        )
        == []
    ), reform_spec.measure
    zeroed = _with_zeroed_input(frame, system, reform_spec.neutralized_variable)
    n_households = frame.n("household")
    income_tax = np.zeros(n_households, dtype=np.float64)
    for positions in builder.household_position_batches(n_households, batch_size):
        batch_frame = builder.select_households_by_position(zeroed, positions)
        simulation = Microsimulation(
            tax_benefit_system=reform_system,
            dataset=builder._dataset_from_frame(
                batch_frame,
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


def batch_target_columns_read_twice(
    builder, batch_frame: Frame, system, reforms, *, batch: int, batches: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run ``_batch_target_columns`` on one batch with ``JCT_TARGET_SPECS``
    and every reform in ``reforms``, refusing population aggregates, and
    return its base columns and each reform's household income tax.

    Just before the builder releases the batch simulation, after the
    branches, this calculates the base columns again on that simulation; each
    must be byte-identical to the column the builder returned."""

    from policyengine_us import Microsimulation

    real_release = builder.release_engine_simulation
    read_after_branches: list[dict[str, np.ndarray]] = []

    def release_after_reading_again(simulation) -> None:
        if getattr(simulation, "parent_branch", None) is None:
            read_after_branches.append(
                builder._base_simulation_household_columns(
                    batch_frame,
                    JCT_TARGET_SPECS,
                    simulation=simulation,
                    system=system,
                )
            )
        real_release(simulation)

    builder.release_engine_simulation = release_after_reading_again
    try:
        base_columns, reform_income_tax = builder._batch_target_columns(
            batch_frame,
            JCT_TARGET_SPECS,
            system=system,
            microsimulation_cls=Microsimulation,
            batch=batch,
            batches=batches,
            refuse_population_aggregates=True,
            reforms=tuple(reforms),
        )
    finally:
        builder.release_engine_simulation = real_release
    assert len(read_after_branches) == 1
    (again,) = read_after_branches
    assert list(again) == list(base_columns)
    for column, values in base_columns.items():
        assert np.asarray(again[column]).tobytes() == np.asarray(values).tobytes(), (
            column
        )
    assert list(reform_income_tax) == [reform.measure for reform in reforms]
    return base_columns, reform_income_tax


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


def _count_system_builds(monkeypatch) -> list[int]:
    """Count tax-benefit system builds (policyengine-core's
    ``TaxBenefitSystem.__init__``, which ``CountryTaxBenefitSystem`` calls)."""

    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

    builds = [0]
    real_init = TaxBenefitSystem.__init__

    def counting_init(self, *args, **kwargs):
        builds[0] += 1
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(TaxBenefitSystem, "__init__", counting_init)
    return builds


@dataclass(frozen=True)
class JctBaseline:
    """What every reform's comparison in one part file shares: the release
    builder, the fixture frame, the tax-benefit system, and the household
    income tax that two batches' base passes and their branches computed."""

    builder: object
    frame: Frame
    system: object
    n_households: int
    income_tax: np.ndarray
    reform_income_tax: Mapping[str, np.ndarray]


def jct_baseline() -> JctBaseline:
    """Run ``_batch_target_columns`` on the fixture households in two batches,
    with every shipped JCT reform, through
    ``batch_target_columns_read_twice``."""

    builder = _load_builder_module()
    from policyengine_us import CountryTaxBenefitSystem

    frame = _jct_frame()
    n_households = frame.n("household")
    batches = tuple(
        builder.household_position_batches(n_households, _IDENTITY_BATCH_SIZE)
    )
    assert len(batches) == 2
    system = CountryTaxBenefitSystem()
    builder._assert_no_formula_owned_columns(frame)
    reforms = tuple(builder.US_JCT_TAX_EXPENDITURE_REFORMS)
    income_tax = np.zeros(n_households, dtype=np.float64)
    reform_income_tax = {
        reform.measure: np.zeros(n_households, dtype=np.float64) for reform in reforms
    }
    for batch, positions in enumerate(batches, start=1):
        base_columns, batch_reform_income_tax = batch_target_columns_read_twice(
            builder,
            builder.select_households_by_position(frame, positions),
            system,
            reforms,
            batch=batch,
            batches=len(batches),
        )
        income_tax[positions] = base_columns["income_tax"]
        for measure, values in batch_reform_income_tax.items():
            assert np.asarray(values).dtype == np.float64, measure
            reform_income_tax[measure][positions] = values
    return JctBaseline(
        builder, frame, system, n_households, income_tax, reform_income_tax
    )


def assert_reform_batches_match_the_reform_argument_construction(
    baseline: JctBaseline, reform_index: int
) -> None:
    """The shipped JCT reform at ``reform_index`` scores the same household
    income tax, byte for byte, in branches of the batch simulations made
    after their base passes as on batch simulations given the zero-formula
    reform as ``reform=`` as well, and changes income tax for at least one
    fixture household."""

    builder = baseline.builder
    reform_spec = builder.US_JCT_TAX_EXPENDITURE_REFORMS[reform_index]
    expected = _income_tax_given_reform_argument(
        builder,
        baseline.frame,
        reform_spec,
        baseline.system,
        batch_size=_IDENTITY_BATCH_SIZE,
    )
    observed = baseline.reform_income_tax[reform_spec.measure]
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
