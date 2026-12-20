"""Run the NZ pre-calibration tax and transfer nodes on synthetic families."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport import compose
from microcosm.build.transport.registry import build_transport_registry
from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.bundle import fragmentation_warnings_silenced
from microcosm.frame.unit_construction import BenefitUnitRule, build_benefit_units
from microcosm.graph import Owned, compile_graph
from microcosm.graph.executor import _project_context
from microcosm.graph.population import Population, patch
from test_support.paths import paths_for


def _families(rule, schema):
    # Supply the stand-in income and assigned receipts at the boundary of
    # these calculations. Unit composition and both encoders run as packaged.
    person = pd.DataFrame(
        [
            # Household, age, partner, parent, wages, hours, taxable income.
            (1, 38, None, None, 40000, 40, 40000),
            (2, 32, None, None, 30000, 20, 30000),
            (2, 0, None, 2, 0, 0, 0),
            (2, 2, None, 2, 0, 0, 0),
            (2, 17, None, 2, 0, 0, 0),
            (3, 69, 7, None, 0, 0, 25000),
            (3, 67, 6, None, 0, 0, 25000),
            (4, 62, 9, None, 0, 0, 0),
            (4, 66, 8, None, 0, 0, 25000),
            (5, 31, None, None, 5000, 20, 30000),
            (5, 5, None, 10, 0, 0, 0),
            (6, 35, 13, None, 60000, 15, 60000),
            (6, 30, 12, None, 60000, 15, 60000),
            (6, 0, None, 12, 0, 0, 0),
            (6, 2, None, 12, 0, 0, 0),
            (7, 46, None, None, 0, 0, 25000),
        ],
        columns=[
            "person_household_id",
            "age",
            "partner_person_id",
            "parent_1_person_id",
            "employment_income",
            "usual_weekly_hours",
            "ird_taxable_income_proxy_nzd",
        ],
    ).astype(
        {
            "partner_person_id": "Int64",
            "parent_1_person_id": "Int64",
            "employment_income": "float64",
            "usual_weekly_hours": "float64",
            "ird_taxable_income_proxy_nzd": "float64",
        }
    )
    ids = np.arange(1, len(person) + 1)
    person = person.assign(
        person_id=ids,
        parent_2_person_id=pd.Series(pd.NA, index=person.index, dtype="Int64"),
        sex="female",
        legal_marital_status=np.where(
            person.partner_person_id.notna(), "married", "never_married"
        ),
        take_up_seed=0.4,
        has_disability=False,
        enrolled_full_time=False,
        liquid_financial_assets=0.0,
        nonfarm_self_employment_income=0.0,
        farm_self_employment_income=0.0,
        interest_income=0.0,
        dividend_income=0.0,
        rental_income=0.0,
        private_pension_income=0.0,
        receives_nz_super=np.isin(ids, [6, 7, 9]),
        receives_jobseeker_support=ids == 16,
        receives_sole_parent_support=ids == 10,
        receives_supported_living_payment=False,
    )
    household = pd.DataFrame(
        {
            "household_id": np.arange(1, 8),
            "reference_person_id": pd.array([1, 2, 6, 8, 10, 12, 16], dtype="Int64"),
            "source_household_id": [str(i) for i in range(1, 8)],
            "donor_support_stratum": "synthetic",
            "tenure": "rented_private",
            "rent": 12000.0,
            "mortgage_interest": 0.0,
            "property_tax": 0.0,
        }
    )
    family, person["person_family_id"] = build_benefit_units(person, household, rule)
    return Frame(
        {"person": person, "family": family, "household": household},
        schema,
        {"household": Weights(np.ones(len(household)), WeightKind.DESIGN)},
    )


def _run_calculations(root):
    spec = compose.load_transport_spec("nz")
    resources = spec["resources"]
    rule = BenefitUnitRule.from_spec(resources["benefit_unit_rule"])
    registry = build_transport_registry(
        resources["axiom_rules_bindings"], root, unit_rule=rule
    )
    inventory = (
        paths_for("microcosm-build").tests
        / "fixtures/nz/create_inventory_populace_us_e3d0758c.json"
    )
    config = compose.TransportGraphConfig(
        engine_refs=registry.engine_refs,
        create_outputs=tuple(
            Owned(**row) for row in json.loads(inventory.read_bytes())["columns"]
        ),
    )
    compiled = compile_graph(compose.compose_transport_graph(spec, config))
    population = Population.from_frame(_families(rule, registry.schema), "nz.open")
    for name in compiled.order:
        if name not in {
            "nz.units.attributes",
            "nz.encode.person",
        } and not name.startswith(("nz.tax.", "nz.wff.", "nz.wep.", "nz.acc.")):
            continue
        node = compiled.graph.node(name)
        context = _project_context(
            node,
            population,
            key="0" * 64,
            sources={"rulespec_nz": root},
            tolerances={},
            numerics={},
        )
        result = registry.kernels.get(node.kernel).run(context)
        with fragmentation_warnings_silenced():
            population = patch(population, node, result)
    return population.frame


def test_calculated_tax_and_transfers_with_dense_axiom():
    root = os.environ.get("POPULACE_RULESPEC_NZ")
    if not root:
        pytest.skip("Set POPULACE_RULESPEC_NZ to the pinned RuleSpec tree.")
    dense = pytest.importorskip("axiom_rules_engine.dense")
    if dense.NativeCompiledDenseProgram is None:
        pytest.skip("Requires the native Axiom dense extension.")
    frame = _run_calculations(Path(root))
    people = frame.person.set_index("person_id")
    families = frame.table("family").set_index("family_household_id")

    # Only the independent earner gets the credit. Both adults in the
    # high-income family lose it even though each earns only $60,000.
    credits = people.independent_earner_tax_credit
    assert credits[credits > 0].to_dict() == {1: 520}
    np.testing.assert_allclose(
        people.individual_income_tax_after_ietc,
        people.individual_income_tax_before_credits - credits,
    )
    assert people.loc[1, "acc_standard_earners_levy_including_gst"] == 700
    assert people.loc[1, "acc_standard_earners_levy_excluding_gst"] == pytest.approx(
        608
    )

    # One payment for two NZ Super recipients, also one when only the
    # partner qualifies. A single recipient without children gets $450.
    winter = people.winter_energy_payment_amount_per_winter_period
    assert winter[winter > 0].to_dict() == {6: 700, 9: 700, 10: 700, 16: 450}

    # The infant keeps Best Start in household 6. At the same family income
    # it has fully abated for the two-year-old.
    best_start = people.best_start_tax_credit
    assert best_start[best_start > 0].to_dict() == {3: 4041, 4: 4041, 14: 4041}
    assert families.family_best_start_tax_credit.tolist() == [0, 8082, 0, 0, 0, 4041, 0]
    assert families.loc[6, "wff_family_scheme_income"] == 120000
    assert families.loc[2, "in_work_or_child_tax_credit_after_abatement"] == 7670
    assert families.loc[5, "in_work_or_child_tax_credit_after_abatement"] == 0
    # The sole parent works exactly 20 hours. MFTC tops up the $30,000
    # earnings less $4,158 tax to $36,604.
    assert families.loc[2, "minimum_family_tax_credit"] == 10762
    assert families.loc[2, "family_tax_credit_after_abatement"] == 20829
    np.testing.assert_allclose(
        families.wff_total_entitlement_nzd,
        families.abating_wff_tax_credit
        + families.minimum_family_tax_credit
        + families.family_best_start_tax_credit,
    )
    assert families[
        [
            "receives_wff",
            "receives_ftc",
            "receives_iwtc",
            "receives_bstc",
            "receives_mftc",
        ]
    ].sum().tolist() == [3, 2, 2, 2, 1]
    assert people.index[people.wff_supported_child].tolist() == [3, 4, 5, 11, 14, 15]
