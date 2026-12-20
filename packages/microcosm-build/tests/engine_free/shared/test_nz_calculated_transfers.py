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
            (2, 1, None, 2, 0, 0, 0),
            (2, 2, None, 2, 0, 0, 0),
            (2, 17, None, 2, 12000, 10, 12000),
            (3, 69, 7, None, 0, 0, 25000),
            (3, 67, 6, None, 0, 0, 25000),
            (4, 62, 9, None, 0, 0, 0),
            (4, 66, 8, None, 0, 0, 25000),
            (5, 31, None, None, 5000, 20, 30000),
            (5, 5, None, 10, 0, 0, 0),
            (6, 35, 13, None, 60000, 15, 60000),
            (6, 30, 12, None, 60000, 15, 60000),
            (6, 0, None, 12, 0, 0, 0),
            (7, 46, None, None, 0, 0, 25000),
            # Teen parent and infant.
            (8, 17, None, None, 50000, 40, 50000),
            (8, 0, None, 16, 0, 0, 0),
            # Same income as household 6, with a second child.
            (9, 35, 19, None, 60000, 15, 60000),
            (9, 30, 18, None, 60000, 15, 60000),
            (9, 0, None, 18, 0, 0, 0),
            (9, 2, None, 18, 0, 0, 0),
            # Partner on NZ Super and working dependent on SLP.
            (10, 56, 23, None, 0, 0, 0),
            (10, 66, 22, None, 0, 0, 25000),
            (10, 16, None, 22, 12000, 10, 30000),
            # NZ Super recipient who also works 20 hours.
            (11, 66, None, None, 10000, 20, 35000),
            (11, 12, None, 25, 0, 0, 0),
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
        receives_nz_super=np.isin(ids, [6, 7, 9, 23, 25]),
        receives_jobseeker_support=ids == 15,
        receives_sole_parent_support=ids == 10,
        receives_supported_living_payment=ids == 24,
    )
    heads = person.groupby("person_household_id").person_id.first()
    household = pd.DataFrame(
        {
            "household_id": heads.index,
            "reference_person_id": pd.array(heads, dtype="Int64"),
            "source_household_id": heads.index.astype(str),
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


@pytest.fixture(scope="module")
def calculated_transfers():
    root = os.environ.get("POPULACE_RULESPEC_NZ")
    if not root:
        pytest.skip("Set POPULACE_RULESPEC_NZ to the pinned RuleSpec tree.")
    dense = pytest.importorskip("axiom_rules_engine.dense")
    if dense.NativeCompiledDenseProgram is None:
        pytest.skip("Requires the native Axiom dense extension.")
    frame = _run_calculations(Path(root))
    people = frame.person.set_index("person_id")
    families = frame.table("family").set_index("family_household_id")
    return people, families


def test_calculated_tax_and_transfers_with_dense_axiom(calculated_transfers):
    people, families = calculated_transfers
    credits = people.independent_earner_tax_credit
    assert credits[credits > 0].to_dict() == {1: 520, 12: 520, 13: 520}
    np.testing.assert_allclose(
        people.individual_income_tax_after_ietc,
        people.individual_income_tax_before_credits - credits,
    )
    assert people.loc[1, "acc_standard_earners_levy_including_gst"] == 700
    assert people.loc[1, "acc_standard_earners_levy_excluding_gst"] == pytest.approx(
        608
    )

    # With a single infant at $120,000 no WFF remains. Both $60,000
    # earners keep IETC. With two children some IWTC still remains.
    assert families.loc[6, "wff_family_scheme_income"] == 120000
    assert families.loc[6, "wff_total_entitlement_nzd"] == 0
    assert families.loc[9, "in_work_or_child_tax_credit_after_abatement"] == 1392.5
    assert credits.loc[[18, 19]].eq(0).all()


def test_best_start_income_test_from_birth(calculated_transfers):
    people, families = calculated_transfers
    assert (
        people.loc[people.is_best_start_child, "best_start_abatement_days"]
        .eq(365)
        .all()
    )
    best_start = people.best_start_tax_credit
    assert best_start[14] == 0
    assert families.loc[8, "wff_family_scheme_income"] == 50000
    assert best_start[17] == 4041
    totals = families.family_best_start_tax_credit
    assert totals[totals > 0].to_dict() == {2: 8082, 8: 4041}


def test_winter_payment_uses_head_eligibility(calculated_transfers):
    people, _ = calculated_transfers
    winter = people.winter_energy_payment_amount_per_winter_period
    # Households 3 and 4 receive one couple payment when both adults
    # qualify or when only the partner does. The single adult and the
    # dependent on SLP each receive the single-no-children $450 rate.
    assert winter[winter > 0].to_dict() == {
        6: 700,
        9: 700,
        10: 700,
        15: 450,
        23: 700,
        24: 450,
        25: 700,
    }
    # The dependent's SLP cannot disqualify the partner when the head
    # has no qualifying benefit.
    assert people.loc[24, "qualifying_benefit_payable"]
    assert not people.loc[23, "partner_already_paid"]


def test_only_adults_contribute_to_wff_inputs(calculated_transfers):
    people, families = calculated_transfers
    # Teen earnings, hours and tax do not enter the sole parent's top-up.
    assert families.loc[2, "family_full_time_hours"] == 20
    assert families.loc[2, "wff_family_scheme_income"] == 30000
    assert families.loc[2, "family_income_tax_before_credits"] == 4158
    assert families.loc[2, "minimum_family_tax_credit"] == 10762
    assert families.loc[2, "family_tax_credit_after_abatement"] == 20829
    assert families.loc[2, "in_work_or_child_tax_credit_after_abatement"] == 7670
    assert not families.loc[10, "family_has_main_benefit"]
    assert not families.loc[10, "family_has_earnings"]
    # Main-benefit receipt excludes household 5 from IWTC and MFTC.
    assert families.loc[5, "in_work_or_child_tax_credit_after_abatement"] == 0
    assert families.loc[5, "minimum_family_tax_credit"] == 0
    # Per IRD guidance, working NZ Super recipients (household 11) still
    # qualify for IWTC and MFTC.
    assert families.loc[11, "in_work_or_child_tax_credit_after_abatement"] == 7670
    assert families.loc[11, "minimum_family_tax_credit"] == pytest.approx(6637.0)

    # The 17-year-old parent heads household 8. Only the infant counts.
    assert people.loc[16, "family_role"] == "head"
    assert not people.loc[16, "wff_supported_child"]
    assert people.loc[17, "wff_supported_child"]


def test_wff_totals_and_recipient_counts(calculated_transfers):
    people, families = calculated_transfers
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
    ].sum().tolist() == [6, 5, 4, 2, 2]
    supported = people.index[people.wff_supported_child]
    assert supported.tolist() == [3, 4, 5, 11, 17, 20, 21, 24, 26]
    # receives_any_main_benefit is the exact union of JS, SPS, and SLP.
    expected_any_mb = (
        people.receives_jobseeker_support
        | people.receives_sole_parent_support
        | people.receives_supported_living_payment
    )
    assert people.receives_any_main_benefit.equals(expected_any_mb)
    assert people.index[people.receives_any_main_benefit].tolist() == [10, 15, 24]
