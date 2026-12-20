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
            # Non-benefit family with take_up_seed=0.85 (>=0.80): non-claiming core WFF -> keeps IETC.
            (12, 34, None, None, 60000, 40, 60000),
            (12, 5, None, 27, 0, 0, 0),
            # Non-benefit family with infant and take_up_seed=0.90 (in [0.80, 0.97)):
            # skips core WFF, claims Best Start -> excluded from IETC.
            (13, 34, None, None, 60000, 40, 60000),
            (13, 1, None, 29, 0, 0, 0),
            # Non-benefit family with infant and take_up_seed=0.98 (>=0.97):
            # skips both core WFF and Best Start -> keeps IETC.
            (14, 34, None, None, 50000, 40, 50000),
            (14, 1, None, 31, 0, 0, 0),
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
    take_up_seeds = np.full(len(person), 0.4, dtype=np.float64)
    # Household 5 (person 10, on Sole Parent Support) has seed 0.99 >= 0.97 yet
    # still claims 100% because main-benefit families receive WFF automatically.
    take_up_seeds[ids == 10] = 0.99
    take_up_seeds[ids == 27] = 0.85
    take_up_seeds[ids == 29] = 0.90
    take_up_seeds[ids == 31] = 0.98
    person = person.assign(
        person_id=ids,
        parent_2_person_id=pd.Series(pd.NA, index=person.index, dtype="Int64"),
        sex="female",
        legal_marital_status=np.where(
            person.partner_person_id.notna(), "married", "never_married"
        ),
        take_up_seed=take_up_seeds,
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
            "as_area": "1",
            "as_area_alt": "1",
        }
    )
    family, person["person_family_id"] = build_benefit_units(person, household, rule)
    return Frame(
        {"person": person, "family": family, "household": household},
        schema,
        {"household": Weights(np.ones(len(household)), WeightKind.DESIGN)},
    )


def _compiled_transport(root):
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
    return rule, registry, compiled


@pytest.fixture(scope="module")
def nz_dense_runtime():
    root = os.environ.get("POPULACE_RULESPEC_NZ")
    if not root:
        pytest.skip("Set POPULACE_RULESPEC_NZ to the pinned RuleSpec tree.")
    dense = pytest.importorskip("axiom_rules_engine.dense")
    if dense.NativeCompiledDenseProgram is None:
        pytest.skip("Requires the native Axiom dense extension.")
    root_path = Path(root)
    rule, registry, compiled = _compiled_transport(root_path)
    return root_path, rule, registry, compiled


def _run_calculations(root, rule, registry, compiled):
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
def calculated_transfers(nz_dense_runtime):
    root, rule, registry, compiled = nz_dense_runtime
    frame = _run_calculations(root, rule, registry, compiled)
    people = frame.person.set_index("person_id")
    families = frame.table("family").set_index("family_household_id")
    return people, families


def test_calculated_tax_and_transfers_with_dense_axiom(calculated_transfers):
    people, families = calculated_transfers
    credits = people.independent_earner_tax_credit
    # Persons 1, 12, 13 have no WFF entitlement; persons 27 and 31 are non-benefit
    # parents whose take_up_seed is above the WFF claim threshold so they receive
    # $0 paid WFF and remain eligible for IETC ($520). Person 29 (seed 0.90) claims
    # Best Start and is therefore excluded from IETC.
    assert credits[credits > 0].to_dict() == {
        1: 520,
        12: 520,
        13: 520,
        27: 520,
        31: 520,
    }
    assert credits.loc[29] == 0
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
    assert totals[totals > 0].to_dict() == {2: 8082, 8: 4041, 13: 4041, 14: 4041}
    paid_bstc = families.best_start_tax_credit_paid
    # Household 14 (seed 0.98 >= 0.97) does not claim Best Start; households 2, 8, 13 do.
    assert paid_bstc[paid_bstc > 0].to_dict() == {2: 8082, 8: 4041, 13: 4041}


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
    ].sum().tolist() == [7, 5, 4, 3, 2]
    supported = people.index[people.wff_supported_child]
    assert supported.tolist() == [3, 4, 5, 11, 17, 20, 21, 24, 26, 30]
    # Verify deterministic WFF take-up layer across all regimes:
    # 1. Main-benefit family (household 5, seed=0.99 >= 0.97): claims 100% via MSD.
    assert families.loc[5, "family_has_main_benefit"]
    assert families.loc[5, "family_take_up_seed"] == pytest.approx(0.99)
    assert families.loc[5, "claims_wff_core"]
    assert families.loc[5, "claims_wff_best_start"]
    assert families.loc[5, "family_tax_credit_paid"] == pytest.approx(
        families.loc[5, "family_tax_credit_after_abatement"]
    )
    assert families.loc[5, "family_tax_credit_paid"] > 0
    # 2. Non-benefit core-claiming family (household 2, seed=0.40 < 0.80): paid == entitled.
    assert families.loc[2, "claims_wff_core"]
    assert families.loc[2, "family_tax_credit_paid"] == pytest.approx(
        families.loc[2, "family_tax_credit_after_abatement"]
    )
    assert families.loc[2, "in_work_tax_credit_paid"] == pytest.approx(
        families.loc[2, "in_work_or_child_tax_credit_after_abatement"]
    )
    assert families.loc[2, "minimum_family_tax_credit_paid"] == pytest.approx(
        families.loc[2, "minimum_family_tax_credit"]
    )
    # 3. Non-benefit non-claiming core WFF (household 12, seed=0.85 >= 0.80): $0 paid, keeps IETC.
    assert families.loc[12, "family_tax_credit_after_abatement"] > 0
    assert families.loc[12, "in_work_or_child_tax_credit_after_abatement"] > 0
    assert not families.loc[12, "claims_wff_core"]
    assert families.loc[12, "family_tax_credit_paid"] == 0
    assert families.loc[12, "in_work_tax_credit_paid"] == 0
    assert not families.loc[12, "receives_wff"]
    # 4. Non-benefit Best-Start-only claimer (household 13, seed=0.90 in [0.80, 0.97)):
    assert families.loc[13, "family_tax_credit_after_abatement"] > 0
    assert not families.loc[13, "claims_wff_core"]
    assert families.loc[13, "claims_wff_best_start"]
    assert families.loc[13, "family_tax_credit_paid"] == 0
    assert families.loc[13, "in_work_tax_credit_paid"] == 0
    assert families.loc[13, "best_start_tax_credit_paid"] == 4041
    assert families.loc[13, "receives_bstc"]
    assert families.loc[13, "receives_wff"]
    # 5. Non-benefit non-claiming core + Best Start (household 14, seed=0.98 >= 0.97): $0 paid, keeps IETC.
    assert families.loc[14, "family_best_start_tax_credit"] == 4041
    assert not families.loc[14, "claims_wff_core"]
    assert not families.loc[14, "claims_wff_best_start"]
    assert families.loc[14, "family_tax_credit_paid"] == 0
    assert families.loc[14, "in_work_tax_credit_paid"] == 0
    assert families.loc[14, "best_start_tax_credit_paid"] == 0
    assert not families.loc[14, "receives_wff"]
    # receives_any_main_benefit is the exact union of JS, SPS, and SLP.
    expected_any_mb = (
        people.receives_jobseeker_support
        | people.receives_sole_parent_support
        | people.receives_supported_living_payment
    )
    assert people.receives_any_main_benefit.equals(expected_any_mb)
    assert people.index[people.receives_any_main_benefit].tolist() == [10, 15, 24]


def _as_families(rule, schema):
    """Synthetic 7-household fixture covering every AS take-up and eligibility regime."""
    # Households:
    # 1: Single Jobseeker Support beneficiary, seed=0.40 (< 0.85) -> claims AS
    # 2: Single Jobseeker Support beneficiary, seed=0.90 (>= 0.85) -> skips AS
    # 3: Single low-income working non-beneficiary, seed=0.10 (< 0.26) -> claims AS
    # 4: Single low-income working non-beneficiary, seed=0.40 (>= 0.26) -> skips AS
    # 5: Single NZ Superannuitant (age 70), seed=0.15 (< 0.26) -> claims AS (reg 17 NZS base rate)
    # 6: Single NZ Superannuitant (age 70), seed=0.50 (>= 0.26) -> skips AS
    # 7: Single renter with liquid assets $25,000 (> $8,100 limit), seed=0.05 -> ineligible
    person = pd.DataFrame(
        [
            # hh, age, wages, hours, taxable_income, assets, seed, js, nzs
            (1, 35, 0.0, 0.0, 20000.0, 500.0, 0.40, True, False),
            (2, 35, 0.0, 0.0, 20000.0, 500.0, 0.90, True, False),
            (3, 35, 26000.0, 25.0, 26000.0, 500.0, 0.10, False, False),
            (4, 35, 26000.0, 25.0, 26000.0, 500.0, 0.40, False, False),
            (5, 70, 0.0, 0.0, 28000.0, 500.0, 0.15, False, True),
            (6, 70, 0.0, 0.0, 28000.0, 500.0, 0.50, False, True),
            (7, 35, 0.0, 0.0, 20000.0, 25000.0, 0.05, True, False),
        ],
        columns=[
            "person_household_id",
            "age",
            "employment_income",
            "usual_weekly_hours",
            "ird_taxable_income_proxy_nzd",
            "liquid_financial_assets",
            "take_up_seed",
            "receives_jobseeker_support",
            "receives_nz_super",
        ],
    )
    ids = np.arange(1, len(person) + 1)
    person = person.assign(
        person_id=ids,
        partner_person_id=pd.Series(pd.NA, index=person.index, dtype="Int64"),
        parent_1_person_id=pd.Series(pd.NA, index=person.index, dtype="Int64"),
        parent_2_person_id=pd.Series(pd.NA, index=person.index, dtype="Int64"),
        sex="female",
        legal_marital_status="never_married",
        has_disability=False,
        enrolled_full_time=False,
        nonfarm_self_employment_income=0.0,
        farm_self_employment_income=0.0,
        interest_income=0.0,
        dividend_income=0.0,
        rental_income=0.0,
        private_pension_income=0.0,
        receives_sole_parent_support=False,
        receives_supported_living_payment=False,
    )
    heads = person.groupby("person_household_id").person_id.first()
    household = pd.DataFrame(
        {
            "household_id": heads.index,
            "reference_person_id": pd.array(heads, dtype="Int64"),
            "source_household_id": heads.index.astype(str),
            "donor_support_stratum": "synthetic",
            "tenure": "rented_private",
            "rent": 18200.0,  # $350/wk in Area 1 -> positive AS across all eligible regimes
            "mortgage_interest": 0.0,
            "property_tax": 0.0,
            "as_area": "1",
            "as_area_alt": "1",
        }
    )
    family, person["person_family_id"] = build_benefit_units(person, household, rule)
    return Frame(
        {"person": person, "family": family, "household": household},
        schema,
        {"household": Weights(np.ones(len(household)), WeightKind.DESIGN)},
    )


def test_accommodation_supplement_precal_and_takeup_with_dense_axiom(
    nz_dense_runtime,
):
    root, rule, registry, compiled = nz_dense_runtime
    population = Population.from_frame(_as_families(rule, registry.schema), "nz.open")
    for name in compiled.order:
        if name not in {
            "nz.units.attributes",
            "nz.encode.person",
            "nz.acc.earners_levy",
            "nz.tax.schedule_1",
            "nz.wff.prep",
        } and not name.startswith("nz.as."):
            continue
        if name.startswith(("nz.as.bridge", "nz.as.bands")):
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
    families = population.frame.table("family").set_index("family_household_id")

    # 1 & 2: Identical Jobseeker Support beneficiaries ($350/wk rent, Area 1);
    # hh 1 (seed=0.40 < 0.85) claims AS, hh 2 (seed=0.90 >= 0.85) does not.
    assert families.loc[1, "accommodation_supplement_entitled_precal_weekly"] > 0
    assert (
        families.loc[1, "accommodation_supplement_entitled_precal_weekly"]
        == (families.loc[2, "accommodation_supplement_entitled_precal_weekly"])
    )
    assert families.loc[1, "claims_accommodation_supplement"]
    assert not families.loc[2, "claims_accommodation_supplement"]
    assert (
        families.loc[1, "accommodation_supplement_paid_weekly"]
        == (families.loc[1, "accommodation_supplement_entitled_precal_weekly"])
    )
    assert families.loc[1, "accommodation_supplement_paid_annual"] == pytest.approx(
        52.0 * families.loc[1, "accommodation_supplement_paid_weekly"]
    )
    assert families.loc[1, "accommodation_supplement_paid_indicator"] == 1.0
    assert families.loc[2, "accommodation_supplement_paid_weekly"] == 0.0
    assert families.loc[2, "accommodation_supplement_paid_annual"] == 0.0
    assert families.loc[2, "accommodation_supplement_paid_indicator"] == 0.0

    # 3 & 4: Identical low-income working non-beneficiaries ($26k/yr = $500/wk,
    # $350/wk rent, Area 1); hh 3 (seed=0.10 < 0.26) claims, hh 4 (0.40 >= 0.26) skips.
    assert families.loc[3, "accommodation_supplement_entitled_precal_weekly"] > 0
    assert (
        families.loc[3, "accommodation_supplement_entitled_precal_weekly"]
        == (families.loc[4, "accommodation_supplement_entitled_precal_weekly"])
    )
    assert families.loc[3, "claims_accommodation_supplement"]
    assert not families.loc[4, "claims_accommodation_supplement"]
    assert families.loc[3, "accommodation_supplement_paid_indicator"] == 1.0
    assert families.loc[4, "accommodation_supplement_paid_indicator"] == 0.0

    # 5 & 6: Identical single NZ Superannuitants (age 70, $350/wk rent, Area 1);
    # reg 17(2)(b)-(e) uses NZ Super before tax (higher than Jobseeker Support)
    # as the base rate, so the entry threshold is higher and weekly AS is lower
    # than for a Jobseeker beneficiary at the same rent. hh 5 (seed=0.15 < 0.26)
    # claims, hh 6 (0.50 >= 0.26) skips.
    assert families.loc[5, "family_has_nz_super"]
    assert (
        families.loc[5, "as_precal_base_rate_weekly_amount"]
        > (families.loc[1, "as_precal_base_rate_weekly_amount"])
    )
    assert families.loc[5, "accommodation_supplement_entitled_precal_weekly"] > 0
    assert (
        families.loc[5, "accommodation_supplement_entitled_precal_weekly"]
        < (families.loc[1, "accommodation_supplement_entitled_precal_weekly"])
    )
    assert families.loc[5, "claims_accommodation_supplement"]
    assert not families.loc[6, "claims_accommodation_supplement"]
    assert (
        families.loc[5, "accommodation_supplement_paid_weekly"]
        == (families.loc[5, "accommodation_supplement_entitled_precal_weekly"])
    )
    assert families.loc[5, "accommodation_supplement_paid_annual"] == pytest.approx(
        52.0 * families.loc[5, "accommodation_supplement_paid_weekly"]
    )
    assert families.loc[5, "accommodation_supplement_paid_indicator"] == 1.0
    assert families.loc[6, "accommodation_supplement_paid_indicator"] == 0.0

    # 7: Beneficiary failing the $8,100 single cash-asset limit ($25,000 assets):
    # statutory judgment fails (-1.0), so entitled and paid AS are strictly $0.
    assert families.loc[7, "as_precal_entitlement_requirements"] == -1.0
    assert not families.loc[7, "as_precal_positive_entitlement"]
    assert families.loc[7, "accommodation_supplement_entitled_precal_weekly"] == 0.0
    assert families.loc[7, "accommodation_supplement_paid_weekly"] == 0.0
    assert families.loc[7, "accommodation_supplement_paid_annual"] == 0.0
    assert families.loc[7, "accommodation_supplement_paid_indicator"] == 0.0
