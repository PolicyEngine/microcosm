from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime.donor_aging import (
    RecipientDeflation,
    RecipientDeflationPart,
    resolve_recipient_deflation,
)
from microcosm.build.uk_runtime.household_income import (
    UK_HBAI_NET_INCOME_PREDICTOR,
    UK_HBAI_NET_INCOME_VARIABLE,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.tenure_constants import UK_TENURE_CATEGORIES
from microcosm.build.uk_runtime.was_wealth import (
    REGIONS,
    UK_WAS_APPENDED_DRAWN_COLUMNS,
    UK_WAS_APPENDED_OUTPUT_COLUMNS,
    UK_WAS_BUY_TO_LET_COLUMN,
    UK_WAS_BUY_TO_LET_FRACTION_COLUMN,
    UK_WAS_BUY_TO_LET_OF_COLUMN,
    UK_WAS_CAPITAL_INCOME_PARTS,
    UK_WAS_CAPITAL_THRESHOLDS,
    UK_WAS_DECILE_EQUIVALISATION_VARIABLE,
    UK_WAS_DERIVED_TOTALS,
    UK_WAS_DIRECT_SHARE_FRACTION_COLUMN,
    UK_WAS_DRAWN_ONLY_COLUMNS,
    UK_WAS_ENGINE_PREDICTOR_ENTITIES,
    UK_WAS_ENGINE_PREDICTOR_NAMES,
    UK_WAS_ENGINE_PREDICTORS,
    UK_WAS_HOLDER_STRATA,
    UK_WAS_NET_FINANCIAL_LIABILITIES,
    UK_WAS_SECURED_DEBT_WITHIN,
    UK_WAS_SHARE_SPLIT_COLUMNS,
    UK_WAS_STRATIFIED_TARGETS,
    UK_WAS_TENURE_CATEGORY_COLUMN,
    UK_WAS_TENURE_PREDICTORS,
    UK_WAS_UNDRAWN_BUY_TO_LET_FRACTION,
    UK_WAS_UNDRAWN_DIRECT_SHARE_FRACTION,
    UK_WAS_WEALTH_ENGINE_PREDICTORS,
    UK_WAS_WEALTH_OUTPUT_COLUMNS,
    UK_WAS_WEALTH_PREDICTORS,
    UK_WAS_WEALTH_STAGE_NAME,
    UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS,
    UKWASWealthStageTransform,
    allocate_student_loan_balance_to_people,
    cap_derived_totals_to_donor_range,
    capital_income_deflation_receipt,
    capital_threshold_receipt,
    clean_was_household_table,
    impute_was_wealth,
    recipient_predictors,
    recipient_predictors_with_receipt,
    recipient_tenure_category,
    support_clip_to_donor,
    tenure_coherence_receipt,
    was_capital_income_deflation,
    was_capital_threshold_inputs,
    was_tenure_category,
    wealth_identity_violations,
    write_buy_to_let_split,
    write_share_split_and_secured_debt,
)
from test_support.microcosm_build.frame_contents import (
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.step_table_sharing import (
    SharingStep,
    check_input_unchanged_and_receipts_carried,
    check_no_fragmentation_warning,
    check_recorded_contents,
    check_result_shares_unchanged_columns,
    on_this_machine,
)
from test_support.microcosm_build.uk_donor_aging import (
    install_invented_engine_indices,
    invented_engine_indices,
)

_DRAW_COLUMNS = [
    *UK_WAS_WEALTH_OUTPUT_COLUMNS,
    *UK_WAS_DRAWN_ONLY_COLUMNS,
    *UK_WAS_APPENDED_DRAWN_COLUMNS,
]
#: The five accounting identities of the chain's own totals.
_TOTAL_IDENTITY_KEYS = (
    "property_wealth_violation_rows",
    "corporate_wealth_violation_rows",
    "gross_financial_wealth_violation_rows",
    "mortgage_debt_violation_rows",
    "net_financial_wealth_violation_rows",
)


def _chain_operation(n_estimators: int = 2) -> dict[str, object]:
    return {
        "kind": "fit_weighted_qrf_chain",
        "seed": 0,
        "n_estimators": n_estimators,
        "predictors": list(UK_WAS_WEALTH_PREDICTORS),
        "stratified_targets": {
            target: list(categories)
            for target, categories in UK_WAS_STRATIFIED_TARGETS.items()
        },
        "derived_totals": {
            **{
                total: list(components)
                for total, components in UK_WAS_DERIVED_TOTALS.items()
            },
            "net_financial_wealth": [
                "gross_financial_wealth",
                *(f"-{column}" for column in UK_WAS_NET_FINANCIAL_LIABILITIES),
            ],
        },
        "holder_strata": dict(UK_WAS_HOLDER_STRATA),
        "share_split": {
            "fraction": UK_WAS_DIRECT_SHARE_FRACTION_COLUMN,
            "outputs": list(UK_WAS_SHARE_SPLIT_COLUMNS),
            "undrawn_fraction": UK_WAS_UNDRAWN_DIRECT_SHARE_FRACTION,
        },
        "secured_debt_within": UK_WAS_SECURED_DEBT_WITHIN,
        "buy_to_let_split": {
            "fraction": UK_WAS_BUY_TO_LET_FRACTION_COLUMN,
            "of": UK_WAS_BUY_TO_LET_OF_COLUMN,
            "output": UK_WAS_BUY_TO_LET_COLUMN,
            "undrawn_fraction": UK_WAS_UNDRAWN_BUY_TO_LET_FRACTION,
        },
    }


def _materialize_operation() -> dict[str, object]:
    return {
        "kind": "materialize_rules_engine_predictors",
        "predictors": list(UK_WAS_WEALTH_ENGINE_PREDICTORS),
        "consumed_only": True,
    }


class _FakeEngine:
    """Returns engine variables at their native entity, like the real adapter."""

    country = "uk"

    def variable_metadata(self, name):
        return SimpleNamespace(entity=UK_WAS_ENGINE_PREDICTOR_ENTITIES[name])

    def materialize(self, frame, variables, period):
        assert period == "2023"
        tables = {
            entity: frame.table(entity) for entity in ("person", "benunit", "household")
        }
        return {
            variable: tables[UK_WAS_ENGINE_PREDICTOR_ENTITIES[variable]][
                variable
            ].to_numpy()
            for variable in variables
        }


def _stage() -> SourceStageSpec:
    return SourceStageSpec.from_mapping(
        {
            "stage": "was_wealth",
            "survey": "test",
            "source": "test",
            "grain": "household",
            "artifacts": [],
            "operations": [_materialize_operation(), _chain_operation()],
            "outputs": list(UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS),
            "nonnegative_outputs": [
                name
                for name in UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS
                if name != "net_financial_wealth"
            ],
        }
    )


def _raw_was() -> pd.DataFrame:
    """Two donors that satisfy the round-8 identities: a mortgaged owner and a
    social renter. Property is the sum of the property values plus 90 / 400 of
    other property; gross financial wealth is the listed assets plus 5 / 14."""

    return pd.DataFrame(
        {
            "R8xshhwgt": [2.0, 3.0],
            "DVLUKValR8_sum": [10.0, 100.0],
            "DVPropertyR8": [104_100.0, 6_500.0],
            "DVFESHARESR8_aggr": [1.0, 2.0],
            "DVFShUKVR8_aggr": [3.0, 4.0],
            "DVIISAVR8_aggR": [5.0, 6.0],
            "DVCISAVR8_aggr": [7.0, 8.0],
            "DVFCollVR8_aggr": [9.0, 10.0],
            "totalpenr8_aggr": [100.0, 200.0],
            "dvvaldbt_scaper8_aggr": [40.0, 50.0],
            "NumAdultR8": [2, 1],
            "NumChildR8": [1, 0],
            "DVGIPPENR8_AGGR": [11.0, 12.0],
            "DVGISER8_AGGR": [13.0, 14.0],
            "DVGIINVR8_aggr": [15.0, 16.0],
            "DVGIEMPR8_AGGR": [17.0, 18.0],
            "HBedRmR8": [3, 4],
            "GORR8": [8, 12],
            "DVPriRntR8": [-9, 2],
            "DVCTaxAmtAnnualR8": [1000.0, 1200.0],
            "DVNetRentAmtAnnualR8_aggr": [0.0, 300.0],
            "HFINWNTR8_Sum": [-4_480.0, -1_356.0],
            "HFINWNTR8_exSLC_Sum": [520.0, 644.0],
            "HFINWR8_SUM": [530.0, 644.0],
            "HMortGR8": [1000.0, 0.0],
            "TotMortR8": [1000.0, 0.0],
            "OthMortR8_sum": [0.0, 0.0],
            "Ten1R8": [2, 4],
            "DVhvalueR8": [100_000.0, 0.0],
            "DVHseValR8_sum": [1000.0, 2000.0],
            "DVBltValR8_sum": [0.0, 300.0],
            "DVBlDValR8_sum": [3000.0, 4000.0],
            # No mortgage on other property, so no debt secured on it.
            "DVHseDebtR8_sum": [0.0, 0.0],
            "DVBLtDebtR8_sum": [0.0, 0.0],
            "DVBldDebtR8_sum": [0.0, 0.0],
            "DVTotinc_bhcR8": [50000.0, 60000.0],
            "DVSaValR8_aggr": [500.0, 600.0],
            "vcarnr8": [1.2, 2.8],
            "Tot_LosR8_aggr": [9000.0, 5000.0],
            "Tot_los_exc_SLCR8_aggr": [4000.0, 3000.0],
        }
    )


def _frame() -> object:
    person = pd.DataFrame(
        {
            "person_id": [101, 102, 201, 202],
            "person_benunit_id": [10, 10, 20, 20],
            "person_household_id": [1, 1, 2, 2],
            "age": [22, 45, 19, 70],
            "student_loan_repayments": [20.0, 10.0, 0.0, 0.0],
            "student_loans": [0.0, 0.0, 1.0, 0.0],
            "highest_education": ["UPPER_SECONDARY", "TERTIARY", "TERTIARY", "LOW"],
            "current_education": [
                "NOT_IN_EDUCATION",
                "NOT_IN_EDUCATION",
                "TERTIARY",
                "NOT_IN_EDUCATION",
            ],
            "private_pension_income": [0.5, 0.5, 2.0, 0.0],
            "employment_income": [4.0, 6.0, 12.0, 8.0],
            "self_employment_income": [0.0, 0.0, 1.0, 0.0],
            "capital_income": [1.0, 2.0, 4.0, 0.0],
            "property_income": [0.0, 100.0, 50.0, 0.0],
            # The 19-year-old is a dependent child of the benefit unit.
            "is_uc_claimant": [True, True, False, True],
        }
    )
    benunit = pd.DataFrame(
        {
            "benunit_id": [10, 20],
            "num_adults": [2, 2],
            "num_children": [0, 0],
        }
    )
    household = pd.DataFrame(
        {
            "household_id": [1, 2],
            "household_weight": [2.0, 3.0],
            "region": ["NORTHERN_IRELAND", "SCOTLAND"],
            "num_bedrooms": [3, 4],
            "council_tax": [1000.0, 1200.0],
            "council_tax_rebate": [250.0, 0.0],
            # The paid bill council_tax_localise keeps from before it
            # localises, max(council_tax - council_tax_rebate, 0) on the FRS
            # bill (microcosm#931).
            "council_tax_frs_bill": [750.0, 1200.0],
            UK_HBAI_NET_INCOME_VARIABLE: [50000.0, 60000.0],
            # The engine's other net income, which the stage must never read.
            "household_net_income": [1_000_000.0, 2_000_000.0],
            "tenure_type": ["OWNED_WITH_MORTGAGE", "OWNED_OUTRIGHT"],
        }
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period="2023",
    )


def _ids(recipient: pd.DataFrame) -> np.ndarray:
    """Stable household ids for a synthetic recipient table, in row order."""

    return np.arange(1, len(recipient) + 1)


def test_was_donor_cleaning_arithmetic_and_exact_case_insensitive_columns() -> None:
    donor = clean_was_household_table(_raw_was())

    assert donor["stocks_and_shares_isa"].tolist() == [5.0, 6.0]
    assert donor["cash_isa"].tolist() == [7.0, 8.0]
    # Private pension wealth (total pensions less current DB) is its own
    # output; corporate_wealth keeps only the share-like holdings.
    assert donor["private_pension_wealth"].tolist() == [60.0, 150.0]
    assert donor["corporate_wealth_excl_isa"].tolist() == [13.0, 16.0]
    assert donor["corporate_wealth"].tolist() == [18.0, 22.0]
    assert donor["student_loan_balance"].tolist() == [5000.0, 2000.0]
    assert donor["mortgage_debt"].tolist() == [1000.0, 0.0]
    assert donor["consumer_debt"].tolist() == [10.0, 0.0]
    assert donor[UK_WAS_TENURE_CATEGORY_COLUMN].tolist() == [
        "owned_with_mortgage",
        "social_rent",
    ]
    assert donor["tenure_owned_with_mortgage"].tolist() == [True, False]
    assert donor["tenure_social_rent"].tolist() == [False, True]
    assert donor["tenure_private_rent"].tolist() == [False, False]
    # The remainders that make each total the sum of its drawn components.
    # Buy-to-let joins the other houses in other residential property, so
    # the undrawn remainder shrinks by it (microcosm#1095).
    assert donor["other_residential_property_value"].tolist() == [1000.0, 2300.0]
    # The buy-to-let fraction of it, which the chain draws last
    # (microcosm#1521).
    assert donor[UK_WAS_BUY_TO_LET_FRACTION_COLUMN].tolist() == pytest.approx(
        [0.0, 300.0 / 2300.0]
    )
    assert donor["other_property_value"].tolist() == [90.0, 100.0]
    assert donor["other_financial_assets"].tolist() == [5.0, 14.0]
    assert donor["main_residence_mortgage"].tolist() == [1000.0, 0.0]
    assert donor["other_mortgage"].tolist() == [0.0, 0.0]
    # The share split inside the non-ISA total (microcosm#1095): UK shares
    # plus employee shares, and the collective investments.
    assert donor["directly_held_shares"].tolist() == [4.0, 6.0]
    assert donor["unit_and_investment_trusts"].tolist() == [9.0, 10.0]
    assert donor[UK_WAS_DIRECT_SHARE_FRACTION_COLUMN].tolist() == pytest.approx(
        [4.0 / 13.0, 6.0 / 16.0]
    )
    assert donor["other_residential_property_secured_debt"].tolist() == [0.0, 0.0]
    assert donor["non_residential_property_secured_debt"].tolist() == [0.0, 0.0]
    assert donor["region"].tolist() == ["LONDON", "SCOTLAND"]
    # The private-renter flag the Lifetime ISA stage reads on both sides.
    assert donor["is_renting"].tolist() == [False, False]
    assert 3 not in REGIONS


def test_was_tenure_category_reads_the_round_8_codes() -> None:
    codes = pd.Series([1, 2, 3, 4, 4, 5, 5, 6, -8])
    private = pd.Series([-9, -9, -9, 1, 2, 1, 2, -9, -9])

    assert was_tenure_category(codes, private).tolist() == [
        "owned_outright",
        "owned_with_mortgage",
        "owned_with_mortgage",
        "private_rent",
        "social_rent",
        "private_rent",
        "social_rent",
        # Codes outside 1-5 take the FRS spine's own fallback and are counted.
        "private_rent",
        "private_rent",
    ]
    raw = pd.concat([_raw_was()] * 2, ignore_index=True)
    raw.loc[3, "Ten1R8"] = 6
    donor = clean_was_household_table(raw)
    assert donor["tenure_code_unclassified"].tolist() == [False, False, False, True]


def test_recipient_tenure_category_groups_council_and_housing_association() -> None:
    tenure = pd.Series(
        [
            "OWNED_OUTRIGHT",
            "OWNED_WITH_MORTGAGE",
            "RENT_PRIVATELY",
            "RENT_FROM_COUNCIL",
            "RENT_FROM_HA",
        ]
    )

    assert recipient_tenure_category(tenure).tolist() == [
        "owned_outright",
        "owned_with_mortgage",
        "private_rent",
        "social_rent",
        "social_rent",
    ]
    with pytest.raises(ValueError, match="outside the engine's enum"):
        recipient_tenure_category(pd.Series(["RENT_FREE"]))


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("DVPropertyR8", 1.0, "property_wealth is below the sum"),
        ("HFINWR8_SUM", 1.0, "gross_financial_wealth is below the sum"),
        ("HFINWNTR8_Sum", 0.0, "net financial wealth is not gross"),
    ],
)
def test_was_donor_breaking_an_identity_is_refused(column, value, match) -> None:
    raw = _raw_was()
    raw.loc[0, column] = value

    with pytest.raises(ValueError, match=match):
        clean_was_household_table(raw)


def _raw_was_with_secured_debt() -> pd.DataFrame:
    """The owner donor with 200 of mortgages on other property, 150 of it
    secured on its other houses and buildings."""

    raw = _raw_was()
    raw.loc[0, "HMortGR8"] = 1200.0
    raw.loc[0, "OthMortR8_sum"] = 200.0
    raw.loc[0, "DVHseDebtR8_sum"] = 100.0
    raw.loc[0, "DVBldDebtR8_sum"] = 50.0
    return raw


def test_was_donor_secured_debt_is_read_beside_its_property() -> None:
    donor = clean_was_household_table(_raw_was_with_secured_debt())

    assert donor["other_mortgage"].tolist() == [200.0, 0.0]
    assert donor["mortgage_debt"].tolist() == [1200.0, 0.0]
    # The other houses' and buy-to-let debt together, beside the value they
    # make up together; the buildings' debt beside the buildings.
    assert donor["other_residential_property_secured_debt"].tolist() == [100.0, 0.0]
    assert donor["non_residential_property_secured_debt"].tolist() == [50.0, 0.0]


@pytest.mark.parametrize("column", ["DVHseValR8_sum", "DVBltValR8_sum"])
def test_was_donor_negative_other_residential_parts_are_refused(column) -> None:
    # Either part negative would put the buy-to-let fraction outside [0, 1]
    # (microcosm#1521).
    raw = _raw_was()
    raw.loc[1, column] = -1.0

    with pytest.raises(ValueError, match="negative values"):
        clean_was_household_table(raw)


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("DVBldDebtR8_sum", 150.0, "parts of the mortgages on other property"),
        ("DVBLtDebtR8_sum", -8.0, "negative values"),
        ("DVFCollVR8_aggr", -1.0, "negative values"),
    ],
)
def test_was_donor_secured_debt_outside_its_mortgages_is_refused(
    column, value, match
) -> None:
    raw = _raw_was_with_secured_debt()
    raw.loc[0, column] = value

    with pytest.raises(ValueError, match=match):
        clean_was_household_table(raw)


def test_was_donor_sentinel_codes_recode_to_zero_for_nonnegative_domains() -> None:
    raw = _raw_was()
    raw.loc[0, "vcarnr8"] = -8
    raw.loc[1, "HBedRmR8"] = -8
    # -8 is a legal net financial wealth value; the liabilities move with it
    # so the row still satisfies the identity.
    raw.loc[0, "HFINWNTR8_Sum"] = -8.0
    raw.loc[0, "Tot_LosR8_aggr"] = raw.loc[0, "Tot_los_exc_SLCR8_aggr"] + 528.0

    donor = clean_was_household_table(raw)

    assert donor["num_vehicles"].tolist()[0] == 0
    assert donor["num_bedrooms"].tolist()[1] == 0
    # Genuinely negative domains are never recoded.
    assert donor["net_financial_wealth"].tolist()[0] == -8.0


def test_was_donor_missing_cash_isa_fails_closed() -> None:
    raw = _raw_was().drop(columns=["DVCISAVR8_aggr"])

    with pytest.raises(ValueError, match="DVCISAVR8_aggr"):
        clean_was_household_table(raw)


def test_recipient_predictors_remap_ni_to_wales_for_prediction_only() -> None:
    predictors = recipient_predictors(_frame(), _FakeEngine())

    assert predictors["region"].tolist() == ["WALES", "SCOTLAND"]
    assert _frame().table("household")["region"].tolist()[0] == "NORTHERN_IRELAND"


def test_recipient_predictors_sum_person_and_benunit_variables_to_household() -> None:
    predictors = recipient_predictors(_frame(), _FakeEngine())

    assert predictors["employment_income"].tolist() == [10.0, 20.0]
    assert predictors["private_pension_income"].tolist() == [1.0, 2.0]
    assert predictors["self_employment_income"].tolist() == [0.0, 1.0]
    assert predictors["capital_income"].tolist() == [3.0, 4.0]
    # Adults and children are the FRS family roles, as WAS counts them, so
    # the 19-year-old dependant is a child (microcosm#1095).
    assert predictors["num_adults"].tolist() == [2.0, 1.0]
    assert predictors["num_children"].tolist() == [0.0, 1.0]
    assert predictors["rental_income"].tolist() == [100.0, 50.0]
    assert predictors[UK_HBAI_NET_INCOME_PREDICTOR].tolist() == [50000.0, 60000.0]
    # The donor records the bill paid, so the reduction comes off the
    # liability before council tax reduction (microcosm#1095): the paid bill
    # council_tax_localise keeps (microcosm#931).
    assert predictors["council_tax"].tolist() == [750.0, 1200.0]
    assert predictors[UK_WAS_TENURE_CATEGORY_COLUMN].tolist() == [
        "owned_with_mortgage",
        "owned_outright",
    ]
    assert predictors["tenure_owned_with_mortgage"].tolist() == [True, False]
    assert predictors["tenure_private_rent"].tolist() == [False, False]
    assert predictors["tenure_social_rent"].tolist() == [False, False]
    # The stage reads no engine tenure formula.
    assert "is_renting" not in predictors
    assert "is_renting" not in UK_WAS_ENGINE_PREDICTOR_ENTITIES


def test_the_bill_predictor_is_the_paid_bill_kept_before_the_localisation() -> None:
    """The council-tax predictor is the paid bill council_tax_localise keeps
    from before it localises the bill (microcosm#931), so a localised bill,
    rebate or reduction does not move it, bit for bit; a frame without the
    kept bill is refused, naming it."""
    frame = _frame()
    household = frame.table("household").copy()
    # Bills and rebates as a localisation might leave them.
    household["council_tax"] = [4_000.0, 0.1 + 0.2]
    household["council_tax_rebate"] = [0.0, 0.3]

    def with_household(table: pd.DataFrame):
        return uk_national_frame(
            person=frame.table("person"),
            benunit=frame.table("benunit"),
            household=table,
            time_period="2023",
            household_weights=frame.weights_for("household").values,
        )

    predictors = recipient_predictors(with_household(household), _FakeEngine())

    kept = household["council_tax_frs_bill"].to_numpy(dtype=float)
    assert predictors["council_tax"].to_numpy().view(np.uint64).tolist() == (
        kept.view(np.uint64).tolist()
    )
    assert predictors["council_tax"].tolist() == [750.0, 1200.0]
    # The predictor frame keeps its columns and their order.
    assert list(predictors.columns) == list(
        recipient_predictors(_frame(), _FakeEngine()).columns
    )
    without = household.drop(columns="council_tax_frs_bill")
    with pytest.raises(KeyError, match="council_tax_frs_bill"):
        recipient_predictors(with_household(without), _FakeEngine())


def test_recipient_predictors_fail_loud_on_entity_mismatch() -> None:
    class _WrongEntityEngine(_FakeEngine):
        def variable_metadata(self, name):
            if name == "employment_income":
                return SimpleNamespace(entity="household")
            return super().variable_metadata(name)

    with pytest.raises(ValueError, match="employment_income"):
        recipient_predictors(_frame(), _WrongEntityEngine())


def test_household_income_is_the_engine_hbai_income_under_one_name() -> None:
    """The recipient reads the engine's closest concept to the donor's income.

    The donor's ``DVTotinc_bhcR8`` (net income before housing costs, less
    council tax) and the recipient's HBAI net income before the reset to zero
    both carry the predictor name ``household_income`` gives that income, the
    name the LCFS and ETB services stages give it; NTS reads the same engine
    variable to build gross income (microcosm#1164). The engine's
    ``household_net_income``, which also takes off taxes the survey's income
    leaves out and adds the imputed value of NHS, education and transport
    spending, is never read (microcosm#931).
    """

    import microcosm.build.uk_runtime.was_wealth as module

    assert UK_WAS_WEALTH_PREDICTORS[0] == UK_HBAI_NET_INCOME_PREDICTOR
    assert UK_WAS_ENGINE_PREDICTORS[0] == UK_HBAI_NET_INCOME_VARIABLE
    assert dict(UK_WAS_ENGINE_PREDICTOR_NAMES) == {
        UK_HBAI_NET_INCOME_VARIABLE: UK_HBAI_NET_INCOME_PREDICTOR
    }
    assert UK_WAS_ENGINE_PREDICTOR_ENTITIES[UK_HBAI_NET_INCOME_VARIABLE] == "household"
    for names in (
        UK_WAS_WEALTH_PREDICTORS,
        UK_WAS_ENGINE_PREDICTORS,
        UK_WAS_ENGINE_PREDICTOR_ENTITIES,
    ):
        assert "household_net_income" not in names

    # The recipient's predictor is the engine's HBAI income; the frame's
    # household_net_income decoy holds other values and is never read.
    predictors = recipient_predictors(_frame(), _FakeEngine())
    assert predictors[UK_HBAI_NET_INCOME_PREDICTOR].tolist() == [50000.0, 60000.0]
    assert "household_net_income" not in predictors

    # The donor's DVTotinc_bhcR8 under the same name.
    assert module._RAW_TO_CLEAN["DVTotinc_bhcR8"] == UK_HBAI_NET_INCOME_PREDICTOR
    donor = clean_was_household_table(_raw_was())
    assert donor[UK_HBAI_NET_INCOME_PREDICTOR].tolist() == [50000.0, 60000.0]
    assert "household_net_income" not in donor

    # The packaged declaration names both sides, and the stage accepts it.
    stage = load_country_spec("uk").sources.stage_map()["was_wealth"]
    declared = {operation.kind: operation.parameters for operation in stage.operations}
    direct_maps = declared["derive"]["direct_maps"]
    assert direct_maps[UK_HBAI_NET_INCOME_PREDICTOR] == "DVTotinc_bhcR8"
    engine_reads = declared["materialize_rules_engine_predictors"]["predictors"]
    assert tuple(engine_reads) == UK_WAS_WEALTH_ENGINE_PREDICTORS
    chain_predictors = declared["fit_weighted_qrf_chain"]["predictors"]
    assert tuple(chain_predictors) == UK_WAS_WEALTH_PREDICTORS
    module._assert_chain_declaration(stage)


def test_student_loan_waterfall_uses_household_ids_not_positions() -> None:
    person = _frame().table("person").copy()
    balances = pd.Series([900.0, 300.0], index=[1, 2])

    allocated = allocate_student_loan_balance_to_people(
        household_balances=balances,
        household_ids=[1, 2],
        person=person,
    )

    assert allocated.tolist() == [600.0, 300.0, 300.0, 0.0]


def test_student_loan_waterfall_exercises_equal_split_tiers() -> None:
    person = pd.DataFrame(
        {
            "person_household_id": [10, 10, 20, 20, 30, 30],
            "age": [30, 40, 16, 17, 60, 70],
            "student_loan_repayments": [0, 0, 0, 0, 0, 0],
            "student_loans": [0, 0, 0, 0, 0, 0],
            "highest_education": ["TERTIARY", "LOW", "LOW", "LOW", "LOW", "LOW"],
            "current_education": ["NONE", "NONE", "TERTIARY", "LOW", "LOW", "LOW"],
        }
    )

    allocated = allocate_student_loan_balance_to_people(
        household_balances=pd.Series([100.0, 80.0, 60.0], index=[10, 20, 30]),
        household_ids=[10, 20, 30],
        person=person,
    )

    assert allocated.tolist() == [100.0, 0.0, 80.0, 0.0, 30.0, 30.0]


def test_the_support_clip_receipt_gives_the_frames_clone_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every geographic clone's draws are clipped, so the clip receipt gives
    the frame's clone count from two clones up, for the support-clip check to
    multiply its row allowances by; a one-clone receipt keeps its form
    (microcosm#931)."""

    import microcosm.build.uk_runtime.was_wealth as module
    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    donor = clean_was_household_table(_raw_was())

    def fake_impute(*args, **kwargs):
        rows = np.arange(len(kwargs["record_ids"])) % len(donor)
        draws = donor.loc[:, _DRAW_COLUMNS].iloc[rows].reset_index(drop=True)
        return module.UKWASWealthImputationResult(draws=draws, fit_weight_records=())

    monkeypatch.setattr(module, "impute_was_wealth", fake_impute)

    def clip(frame) -> dict:
        transform = UKWASWealthStageTransform(
            stage=_stage(), engine=_FakeEngine(), donor=_raw_was()
        )
        transform(frame)
        return transform.checkpoint_metadata()["evidence"]["support_clip"]

    one = clip(_frame())
    assert set(one) == {"columns"}
    cloned = clip(clone_first_frame(_frame(), 3))
    assert cloned["clone_count"] == 3
    assert set(cloned) == {"columns", "clone_count"}
    assert all(
        receipt["rows_considered"] == 3 * one["columns"][column]["rows_considered"]
        for column, receipt in cloned["columns"].items()
    )


def test_support_clip_and_integer_vehicle_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = clean_was_household_table(_raw_was())
    draws = pd.DataFrame(
        {column: [9_999_999.0, -9_999_999.0] for column in UK_WAS_WEALTH_OUTPUT_COLUMNS}
    )

    clip_result = support_clip_to_donor(draws, donor)
    clipped = clip_result.clipped

    assert clipped["owned_land"].tolist() == [100.0, 10.0]
    assert clipped["net_financial_wealth"].tolist() == [-1_356.0, -4_480.0]
    receipt = clip_result.receipt.evidence()["columns"]
    assert receipt["owned_land"] == {
        "donor_min": 10.0,
        "donor_max": 100.0,
        "clipped_low_rows": 1,
        "clipped_high_rows": 1,
        "rows_considered": 2,
    }
    assert receipt["net_financial_wealth"] == {
        "donor_min": -4_480.0,
        "donor_max": -1_356.0,
        "clipped_low_rows": 1,
        "clipped_high_rows": 1,
        "rows_considered": 2,
    }

    import microcosm.build.uk_runtime.was_wealth as module

    def fake_impute(*args, **kwargs):
        result = donor.loc[:, _DRAW_COLUMNS].reset_index(drop=True)
        result = result.copy()
        result["num_vehicles"] = [1.2, 2.8]
        return module.UKWASWealthImputationResult(
            draws=result,
            fit_weight_records=(
                module.FitWeightRecord("uk_was_2018_20_wealth:test", "explicit"),
            ),
        )

    monkeypatch.setattr(module, "impute_was_wealth", fake_impute)
    transform = UKWASWealthStageTransform(
        stage=_stage(),
        engine=_FakeEngine(),
        donor=_raw_was(),
    )
    assert transform.fit_weight_records == ()
    transformed = transform(_frame())

    assert transform.fit_weight_records == (
        module.FitWeightRecord("uk_was_2018_20_wealth:test", "explicit"),
    )
    assert transformed.table("household")["num_vehicles"].tolist() == [1, 3]
    # The stage records its household-mass conservation receipt: the terminal
    # family gate asserts positively that the weights passed through.
    receipt = transformed.mass_log[-1]
    assert receipt.reason == module.UK_WAS_WEALTH_MASS_CONSERVATION_REASON
    assert receipt.entity == "household"
    assert receipt.old_total == receipt.new_total > 0
    assert receipt.declared_factor == 1.0
    assert transform.last_result is not None
    assert transform.checkpoint_metadata()["evidence"]["support_clip"]["columns"][
        "num_vehicles"
    ] == {
        "donor_min": 1.2,
        "donor_max": 2.8,
        "clipped_low_rows": 0,
        "clipped_high_rows": 0,
        "rows_considered": 2,
    }
    evidence = transform.checkpoint_metadata()["evidence"]
    # The drawn-only components never reach the frame; the split, the
    # secured debts and the buy-to-let part do.
    household = transformed.table("household")
    assert not set(UK_WAS_DRAWN_ONLY_COLUMNS) & set(household.columns)
    assert UK_WAS_DIRECT_SHARE_FRACTION_COLUMN not in household.columns
    assert UK_WAS_BUY_TO_LET_FRACTION_COLUMN not in household.columns
    assert set(UK_WAS_APPENDED_OUTPUT_COLUMNS) <= set(household.columns)
    assert (
        household["directly_held_shares"]
        + household["unit_and_investment_trusts"]
        + household["stocks_and_shares_isa"]
    ).tolist() == pytest.approx(household["corporate_wealth"].tolist())
    # The donors' own buy-to-let property, written on their other residential
    # property (microcosm#1521).
    assert household[UK_WAS_BUY_TO_LET_COLUMN].tolist() == pytest.approx([0.0, 300.0])
    assert evidence["identities"] == {
        "property_wealth_violation_rows": 0,
        "corporate_wealth_violation_rows": 0,
        "gross_financial_wealth_violation_rows": 0,
        "mortgage_debt_violation_rows": 0,
        "net_financial_wealth_violation_rows": 0,
        "share_split_violation_rows": 0,
        "secured_debt_violation_rows": 0,
        "buy_to_let_violation_rows": 0,
        "property_wealth_capped_rows": 0,
        "corporate_wealth_capped_rows": 0,
        "gross_financial_wealth_capped_rows": 0,
        "mortgage_debt_capped_rows": 0,
        "net_financial_wealth_capped_high_rows": 0,
        "net_financial_wealth_capped_low_rows": 0,
        "share_split_undrawn_fraction_rows": 0,
        "secured_debt_zeroed_without_asset_rows": 0,
        "secured_debt_scaled_to_other_mortgage_rows": 0,
        "buy_to_let_undrawn_fraction_rows": 0,
    }
    tenure = evidence["tenure_coherence"]
    assert tenure["main_residence_mortgage_off_mortgaged_tenure_rows"] == 0
    assert tenure["main_residence_value_off_owner_tenure_rows"] == 0
    # The fake imputer hands the outright owner the renter donor's row.
    assert tenure["owner_rows_without_main_residence_value"] == 1
    assert tenure["donor_rows_by_tenure"] == {
        "owned_outright": 0,
        "owned_with_mortgage": 1,
        "private_rent": 0,
        "social_rent": 1,
    }
    assert "student_loan_balance" not in transformed.table("household").columns
    assert transformed.table("person")["student_loan_balance"].sum() == pytest.approx(
        7000.0
    )


def test_stage_transform_is_deterministic_with_fast_synthetic_imputer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import microcosm.build.uk_runtime.was_wealth as module

    donor = clean_was_household_table(_raw_was())
    monkeypatch.setattr(
        module,
        "impute_was_wealth",
        lambda *args, **kwargs: module.UKWASWealthImputationResult(
            draws=donor.loc[:, _DRAW_COLUMNS].reset_index(drop=True),
            fit_weight_records=(),
        ),
    )
    transform = UKWASWealthStageTransform(
        stage=_stage(),
        engine=_FakeEngine(),
        donor=_raw_was(),
    )

    a = transform(_frame())
    b = transform(_frame())

    pd.testing.assert_frame_equal(a.table("household"), b.table("household"))
    pd.testing.assert_frame_equal(a.table("person"), b.table("person"))


def test_stage_transform_requires_a_tab_path_or_donor() -> None:
    transform = UKWASWealthStageTransform(stage=_stage(), engine=_FakeEngine())

    with pytest.raises(ValueError, match="caller-supplied WAS tab path"):
        transform(_frame())


def test_stage_transform_refuses_sha_mismatched_tab(tmp_path) -> None:
    tab = tmp_path / "was.tab"
    tab.write_text("\t".join(_raw_was().columns) + "\n")
    stage = SourceStageSpec.from_mapping(
        {
            "stage": "was_wealth",
            "survey": "test",
            "source": "test",
            "grain": "household",
            "artifacts": [
                {
                    "role": "was_qrf_donor",
                    "kind": "private_microdata",
                    "filename": "was.tab",
                    "sha256": "0" * 64,
                    "size_bytes": tab.stat().st_size,
                    "runtime_sha256_required": True,
                }
            ],
            "operations": [_chain_operation()],
            "outputs": list(UK_WAS_WEALTH_OUTPUT_COLUMNS),
        }
    )
    transform = UKWASWealthStageTransform(
        stage=stage,
        engine=_FakeEngine(),
        was_tab_path=tab,
    )

    with pytest.raises(ValueError, match="sha256 differs from the registered pin"):
        transform(_frame())


def test_was_imputer_uses_checkpointed_chain_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import microcosm.build.uk_runtime.was_wealth as module
    import microcosm.fit

    calls = []
    donors = []
    seeds = []

    class FakeQRF:
        def __init__(self, *, n_estimators, seed, gate_calibration):
            assert n_estimators == 7
            assert gate_calibration == "in_sample"
            seeds.append(seed)

        def start_chain(self, donor, predictors, targets, *, weights):
            assert weights == "weight"
            calls.append((tuple(predictors), tuple(targets)))
            donors.append(len(donor))
            return SimpleNamespace(
                targets=tuple(targets), position=0, weight_kind="explicit"
            )

        def fit_draw_next(
            self,
            donor,
            recipient_predictors,
            raw_prior_draws,
            *,
            state,
            weights,
            quantiles,
            sign_uniforms,
        ):
            assert weights == "weight"
            # Every step draws from uniforms keyed on the recipients' own ids.
            for uniforms in (quantiles, sign_uniforms):
                assert uniforms.shape == (len(recipient_predictors),)
                assert ((uniforms >= 0) & (uniforms < 1)).all()
            target = state.targets[state.position]
            if state.position:
                previous = state.targets[state.position - 1]
                assert previous in raw_prior_draws
            assert raw_prior_draws.index.equals(recipient_predictors.index)
            return SimpleNamespace(
                target=target,
                raw_draw=np.full(len(recipient_predictors), float(state.position + 1)),
                weight_kind="explicit",
                state=SimpleNamespace(
                    targets=state.targets,
                    position=state.position + 1,
                    weight_kind="explicit",
                ),
            )

    monkeypatch.setattr(microcosm.fit, "RegimeGatedQRF", FakeQRF)
    donor = clean_was_household_table(_raw_was())
    recipient = recipient_predictors(_frame(), _FakeEngine())

    result = module.impute_was_wealth(
        donor, recipient, seed=0, n_estimators=7, record_ids=_ids(recipient)
    )

    assert result.draws.columns.tolist() == _DRAW_COLUMNS
    assert [targets for _, targets in calls] == [
        ("owned_land",),
        ("main_residence_value",),
        (
            "other_residential_property_value",
            "non_residential_property_value",
            "other_property_value",
        ),
        (
            "private_pension_wealth",
            "corporate_wealth_excl_isa",
            "stocks_and_shares_isa",
        ),
        (
            "savings",
            "cash_isa",
            "other_financial_assets",
            "num_vehicles",
            "student_loan_balance",
        ),
        ("main_residence_mortgage",),
        ("other_mortgage",),
        ("consumer_debt",),
        # The appended draws, each from its holders (microcosm#1095), the
        # buy-to-let fraction last (microcosm#1521).
        (UK_WAS_DIRECT_SHARE_FRACTION_COLUMN,),
        ("other_residential_property_secured_debt",),
        ("non_residential_property_secured_debt",),
        (UK_WAS_BUY_TO_LET_FRACTION_COLUMN,),
    ]
    base = calls[0][0]
    assert set(UK_WAS_TENURE_PREDICTORS) <= set(base)
    assert "is_renting" not in base
    assert calls[1][0] == (*base, "owned_land")
    assert calls[2][0] == (*base, "owned_land", "main_residence_value")
    assert calls[3][0] == (*base, "owned_land", "property_wealth")
    assert "private_pension_wealth" in calls[4][0]
    assert "corporate_wealth" in calls[4][0]
    prior = tuple(
        column
        for column in UK_WAS_WEALTH_OUTPUT_COLUMNS
        if column not in ("mortgage_debt", "consumer_debt", "net_financial_wealth")
    )
    assert calls[5][0] == (*base, *prior)
    assert calls[6][0] == (*base, *prior, "main_residence_mortgage")
    assert calls[7][0] == (*base, *prior, "mortgage_debt")
    assert calls[8][0] == (*base, *prior, "corporate_wealth_excl_isa")
    debt_base = (
        *base,
        *prior,
        "main_residence_mortgage",
        "other_mortgage",
        "consumer_debt",
    )
    assert calls[9][0] == debt_base
    assert calls[10][0] == (*debt_base, "other_residential_property_secured_debt")
    assert calls[11][0] == (
        *debt_base,
        "other_residential_property_secured_debt",
        "non_residential_property_secured_debt",
    )
    # The stratified targets are fitted on their stratum's donors only: the one
    # mortgaged owner of the two donors; the other mortgages on both; both
    # donors hold share-like wealth outside ISAs and both kinds of property.
    assert donors == [2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2]
    # Both recipients are owners, one of them mortgaged: the outright owner
    # holds no main-residence mortgage by rule but may hold other mortgages,
    # and mortgage_debt is the sum of the two.
    assert result.draws["main_residence_value"].tolist() == [1.0, 1.0]
    assert result.draws["main_residence_mortgage"].tolist() == [1.0, 0.0]
    assert result.draws["other_mortgage"].tolist() == [1.0, 1.0]
    assert result.draws["mortgage_debt"].tolist() == [2.0, 1.0]
    # Totals are sums of the drawn components, never draws of their own.
    assert result.draws["property_wealth"].tolist() == [8.0, 8.0]
    assert result.draws["corporate_wealth"].tolist() == [5.0, 5.0]
    assert result.draws["gross_financial_wealth"].tolist() == [11.0, 11.0]
    assert result.draws["net_financial_wealth"].tolist() == [5.0, 5.0]
    # The appended draws reach every holder: both recipients hold share-like
    # wealth and both kinds of property.
    for column in UK_WAS_APPENDED_DRAWN_COLUMNS:
        assert result.draws[column].tolist() == [1.0, 1.0]
    fitted_targets = [name for _, targets in calls for name in targets]
    assert [record.fit_name for record in result.fit_weight_records] == [
        f"uk_was_2018_20_wealth:{target}" for target in fitted_targets
    ]
    assert {record.weight_kind for record in result.fit_weight_records} == {"explicit"}
    # One independent RNG root per segment, derived from the declared seed.
    assert seeds == list(module.was_wealth_segment_seeds(0))
    assert len(set(seeds)) == module.UK_WAS_CHAIN_SEGMENTS == 12
    assert result.segment_seeds == tuple(seeds)


def test_stratified_target_refuses_a_donor_without_the_stratum() -> None:
    raw = _raw_was()
    raw.loc[0, ["Ten1R8", "HMortGR8", "TotMortR8"]] = [1, 0.0, 0.0]
    donor = clean_was_household_table(raw)
    recipient = recipient_predictors(_frame(), _FakeEngine())

    with pytest.raises(ValueError, match="no household in the tenure stratum"):
        impute_was_wealth(
            donor, recipient, seed=0, n_estimators=2, record_ids=_ids(recipient)
        )


def test_chain_declaration_drift_is_refused() -> None:
    import microcosm.build.uk_runtime.was_wealth as module

    operation = _chain_operation()
    operation["stratified_targets"] = {"mortgage_debt": ["owned_with_mortgage"]}
    stage = SourceStageSpec.from_mapping(
        {
            "stage": "was_wealth",
            "survey": "test",
            "source": "test",
            "grain": "household",
            "artifacts": [],
            "operations": [_materialize_operation(), operation],
            "outputs": list(UK_WAS_WEALTH_OUTPUT_COLUMNS),
        }
    )

    with pytest.raises(ValueError, match="stratified_targets drifted"):
        module._assert_chain_declaration(stage)
    operation = _chain_operation()
    operation["derived_totals"].pop("net_financial_wealth")
    stage = SourceStageSpec.from_mapping(
        {
            "stage": "was_wealth",
            "survey": "test",
            "source": "test",
            "grain": "household",
            "artifacts": [],
            "operations": [_materialize_operation(), operation],
            "outputs": list(UK_WAS_WEALTH_OUTPUT_COLUMNS),
        }
    )
    with pytest.raises(ValueError, match="derived_totals drifted"):
        module._assert_chain_declaration(stage)
    operation = _chain_operation()
    operation["predictors"] = [
        name for name in UK_WAS_WEALTH_PREDICTORS if name != "rental_income"
    ]
    stage = SourceStageSpec.from_mapping(
        {
            "stage": "was_wealth",
            "survey": "test",
            "source": "test",
            "grain": "household",
            "artifacts": [],
            "operations": [_materialize_operation(), operation],
            "outputs": list(UK_WAS_WEALTH_OUTPUT_COLUMNS),
        }
    )
    with pytest.raises(ValueError, match="predictors drifted"):
        module._assert_chain_declaration(stage)

    def stage_with(*operations: dict[str, object]) -> SourceStageSpec:
        return SourceStageSpec.from_mapping(
            {
                "stage": "was_wealth",
                "survey": "test",
                "source": "test",
                "grain": "household",
                "artifacts": [],
                "operations": list(operations),
                "outputs": list(UK_WAS_WEALTH_OUTPUT_COLUMNS),
            }
        )

    # The engine's household_net_income in place of the HBAI income.
    materialize = _materialize_operation()
    materialize["predictors"] = [
        "household_net_income",
        *UK_WAS_WEALTH_ENGINE_PREDICTORS[1:],
    ]
    with pytest.raises(ValueError, match="engine predictors drifted"):
        module._assert_chain_declaration(stage_with(materialize, _chain_operation()))
    # A declared donor column the cleaning does not read under that name: the
    # donor's income under the engine's household_net_income, and the right
    # name read from another column.
    for direct_maps in (
        {"household_net_income": "DVTotinc_bhcR8"},
        {UK_HBAI_NET_INCOME_PREDICTOR: "DVGIEMPR8_AGGR"},
    ):
        derive = {"kind": "derive", "scope": "test", "direct_maps": direct_maps}
        with pytest.raises(ValueError, match="direct_maps drifted"):
            module._assert_chain_declaration(
                stage_with(derive, _materialize_operation(), _chain_operation())
            )
    # Matched in lower case, as the cleaning matches the donor's columns.
    derive = {
        "kind": "derive",
        "scope": "test",
        "direct_maps": {UK_HBAI_NET_INCOME_PREDICTOR: "dvtotinc_bhcr8"},
    }
    module._assert_chain_declaration(
        stage_with(derive, _materialize_operation(), _chain_operation())
    )
    # The buy-to-let split declared on another total, or not at all
    # (microcosm#1521).
    for drifted in ({"of": "non_residential_property_value"}, None):
        operation = _chain_operation()
        if drifted is None:
            operation.pop("buy_to_let_split")
        else:
            operation["buy_to_let_split"] = {
                **operation["buy_to_let_split"],
                **drifted,
            }
        with pytest.raises(ValueError, match="appended draws drifted"):
            module._assert_chain_declaration(
                stage_with(_materialize_operation(), operation)
            )


def test_private_pension_wealth_split_preserves_the_old_corporate_wealth_identity() -> (
    None
):
    """The pension component plus the new corporate_wealth reproduces the
    pre-split corporate_wealth row for row, and the pension component is
    exactly total pensions less current defined-benefit wealth."""
    raw = _raw_was()
    donor = clean_was_household_table(raw)

    old_corporate_wealth = (
        raw["totalpenr8_aggr"]
        - raw["dvvaldbt_scaper8_aggr"]
        + raw["DVFESHARESR8_aggr"]
        + raw["DVFShUKVR8_aggr"]
        + raw["DVFCollVR8_aggr"]
        + raw["DVIISAVR8_aggR"]
    )
    assert (
        donor["corporate_wealth"] + donor["private_pension_wealth"]
    ).tolist() == old_corporate_wealth.tolist()
    assert "private_pension_wealth" in UK_WAS_WEALTH_OUTPUT_COLUMNS
    assert (
        UK_WAS_WEALTH_OUTPUT_COLUMNS.index("private_pension_wealth")
        == UK_WAS_WEALTH_OUTPUT_COLUMNS.index("corporate_wealth") + 1
    )


def test_segment_seeds_are_distinct_and_deterministic() -> None:
    """Each chain segment starts its own fit/draw streams (start_chain respawns
    from the model seed on every call), so the roots must differ and derive
    deterministically from the declared stage seed."""
    import microcosm.build.uk_runtime.was_wealth as module

    seeds = module.was_wealth_segment_seeds(0)

    # Golden pin: the production roots for the declared stage seed 0. Moving
    # them is a spec-visible RNG change, never an accident. The first four are
    # the roots the four-segment chain used before microcosm#1063, the first
    # eight the roots of the chain before its appended draws (microcosm#1095),
    # and the first eleven the roots before the buy-to-let draw
    # (microcosm#1521).
    assert seeds == (
        3757552657,
        673228719,
        3241444873,
        3685993406,
        1216546553,
        2078861726,
        2471122328,
        23012616,
        3031610183,
        2976135721,
        556745865,
        4118645239,
    )
    assert len(seeds) == 12
    assert len(set(seeds)) == 12
    assert seeds[:3] == module.was_wealth_segment_seeds(0, segments=3)
    assert seeds == module.was_wealth_segment_seeds(0)
    assert seeds != module.was_wealth_segment_seeds(1)
    assert all(isinstance(seed, int) for seed in seeds)


def _synthetic_recipients(n: int = 80, seed: int = 1063) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    category = np.resize(np.asarray(UK_TENURE_CATEGORIES), n)
    recipient = pd.DataFrame(
        {
            UK_HBAI_NET_INCOME_PREDICTOR: rng.uniform(5_000, 90_000, n),
            "num_adults": rng.integers(1, 4, n),
            "num_children": rng.integers(0, 3, n),
            "private_pension_income": rng.uniform(0, 20_000, n),
            "employment_income": rng.uniform(0, 60_000, n),
            "self_employment_income": rng.uniform(0, 10_000, n),
            "capital_income": rng.uniform(0, 5_000, n),
            "rental_income": np.where(rng.uniform(size=n) < 0.1, 8_000.0, 0.0),
            "num_bedrooms": rng.integers(1, 6, n),
            "council_tax": rng.uniform(800, 3_000, n),
        }
    )
    for predictor in UK_WAS_TENURE_PREDICTORS:
        recipient[predictor] = category == predictor.removeprefix("tenure_")
    recipient["region"] = np.resize(
        np.asarray(["LONDON", "SCOTLAND", "WALES", "NORTH_EAST", "SOUTH_WEST"]), n
    )
    assert list(recipient.columns) == list(UK_WAS_WEALTH_PREDICTORS)
    recipient[UK_WAS_TENURE_CATEGORY_COLUMN] = category
    return recipient


def _fixture_donor() -> pd.DataFrame:
    from tools.graph_uk_spine_fixture import _was_donor

    return clean_was_household_table(_was_donor())


def test_later_segments_leave_the_earlier_draws_byte_equal() -> None:
    """A later chain segment cannot move an earlier segment's draws.

    Runs the real chain on the hermetic H2 fixture donor, stopping after each
    segment in turn: every segment draws from its own child seed and only
    appends columns.
    """

    donor = _fixture_donor()
    recipient = _synthetic_recipients(48, seed=685)

    full = impute_was_wealth(
        donor, recipient, seed=0, n_estimators=2, record_ids=_ids(recipient)
    )
    assert list(full.draws.columns) == _DRAW_COLUMNS
    import microcosm.build.uk_runtime.was_wealth as module

    for segments in range(1, module.UK_WAS_CHAIN_SEGMENTS):
        partial = impute_was_wealth(
            donor,
            recipient,
            seed=0,
            n_estimators=2,
            record_ids=_ids(recipient),
            segments=segments,
        )
        pd.testing.assert_frame_equal(
            partial.draws, full.draws.loc[:, list(partial.draws.columns)]
        )
        assert partial.segment_seeds == full.segment_seeds
    # One fit record per drawn target; the derived totals are never fitted.
    derived = {*UK_WAS_DERIVED_TOTALS, "net_financial_wealth"}
    assert len(full.fit_weight_records) == len(_DRAW_COLUMNS) - len(derived)


def test_real_chain_holds_the_tenure_rules_and_the_identities() -> None:
    donor = _fixture_donor()
    recipient = _synthetic_recipients()
    category = recipient[UK_WAS_TENURE_CATEGORY_COLUMN].to_numpy()

    draws = impute_was_wealth(
        donor, recipient, seed=0, n_estimators=3, record_ids=_ids(recipient)
    ).draws

    owner = np.isin(category, ["owned_outright", "owned_with_mortgage"])
    mortgaged = category == "owned_with_mortgage"
    # The two structural columns live in their tenure stratum and nowhere else;
    # every fixture donor of the stratum holds a positive value.
    assert (draws.loc[~owner, "main_residence_value"] == 0.0).all()
    assert (draws.loc[owner, "main_residence_value"] > 0.0).all()
    assert (draws.loc[~mortgaged, "main_residence_mortgage"] == 0.0).all()
    assert (draws.loc[mortgaged, "main_residence_mortgage"] > 0.0).all()
    # The other mortgages are carried on every tenure and mortgage_debt is
    # the sum of the two, so a renter's buy-to-let keeps its mortgage.
    assert (draws["other_mortgage"] >= 0.0).all()
    assert (
        draws["mortgage_debt"]
        == draws["main_residence_mortgage"] + draws["other_mortgage"]
    ).all()
    raw_identities = wealth_identity_violations(draws)
    assert {key: raw_identities[key] for key in _TOTAL_IDENTITY_KEYS} == dict.fromkeys(
        _TOTAL_IDENTITY_KEYS, 0
    )
    # The appended debts are drawn on their holders only.
    for debt, asset in UK_WAS_HOLDER_STRATA.items():
        if debt != UK_WAS_DIRECT_SHARE_FRACTION_COLUMN:
            assert (draws.loc[draws[asset] <= 0.0, debt] == 0.0).all()

    capped, fired = cap_derived_totals_to_donor_range(draws, donor)
    clipped = support_clip_to_donor(capped, donor)
    # The cap keeps every total inside the donor's range, so the support clip
    # moves nothing and the identities survive it; the split and the debts
    # written on the final totals hold too.
    assert all(
        column["clipped_low_rows"] == 0 and column["clipped_high_rows"] == 0
        for column in clipped.receipt.evidence()["columns"].values()
    )
    written, _ = write_share_split_and_secured_debt(clipped.clipped)
    written, buy_to_let_rows = write_buy_to_let_split(
        written, drawn=draws[UK_WAS_BUY_TO_LET_OF_COLUMN].to_numpy() > 0.0
    )
    assert set(wealth_identity_violations(written).values()) == {0}
    assert buy_to_let_rows == {"buy_to_let_undrawn_fraction_rows": 0}
    assert (written["directly_held_shares"] > 0.0).any()
    assert (written["unit_and_investment_trusts"] > 0.0).any()
    # The fixture donors hold their other residential property either as
    # other houses or as buy-to-let, and the draw keeps both kinds of holder
    # (microcosm#1521).
    holders = written[UK_WAS_BUY_TO_LET_OF_COLUMN] > 0.0
    part = written.loc[holders, UK_WAS_BUY_TO_LET_COLUMN]
    assert (part > 0.0).any()
    assert (part < written.loc[holders, UK_WAS_BUY_TO_LET_OF_COLUMN]).any()
    assert set(fired) == {
        "property_wealth_capped_rows",
        "corporate_wealth_capped_rows",
        "gross_financial_wealth_capped_rows",
        "mortgage_debt_capped_rows",
        "net_financial_wealth_capped_high_rows",
        "net_financial_wealth_capped_low_rows",
    }

    receipt = tenure_coherence_receipt(
        donor=donor,
        recipient_category=recipient[UK_WAS_TENURE_CATEGORY_COLUMN],
        recipient_draws=clipped.clipped,
        recipient_weights=np.ones(len(recipient)),
    )
    assert receipt["main_residence_mortgage_off_mortgaged_tenure_rows"] == 0
    assert receipt["main_residence_value_off_owner_tenure_rows"] == 0
    assert receipt["owner_rows_without_main_residence_value"] == 0
    shares = receipt["positive_share_by_tenure"]["main_residence_value"]
    assert shares["social_rent"] == {"donor": 0.0, "recipient": 0.0}
    assert shares["owned_outright"] == {"donor": 1.0, "recipient": 1.0}
    # The fixture donor carries mortgages on other property off a mortgaged
    # tenure; the chain carries them too, and the receipt says how much on
    # each side.
    assert receipt["donor_mortgage_debt_mass_off_mortgaged_tenure"] > 0.0
    assert receipt["mortgage_debt_rows_off_mortgaged_tenure"] >= 0
    assert receipt["donor_other_property_mortgage_mass_off_mortgaged_tenure"] == (
        pytest.approx(receipt["donor_mortgage_debt_mass_off_mortgaged_tenure"])
    )
    assert receipt["donor_main_residence_mortgage_mass_off_mortgaged_tenure"] == 0.0


def test_split_and_secured_debt_are_written_on_the_final_totals() -> None:
    """microcosm#1095: the split sums to the final non-ISA total; each debt
    sits on a held asset and within the mortgages on other property."""

    draws = pd.DataFrame(
        {
            "corporate_wealth": [100.0, 50.0, 30.0, 0.0],
            "stocks_and_shares_isa": [20.0, 50.0, 10.0, 0.0],
            # The third row's ISA was lowered by a clip: a non-ISA total with no
            # drawn split, which goes to the directly held shares.
            "corporate_wealth_excl_isa": [80.0, 0.0, 0.0, 0.0],
            UK_WAS_DIRECT_SHARE_FRACTION_COLUMN: [0.25, 0.0, 0.0, 0.0],
            "other_residential_property_value": [1000.0, 0.0, 500.0, 900.0],
            "non_residential_property_value": [0.0, 0.0, 400.0, 100.0],
            "other_residential_property_secured_debt": [300.0, 40.0, 300.0, 50.0],
            "non_residential_property_secured_debt": [10.0, 0.0, 300.0, 25.0],
            "other_mortgage": [500.0, 100.0, 300.0, 1000.0],
        }
    )

    written, rows = write_share_split_and_secured_debt(draws)

    assert written["directly_held_shares"].tolist() == [20.0, 0.0, 20.0, 0.0]
    assert written["unit_and_investment_trusts"].tolist() == [60.0, 0.0, 0.0, 0.0]
    # A debt beside no asset is zero (first row's buildings, second row's
    # houses); the third row's 600 of debt passes its 300 of mortgages and
    # both halve.
    assert written["other_residential_property_secured_debt"].tolist() == [
        300.0,
        0.0,
        150.0,
        50.0,
    ]
    assert written["non_residential_property_secured_debt"].tolist() == [
        0.0,
        0.0,
        150.0,
        25.0,
    ]
    assert rows == {
        "share_split_undrawn_fraction_rows": 1,
        "secured_debt_zeroed_without_asset_rows": 2,
        "secured_debt_scaled_to_other_mortgage_rows": 1,
    }
    # The chain's own totals are not under test here: zero them so only the
    # split and the debts are read.
    totals = dict.fromkeys(
        (
            *UK_WAS_DERIVED_TOTALS,
            *(c for parts in UK_WAS_DERIVED_TOTALS.values() for c in parts),
            "net_financial_wealth",
            *UK_WAS_NET_FINANCIAL_LIABILITIES,
        ),
        0.0,
    )
    for kept in (
        "corporate_wealth",
        "stocks_and_shares_isa",
        "corporate_wealth_excl_isa",
        "other_mortgage",
        *UK_WAS_HOLDER_STRATA.values(),
    ):
        totals.pop(kept, None)
    identities = wealth_identity_violations(written.assign(**totals))
    assert identities["share_split_violation_rows"] == 0
    assert identities["secured_debt_violation_rows"] == 0
    # A debt beside no asset and a split that misses its total are counted.
    broken = written.copy()
    broken.loc[1, "non_residential_property_secured_debt"] = 5.0
    broken.loc[0, "directly_held_shares"] = 0.0
    identities = wealth_identity_violations(broken.assign(**totals))
    assert identities["share_split_violation_rows"] == 1
    assert identities["secured_debt_violation_rows"] == 1


def test_buy_to_let_part_is_written_on_the_final_total() -> None:
    """microcosm#1521: the part is the drawn fraction of the final other
    residential property, so it lies between zero and that total."""

    draws = pd.DataFrame(
        {
            # The second row's total was lowered after the draw; the third
            # holds a total the chain drew none for (a lifted zero); the
            # fourth holds none; the fifth's fraction is out of range.
            UK_WAS_BUY_TO_LET_OF_COLUMN: [1000.0, 400.0, 250.0, 0.0, 600.0],
            UK_WAS_BUY_TO_LET_FRACTION_COLUMN: [0.25, 1.0, 0.0, 0.0, 1.5],
        }
    )
    drawn = np.array([True, True, False, False, True])

    written, rows = write_buy_to_let_split(draws, drawn=drawn)

    assert written[UK_WAS_BUY_TO_LET_COLUMN].tolist() == [
        250.0,
        400.0,
        UK_WAS_UNDRAWN_BUY_TO_LET_FRACTION * 250.0,
        0.0,
        600.0,
    ]
    assert rows == {"buy_to_let_undrawn_fraction_rows": 1}
    with pytest.raises(ValueError, match="every household once"):
        write_buy_to_let_split(draws, drawn=drawn[:2])
    # The identity reads the part against its total, on the stage's columns.
    totals = dict.fromkeys(
        (
            *UK_WAS_DERIVED_TOTALS,
            *(c for parts in UK_WAS_DERIVED_TOTALS.values() for c in parts),
            "net_financial_wealth",
            *UK_WAS_NET_FINANCIAL_LIABILITIES,
        ),
        0.0,
    )
    totals.pop(UK_WAS_BUY_TO_LET_OF_COLUMN)
    identities = wealth_identity_violations(written.assign(**totals))
    assert identities["buy_to_let_violation_rows"] == 0
    broken = written.copy()
    broken.loc[0, UK_WAS_BUY_TO_LET_COLUMN] = 1000.5
    broken.loc[3, UK_WAS_BUY_TO_LET_COLUMN] = -1.0
    identities = wealth_identity_violations(broken.assign(**totals))
    assert identities["buy_to_let_violation_rows"] == 2


def test_total_cap_takes_the_excess_from_the_remainder_first() -> None:
    donor = clean_was_household_table(_raw_was())
    draws = donor.loc[[0], _DRAW_COLUMNS].reset_index(drop=True)
    # Push the property total 500 past the donor's largest (104,100) with
    # donor-plausible components: the remainder (90) goes first, then the
    # buildings, and the main residence is never touched.
    draws.loc[0, "non_residential_property_value"] += 500.0
    draws.loc[0, "property_wealth"] += 500.0

    capped, fired = cap_derived_totals_to_donor_range(draws, donor)

    # One row capped: the count prints as its extreme-count band (C-40).
    assert fired["property_wealth_capped_rows"] == "<3"
    assert capped.loc[0, "property_wealth"] == 104_100.0
    assert capped.loc[0, "other_property_value"] == 0.0
    assert capped.loc[0, "non_residential_property_value"] == 3_090.0
    assert capped.loc[0, "main_residence_value"] == 100_000.0
    assert set(wealth_identity_violations(capped).values()) == {0}


def test_was_draws_move_only_for_the_households_whose_inputs_move() -> None:
    """Keyed on household ids: reordering, one changed and one added move no other."""

    from test_support.microcosm_build.uk_keyed_draws import (
        assert_draws_are_keyed_on_ids,
    )

    donor = clean_was_household_table(_raw_was())
    recipient = recipient_predictors(_frame(), _FakeEngine())

    def draw(rows: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
        return impute_was_wealth(
            donor, rows, seed=0, n_estimators=3, record_ids=ids
        ).draws.reset_index(drop=True)

    assert_draws_are_keyed_on_ids(
        draw,
        recipient,
        _ids(recipient),
        perturbed_column=UK_HBAI_NET_INCOME_PREDICTOR,
        perturbed_value=12_345.0,
    )


# --- The area home values inside the chain (microcosm#931) ------------------------


def _doubling_localiser(calls: list, *, rows: np.ndarray | None = None):
    """A stand-in localiser: doubles the positive draws of ``rows`` (every
    row by default) and records each draw it is called with."""

    from microcosm.build.uk_runtime.area_home_values import UKAreaHomeValues

    def localise(value: np.ndarray) -> UKAreaHomeValues:
        calls.append(np.array(value, copy=True))
        chosen = np.ones(len(value), dtype=bool) if rows is None else rows
        rewritten = chosen & (value > 0)
        return UKAreaHomeValues(
            value=np.where(rewritten, value * 2.0, value),
            rank_basis=np.array(value, copy=True),
            # An invented point for each row, by its position.
            slice_point=(np.arange(len(value), dtype=float) + 0.5) / len(value),
            rewritten=rewritten,
            source=rewritten.astype(np.int64),
            clone_count=1,
            sources_rewritten_by_region={},
            sources_by_home_value_source={},
            sources_at_cap=0,
            ranking="weighted_slice_within_region_imd_decile_band_and_clone",
            fallback_ranking="weighted_slice_within_constituency_and_clone",
            rank_groups=0,
            ranked_sources=0,
            sources_alone_in_group=0,
            sources_sharing_group=0,
            knots_basis_year=2024,
            knots_sha256="0" * 64,
            regional_reference_sha256="0" * 64,
            cells_sha256="0" * 64,
        )

    return localise


def _bits(values) -> list[int]:
    return np.asarray(values, dtype=np.float64).view(np.int64).tolist()


def test_segments_one_and_two_draw_bit_for_bit_with_a_localiser() -> None:
    """Segment seeds are prefix-stable and the localiser runs after segment
    2, so the land and the main residence draw as without it; the draw is
    kept as the rank basis, with the point the localiser read its knots at
    (microcosm#1815), and the main residence is the localiser's."""

    from microcosm.build.uk_runtime.property_localisation import (
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
    )

    donor = _fixture_donor()
    recipient = _synthetic_recipients(48, seed=685)
    plain = impute_was_wealth(
        donor, recipient, seed=0, n_estimators=2, record_ids=_ids(recipient), segments=2
    )
    calls: list = []
    localised = impute_was_wealth(
        donor,
        recipient,
        seed=0,
        n_estimators=2,
        record_ids=_ids(recipient),
        segments=2,
        main_residence_localiser=_doubling_localiser(calls),
    )

    assert RANK_BASIS_COLUMN not in plain.draws
    assert SLICE_POINT_COLUMN not in plain.draws
    assert plain.main_residence_localisation is None
    assert _bits(localised.draws["owned_land"]) == _bits(plain.draws["owned_land"])
    drawn = plain.draws["main_residence_value"].to_numpy()
    assert len(calls) == 1 and _bits(calls[0]) == _bits(drawn)
    assert _bits(localised.draws[RANK_BASIS_COLUMN]) == _bits(drawn)
    assert _bits(localised.draws[SLICE_POINT_COLUMN]) == _bits(
        localised.main_residence_localisation.slice_point
    )
    assert _bits(localised.draws["main_residence_value"]) == _bits(
        np.where(drawn > 0, drawn * 2.0, drawn)
    )
    assert localised.fit_weight_records == plain.fit_weight_records
    assert localised.segment_seeds == plain.segment_seeds
    assert localised.main_residence_localisation is not None


def test_every_segment_from_three_on_conditions_on_the_localised_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Segments 3 to 12 read the localiser's main residence: segment 3 and
    segments 6 to 12 as a predictor, segments 4 and 5 through the property
    total, which sums it."""

    import microcosm.build.uk_runtime.was_wealth as module
    import microcosm.fit

    seen: dict[tuple[str, ...], pd.DataFrame] = {}

    class RecordingQRF:
        def __init__(self, *, n_estimators, seed, gate_calibration):
            pass

        def start_chain(self, donor, predictors, targets, *, weights):
            return SimpleNamespace(
                targets=tuple(targets), position=0, weight_kind="explicit"
            )

        def fit_draw_next(
            self,
            donor,
            recipient_predictors,
            raw_prior_draws,
            *,
            state,
            weights,
            quantiles,
            sign_uniforms,
        ):
            seen.setdefault(state.targets, recipient_predictors.copy())
            return SimpleNamespace(
                raw_draw=np.full(len(recipient_predictors), 100.0),
                weight_kind="explicit",
                state=SimpleNamespace(
                    targets=state.targets,
                    position=state.position + 1,
                    weight_kind="explicit",
                ),
            )

    monkeypatch.setattr(microcosm.fit, "RegimeGatedQRF", RecordingQRF)
    donor = clean_was_household_table(_raw_was())
    recipient = recipient_predictors(_frame(), _FakeEngine())
    calls: list = []
    module.impute_was_wealth(
        donor,
        recipient,
        seed=0,
        n_estimators=2,
        record_ids=_ids(recipient),
        main_residence_localiser=_doubling_localiser(calls),
    )

    # Both recipients own: segment 2 drew 100 each, the localiser doubled it,
    # and segment 3 read the doubled value.
    assert _bits(calls[0]) == _bits([100.0, 100.0])
    segment_three = seen[
        (
            "other_residential_property_value",
            "non_residential_property_value",
            "other_property_value",
        )
    ]
    assert segment_three["main_residence_value"].tolist() == [200.0, 200.0]
    assert "main_residence_value" not in seen[("main_residence_value",)]
    # Segment 3 and segments 6 to 12 read the main residence (the mortgage
    # segments the mortgaged stratum's one row), each the localised value.
    reading = {
        targets: predictors
        for targets, predictors in seen.items()
        if "main_residence_value" in predictors
    }
    assert len(reading) == 8, sorted(reading)
    for targets, predictors in reading.items():
        assert set(predictors["main_residence_value"].tolist()) == {200.0}, targets
    # Every drawn component is 100 and the localiser doubled the home, so the
    # property total every later segment reads is four components and 200.
    totals = [
        predictors for predictors in seen.values() if "property_wealth" in predictors
    ]
    assert totals
    for predictors in totals:
        assert set(predictors["property_wealth"].tolist()) == {600.0}


def test_rows_the_localiser_leaves_draw_bit_for_bit_through_the_chain() -> None:
    """Every draw is keyed on its household and the forests are fitted on the
    donors, so a row whose main residence the localiser keeps (Scotland and
    Northern Ireland, here every row outside the localised regions) draws
    every segment bit for bit as without it."""

    from microcosm.build.uk_runtime.property_localisation import (
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
    )

    donor = _fixture_donor()
    recipient = _synthetic_recipients(40, seed=931)
    localised_rows = recipient["region"].isin(["LONDON", "WALES"]).to_numpy()
    plain = impute_was_wealth(
        donor, recipient, seed=0, n_estimators=2, record_ids=_ids(recipient)
    )
    localised = impute_was_wealth(
        donor,
        recipient,
        seed=0,
        n_estimators=2,
        record_ids=_ids(recipient),
        main_residence_localiser=_doubling_localiser([], rows=localised_rows),
    )

    kept = ~localised_rows
    assert list(localised.draws.columns) == [
        *_DRAW_COLUMNS,
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
    ]
    for column in _DRAW_COLUMNS:
        assert _bits(localised.draws.loc[kept, column]) == _bits(
            plain.draws.loc[kept, column]
        ), column
    owners = localised_rows & (plain.draws["main_residence_value"].to_numpy() > 0)
    assert owners.any()
    assert (
        localised.draws.loc[owners, "main_residence_value"].to_numpy()
        == 2.0 * plain.draws.loc[owners, "main_residence_value"].to_numpy()
    ).all()
    # The localised owners' totals follow their main residence: the chain's
    # own totals are the sums of their drawn components.
    identities = wealth_identity_violations(localised.draws)
    assert {key: identities[key] for key in _TOTAL_IDENTITY_KEYS} == dict.fromkeys(
        _TOTAL_IDENTITY_KEYS, 0
    )


def test_the_support_clip_leaves_the_declared_exempt_columns() -> None:
    from microcosm.build.uk_runtime.area_home_values import (
        AREA_HOME_VALUES_EXEMPT_COLUMNS,
    )

    donor = clean_was_household_table(_raw_was())
    draws = donor.loc[[0], _DRAW_COLUMNS].reset_index(drop=True)
    draws.loc[0, "main_residence_value"] = 300_000.0
    draws.loc[0, "property_wealth"] = 304_100.0
    draws.loc[0, "owned_land"] = 1_000.0

    exempt = support_clip_to_donor(
        draws, donor, exempt=frozenset(AREA_HOME_VALUES_EXEMPT_COLUMNS)
    )
    plain = support_clip_to_donor(draws, donor)

    assert exempt.clipped.loc[0, "main_residence_value"] == 300_000.0
    assert exempt.clipped.loc[0, "property_wealth"] == 304_100.0
    columns = exempt.receipt.evidence()["columns"]
    for column in AREA_HOME_VALUES_EXEMPT_COLUMNS:
        assert columns[column] == {"exempt": True, "rows_considered": 1}
    # Every other column is clipped as before; without the exemption the two
    # are clipped too.
    assert exempt.clipped.loc[0, "owned_land"] == plain.clipped.loc[0, "owned_land"]
    assert plain.clipped.loc[0, "main_residence_value"] == 100_000.0


def test_the_cap_keeps_other_property_beside_a_localised_home() -> None:
    """A localised main residence above the donor's largest raises its row's
    largest property total by the excess, so the excess is never taken out of
    the household's other property: beside a home above the donor's largest,
    the other property keeps the room the donor's largest total leaves beside
    the donor's largest home, as beside a drawn home at the donor's largest
    (C-18). Only the rows the localiser rewrote get the room; without them
    the cap is as before."""

    donor = clean_was_household_table(_raw_was())
    draws = donor.loc[[0], _DRAW_COLUMNS].reset_index(drop=True)
    # The owner donor's own components, with its main residence lifted
    # 200,000 past the donor's largest by the localiser.
    draws.loc[0, "main_residence_value"] = 300_000.0
    before = draws.copy()
    other_property = (
        "owned_land",
        "other_residential_property_value",
        "non_residential_property_value",
        "other_property_value",
    )

    capped, fired = cap_derived_totals_to_donor_range(
        draws, donor, localised=np.array([True])
    )

    for column in (*other_property, "main_residence_value"):
        assert capped.loc[0, column] == before.loc[0, column], column
    assert capped.loc[0, "property_wealth"] == 304_100.0
    assert fired["property_wealth_capped_rows"] == 0
    assert set(wealth_identity_violations(capped).values()) == {0}
    # Without the localised flag the largest total is the donor's, as before
    # the area home values: the other property pays for the lifted home, and
    # the home itself is never reduced.
    unflagged, unflagged_fired = cap_derived_totals_to_donor_range(draws, donor)
    assert unflagged_fired["property_wealth_capped_rows"] == "<3"
    for column in other_property:
        assert unflagged.loc[0, column] == 0.0, column
    assert unflagged.loc[0, "main_residence_value"] == 300_000.0
    # Beside the lifted home, other property past the donor's room is still
    # capped, from the remainder first.
    draws.loc[0, "non_residential_property_value"] += 500.0
    capped, fired = cap_derived_totals_to_donor_range(
        draws, donor, localised=np.array([True])
    )
    assert fired["property_wealth_capped_rows"] == "<3"
    assert capped.loc[0, "property_wealth"] == 304_100.0
    assert capped.loc[0, "other_property_value"] == 0.0
    assert capped.loc[0, "main_residence_value"] == 300_000.0
    with pytest.raises(ValueError, match="one localised flag"):
        cap_derived_totals_to_donor_range(
            draws, donor, localised=np.array([True, False])
        )


def test_beside_a_lifted_home_other_property_keeps_only_the_donors_room() -> None:
    """The other property beside a home above the donor's largest keeps the
    room the donor's largest total leaves beside the donor's largest home, and
    no more, even where it is a donor's own other property (C-18)."""

    donor = clean_was_household_table(_raw_was())
    other_property = [
        column
        for column in UK_WAS_DERIVED_TOTALS["property_wealth"]
        if column != "main_residence_value"
    ]
    draws = donor.loc[[0], _DRAW_COLUMNS].reset_index(drop=True)
    draws.loc[0, "main_residence_value"] = 300_000.0
    # The renter donor's other property, 6,500 in all, beside the lifted home.
    draws.loc[0, other_property] = donor.loc[1, other_property].to_numpy()
    room = float(donor["property_wealth"].max() - donor["main_residence_value"].max())

    capped, fired = cap_derived_totals_to_donor_range(
        draws, donor, localised=np.array([True])
    )

    assert float(draws.loc[0, other_property].sum()) > room
    assert float(capped.loc[0, other_property].sum()) == pytest.approx(room)
    assert capped.loc[0, "main_residence_value"] == 300_000.0
    assert fired["property_wealth_capped_rows"] == "<3"


def test_the_cap_gives_room_to_the_localised_rows_alone() -> None:
    """Two rows lifted past the donor's largest main residence: the one the
    localiser rewrote keeps its other property, the other pays as before."""

    donor = clean_was_household_table(_raw_was())
    draws = donor.loc[[0, 0], _DRAW_COLUMNS].reset_index(drop=True)
    draws["main_residence_value"] = 300_000.0

    capped, fired = cap_derived_totals_to_donor_range(
        draws, donor, localised=np.array([True, False])
    )

    other_property = [
        column
        for column in UK_WAS_DERIVED_TOTALS["property_wealth"]
        if column != "main_residence_value"
    ]
    assert capped.loc[0, "property_wealth"] == 304_100.0
    assert (
        capped.loc[0, other_property].tolist() == draws.loc[0, other_property].tolist()
    )
    assert capped.loc[1, "property_wealth"] == 300_000.0
    assert set(capped.loc[1, other_property].tolist()) == {0.0}
    assert (capped["main_residence_value"] == 300_000.0).all()
    assert fired["property_wealth_capped_rows"] == "<3"
    assert set(wealth_identity_violations(capped).values()) == {0}


def test_the_capped_counts_band_distinct_sources_among_the_counted_rows() -> None:
    from microcosm.build.uk_runtime.receipt_counts import extreme_count

    donor = clean_was_household_table(_raw_was())
    rows = 24
    draws = donor.loc[[0] * rows, _DRAW_COLUMNS].reset_index(drop=True)
    draws["non_residential_property_value"] += 500.0
    # Twelve sources in two clones each; clone 0's rows are the even ones.
    sources = np.repeat(np.arange(1, 13), 2)
    counted = np.tile([True, False], 12)

    _, by_rows = cap_derived_totals_to_donor_range(draws, donor)
    _, by_sources = cap_derived_totals_to_donor_range(
        draws, donor, sources=sources, counted=counted
    )

    assert by_rows["property_wealth_capped_rows"] == extreme_count(24) == "10-49"
    assert by_sources["property_wealth_capped_rows"] == extreme_count(12)
    assert by_sources["corporate_wealth_capped_rows"] == 0
    _, few = cap_derived_totals_to_donor_range(
        draws, donor, sources=np.repeat([1, 2], 12), counted=np.ones(rows, bool)
    )
    assert few["property_wealth_capped_rows"] == "<3"
    with pytest.raises(ValueError, match="one source and one counted flag"):
        cap_derived_totals_to_donor_range(draws, donor, sources=sources[:3])


def test_the_cap_counts_sources_in_clone_zero_not_the_union_over_clones() -> None:
    """Source 3 is capped in clone 1 only, as a per-clone draw can make it:
    clone 0 holds two capped sources ("<3"), where the union over clones
    would read three ("3-9", C-44)."""

    from microcosm.build.uk_runtime.receipt_counts import extreme_count

    donor = clean_was_household_table(_raw_was())
    draws = donor.loc[[0] * 6, _DRAW_COLUMNS].reset_index(drop=True)
    sources = np.array([1, 1, 2, 2, 3, 3])
    clone = np.array([0, 1, 0, 1, 0, 1])
    pushed = np.array([True, True, True, True, False, True])
    draws.loc[pushed, "non_residential_property_value"] += 500.0

    _, fired = cap_derived_totals_to_donor_range(
        draws, donor, sources=sources, counted=clone == 0
    )
    _, over_clones = cap_derived_totals_to_donor_range(draws, donor, sources=sources)

    assert fired["property_wealth_capped_rows"] == extreme_count(2) == "<3"
    assert over_clones["property_wealth_capped_rows"] == "3-9"


def _area_cells() -> tuple[str, str, str]:
    """An English (MSOA, band) cell of the committed value block, and a Welsh
    MSOA."""

    from microcosm.build.uk_runtime.area_home_values import (
        load_committed_area_home_values_resources,
    )

    keys = load_committed_area_home_values_resources().cells.keys
    msoa, band = next(key for key in keys if key.startswith("E02")).split("|")
    welsh = next(key for key in keys if key.startswith("W02")).split("|")[0]
    return msoa, band, welsh


def _area_frame() -> object:
    """``_frame``'s two owners placed in a London and a Welsh constituency of
    the committed knots, each its own source household: the London owner in
    an English cell of the committed value block, its band observed, which it
    reads; the Welsh owner's band a placeholder, so it reads its
    constituency (microcosm#1521)."""

    from microcosm.build.uk_runtime.area_home_values import (
        load_committed_area_home_values_resources,
    )

    seats = sorted(load_committed_area_home_values_resources().knots.quantiles)
    english = next(code for code in seats if code.startswith("E"))
    welsh = next(code for code in seats if code.startswith("W"))
    msoa, band, welsh_msoa = _area_cells()
    frame = _frame()
    household = frame.table("household").copy()
    household["region"] = ["LONDON", "WALES"]
    household["constituency_code"] = pd.array([english, welsh], dtype="string")
    household["msoa_code"] = pd.array([msoa, welsh_msoa], dtype="string")
    household["council_tax_band"] = [band, "D"]
    household["council_tax_band_observed"] = np.array([True, False])
    # The root's IMD decile, which the cell rank reads beside the region and
    # the band; the Welsh row's is the code for none observed.
    household["imd_decile"] = np.array([3, 0], dtype=np.int64)
    household["source_household_id"] = household["household_id"].to_numpy()
    household["household_support_channel"] = ["frs", "frs"]
    return uk_national_frame(
        person=frame.table("person"),
        benunit=frame.table("benunit"),
        household=household,
        time_period="2023",
        household_weights=frame.weights_for("household").values,
    )


def _area_stage() -> SourceStageSpec:
    """``_stage`` declaring the area home values in full."""

    from microcosm.build.source_manifest import SourceOperationSpec
    from microcosm.build.uk_runtime import area_home_values as ahv
    from microcosm.build.uk_runtime.property_localisation import (
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
    )
    from microcosm.build.uk_runtime.regional_uprating import (
        UK_REGIONAL_LAND_VALUES_RESOURCE,
    )

    stage = _stage()
    return SourceStageSpec(
        stage=stage.stage,
        survey=stage.survey,
        source=stage.source,
        grain=stage.grain,
        artifacts=tuple(
            {
                "role": role,
                "kind": "public_aggregate_reference",
                "resource": resource,
                "format": "json",
                "runtime_sha256_required": True,
            }
            for role, resource in (
                (ahv.CELLS_ARTIFACT_ROLE, ahv.CELLS_RESOURCE),
                (ahv.KNOTS_ARTIFACT_ROLE, ahv.KNOTS_RESOURCE),
                (
                    ahv.REGIONAL_REFERENCE_ARTIFACT_ROLE,
                    UK_REGIONAL_LAND_VALUES_RESOURCE,
                ),
            )
        ),
        operations=(
            *stage.operations,
            SourceOperationSpec(
                kind="support_clip",
                parameters={
                    "range": "donor_realized",
                    "exempt": list(ahv.AREA_HOME_VALUES_EXEMPT_COLUMNS),
                },
            ),
            SourceOperationSpec(
                kind=ahv.AREA_HOME_VALUES_OPERATION_KIND,
                parameters=ahv.area_home_values_operation_parameters(),
            ),
        ),
        outputs=(*stage.outputs, RANK_BASIS_COLUMN, SLICE_POINT_COLUMN),
        nonnegative_outputs=stage.nonnegative_outputs,
    )


def test_the_stage_builds_the_localiser_only_where_it_is_declared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import microcosm.build.uk_runtime.was_wealth as module
    from microcosm.build.uk_runtime.property_localisation import RANK_BASIS_COLUMN

    donor = clean_was_household_table(_raw_was())
    localisers = []

    def fake_impute(*args, **kwargs):
        localisers.append(kwargs["main_residence_localiser"])
        draws = donor.loc[:, _DRAW_COLUMNS].reset_index(drop=True)
        return module.UKWASWealthImputationResult(draws=draws, fit_weight_records=())

    monkeypatch.setattr(module, "impute_was_wealth", fake_impute)
    transform = UKWASWealthStageTransform(
        stage=_stage(), engine=_FakeEngine(), donor=_raw_was()
    )
    household = transform(_area_frame()).table("household")

    assert localisers == [None]
    assert RANK_BASIS_COLUMN not in household
    evidence = transform.checkpoint_metadata()["evidence"]
    assert "area_home_values" not in evidence
    assert not any(
        receipt.get("exempt")
        for receipt in evidence["support_clip"]["columns"].values()
    )


def test_a_declared_stage_localises_its_owners_and_the_uprating_lands_them() -> None:
    """End to end on two invented owners: the WAS stage reads their homes off
    the committed value block's cell and a committed constituency's knots
    inside the chain, keeps the draw, leaves the two exempt columns to the
    support clip and records the evidence block; the regional uprating,
    dividing by the kept draw, lands each home on its knot value to one
    rounding."""

    from microcosm.build.uk_runtime import area_home_values as ahv
    from microcosm.build.uk_runtime.property_localisation import (
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
    )
    from microcosm.build.uk_runtime.regional_uprating import (
        UKRegionalPropertyUpratingStageTransform,
    )

    frame = _area_frame()
    transform = UKWASWealthStageTransform(
        stage=_area_stage(), engine=_FakeEngine(), donor=_raw_was()
    )
    result = transform(frame)
    household = result.table("household")
    # The stage writes its columns in the order it declares them, the kept
    # draw beside the main residence it is the draw of, as the graph writes
    # the stage's cells, so the legacy plan and the graph give one column
    # order (microcosm#931).
    declared = transform.output_columns()
    assert [column for column in household.columns if column in declared] == [
        column for column in declared if column in household.columns
    ]

    drawn = household[RANK_BASIS_COLUMN].to_numpy()
    resources = ahv.load_committed_area_home_values_resources()
    expected = ahv.localise_area_home_values(
        frame.table("household"),
        frame.weights_for("household").values,
        drawn,
        resources=resources,
    )
    assert expected.rewritten.all()
    # The London owner reads its cell; the Welsh owner, its band a
    # placeholder, its constituency.
    assert expected.source.tolist() == [1, 2]
    assert _bits(household["main_residence_value"]) == _bits(expected.value)
    # The point each owner read its knots at is kept beside the draw
    # (microcosm#1815).
    assert _bits(household[SLICE_POINT_COLUMN]) == _bits(expected.slice_point)
    evidence = transform.checkpoint_metadata()["evidence"]
    assert evidence["area_home_values"] == expected.evidence()
    assert sorted(evidence["area_home_values"]["sources_rewritten_by_region"]) == [
        "E12000007",
        "W92000004",
    ]
    for column in ahv.AREA_HOME_VALUES_EXEMPT_COLUMNS:
        assert evidence["support_clip"]["columns"][column]["exempt"] is True
    assert set(
        value for key, value in evidence["identities"].items() if "violation" in key
    ) == {0}

    def uprating_stage(*denominator: str) -> SourceStageSpec:
        operation = {"kind": "uprate_to_regional_reference"}
        if denominator:
            operation["denominator"] = denominator[0]
        return SourceStageSpec.from_mapping(
            {
                "stage": "regional_property_uprating",
                "survey": "test",
                "source": "test",
                "grain": "household",
                "artifacts": [],
                "operations": [operation],
                "outputs": [],
                "rewrites": ["main_residence_value", "property_wealth"],
            }
        )

    uprating = UKRegionalPropertyUpratingStageTransform(
        stage=uprating_stage(RANK_BASIS_COLUMN)
    )
    landed = uprating(result).table("household")["main_residence_value"].to_numpy()
    knot = ahv.read_home_values(
        household[SLICE_POINT_COLUMN].to_numpy(dtype=float),
        constituency_code=household["constituency_code"].to_numpy(dtype=object),
        msoa_code=household["msoa_code"].to_numpy(dtype=object),
        council_tax_band=household["council_tax_band"].to_numpy(dtype=object),
        band_available=ahv.home_value_band_available(household),
        tenure_type=household["tenure_type"].to_numpy(),
        value=drawn,
        knots=resources.knots,
        cells=resources.cells,
    ).value
    assert np.all(np.abs(landed - knot) <= np.spacing(knot))
    # Form F's two halves come together: an uprating that divides by the
    # main residence refuses the localised households (C-15).
    with pytest.raises(ValueError, match="denominator") as caught:
        UKRegionalPropertyUpratingStageTransform(stage=uprating_stage())(result)
    assert not any(
        character.isdigit()
        for character in str(caught.value).replace("microcosm#931", "")
    )


def test_the_graph_writes_the_packaged_stage_s_cells_in_its_declared_order() -> None:
    """The graph writes the packaged WAS stage's household cells in the order
    the stage declares its outputs, the kept draw beside the main residence,
    the order its transform writes them in: H2 parity holds the two to one
    column order (microcosm#931)."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.graph import _declared_stage_cells

    stage = load_country_spec("uk").sources.stage_map()[UK_WAS_WEALTH_STAGE_NAME]
    household = [
        cell.column
        for cell in _declared_stage_cells(stage)
        if cell.entity == "household"
    ]
    assert household == [column for column in stage.outputs if column in household]
    transform = UKWASWealthStageTransform(
        stage=stage, engine=_FakeEngine(), donor=_raw_was()
    )
    assert transform.output_columns() == tuple(stage.outputs)


def test_the_stage_hands_the_cap_the_rows_its_localiser_rewrote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Toy knots lift both localised homes far past the donor's largest: the
    transform hands the cap the rows the localiser rewrote, so the cap leaves
    the other property beside each lifted home its room (C-18)."""

    import json
    from importlib.resources import files

    import microcosm.build.uk_runtime.was_wealth as module
    from microcosm.build.uk_runtime import area_home_values as ahv

    committed = ahv.load_committed_area_home_values_resources()
    seats = sorted(committed.knots.quantiles)
    english = next(code for code in seats if code.startswith("E"))
    welsh = next(code for code in seats if code.startswith("W"))
    knots = {
        "schema_version": 1,
        "kind": "uk_high_value_home_value_knots",
        "grid": [0.0, 0.5, 1.0],
        "cap": 20_000_000.0,
        "basis_year": 2024,
        "inputs_sha256": "toy",
        "method": "toy",
        "levels": {
            "constituency": {
                code: {"quantiles": [4_000_000.0, 5_000_000.0, 6_000_000.0]}
                for code in (english, welsh)
            }
        },
    }
    from test_support.microcosm_build.uk_area_home_values import toy_cells_payload

    msoa, band, _ = _area_cells()
    cells = toy_cells_payload(
        {(msoa, band): [4_000_000.0, 5_000_000.0, 6_000_000.0]},
        grid=[0.0, 0.5, 1.0],
        cap=20_000_000.0,
    )
    toy = ahv.load_area_home_values_resources(
        cells=json.dumps(cells).encode(),
        knots=json.dumps(knots).encode(),
        regional_reference=files("microcosm.build.uk")
        .joinpath("regional_land_values.json")
        .read_bytes(),
    )
    monkeypatch.setattr(
        module, "load_committed_area_home_values_resources", lambda: toy
    )
    recorded: dict[str, object] = {}
    cap = module.cap_derived_totals_to_donor_range

    def recording_cap(draws, donor, **kwargs):
        capped, fired = cap(draws, donor, **kwargs)
        recorded.update(kwargs, capped=capped)
        return capped, fired

    monkeypatch.setattr(module, "cap_derived_totals_to_donor_range", recording_cap)
    donor = clean_was_household_table(_raw_was())
    largest_home = float(donor["main_residence_value"].max())
    room = float(donor["property_wealth"].max()) - largest_home
    other_property = [
        column
        for column in UK_WAS_DERIVED_TOTALS["property_wealth"]
        if column != "main_residence_value"
    ]

    transform = UKWASWealthStageTransform(
        stage=_area_stage(), engine=_FakeEngine(), donor=_raw_was()
    )
    household = transform(_area_frame()).table("household")

    assert (household["main_residence_value"] > largest_home).all()
    assert np.asarray(recorded["localised"], dtype=bool).tolist() == [True, True]
    left = recorded["capped"].loc[:, other_property].sum(axis=1).to_numpy()
    assert left == pytest.approx([room, room])


def _cloned_was_frame() -> object:
    """``_frame``'s two households, a third like the second (its own ids and
    source) and an SPI copy of the first (its own id in the support field,
    the first's true source), each in two clones, ids minted through the
    copy-id table. Households in id order: 1, 2 and 3 in clone 0, the same in
    clone 1, then the copy of 1 in clone 0 and in clone 1."""

    from microcosm.build.uk_runtime import copy_id_table

    frame = _frame()
    person = frame.table("person")
    benunit = frame.table("benunit")
    household = frame.table("household").copy()
    household["source_household_id"] = household["household_id"].to_numpy()
    third_household = household.iloc[[1]].copy()
    third_household["household_id"] = 3
    third_household["source_household_id"] = 3
    third_person = person.loc[person["person_household_id"] == 2].copy()
    third_person["person_id"] = third_person["person_id"] + 100
    third_person["person_household_id"] = 3
    third_person["person_benunit_id"] = 30
    third_benunit = benunit.loc[benunit["benunit_id"] == 20].copy()
    third_benunit["benunit_id"] = 30
    copy_household = household.iloc[[0]].copy()
    copy_person = person.loc[person["person_household_id"] == 1].copy()
    copy_benunit = benunit.loc[benunit["benunit_id"] == 10].copy()
    for table, column in (
        (copy_household, "household_id"),
        (copy_person, "person_id"),
        (copy_person, "person_household_id"),
        (copy_person, "person_benunit_id"),
        (copy_benunit, "benunit_id"),
    ):
        table[column] = copy_id_table.mint(
            table[column].to_numpy(np.int64), "spi_support_channel", 1
        )
    tables = {
        "household": pd.concat(
            [household, third_household, copy_household], ignore_index=True
        ),
        "person": pd.concat([person, third_person, copy_person], ignore_index=True),
        "benunit": pd.concat([benunit, third_benunit, copy_benunit], ignore_index=True),
    }
    ids = {
        "household": ("household_id",),
        "person": ("person_id", "person_household_id", "person_benunit_id"),
        "benunit": ("benunit_id",),
    }
    order = {
        "household": "household_id",
        "person": "person_id",
        "benunit": "benunit_id",
    }
    cloned = {}
    for entity, table in tables.items():
        copies = []
        for clone in (0, 1):
            copy = table.copy()
            if clone:
                for column in ids[entity]:
                    copy[column] = copy_id_table.mint(
                        copy[column].to_numpy(np.int64), "geographic_support", clone
                    )
            if entity == "household":
                copy["household_clone_index"] = np.int64(clone)
            copies.append(copy)
        cloned[entity] = (
            pd.concat(copies, ignore_index=True)
            .sort_values(order[entity], kind="stable")
            .reset_index(drop=True)
        )
    return uk_national_frame(
        person=cloned["person"],
        benunit=cloned["benunit"],
        household=cloned["household"],
        time_period="2023",
        household_weights=np.ones(8),
    )


def _transform_capped(monkeypatch: pytest.MonkeyPatch, pushed) -> dict:
    """The capped-row fields the stage records when the chain's draws push
    the ``pushed`` households' property past the donor's largest."""

    import microcosm.build.uk_runtime.was_wealth as module

    donor = clean_was_household_table(_raw_was())

    def fake_impute(*args, **kwargs):
        draws = donor.loc[[0] * 8, _DRAW_COLUMNS].reset_index(drop=True)
        draws.loc[np.asarray(pushed), "non_residential_property_value"] += 500.0
        return module.UKWASWealthImputationResult(draws=draws, fit_weight_records=())

    monkeypatch.setattr(module, "impute_was_wealth", fake_impute)
    transform = UKWASWealthStageTransform(
        stage=_stage(), engine=_FakeEngine(), donor=_raw_was()
    )
    transform(_cloned_was_frame())
    return transform.checkpoint_metadata()["evidence"]["identities"]


def test_the_cloned_frame_carries_the_lineage_the_stage_counts_by() -> None:
    household = _cloned_was_frame().table("household")

    assert household["household_clone_index"].tolist() == [0, 0, 0, 1, 1, 1, 0, 1]
    assert household["source_household_id"].tolist() == [1, 2, 3, 1, 2, 3, 1, 1]


def test_the_stage_bands_true_sources_not_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clone 0 caps households 1 and 2 and the copy of household 1: two true
    sources ("<3"), where counting rows would read three ("3-9", C-40)."""

    identities = _transform_capped(
        monkeypatch, [True, True, False, False, False, False, True, False]
    )

    assert identities["property_wealth_capped_rows"] == "<3"


def test_the_stage_bands_clone_zero_not_the_union(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clone 0 caps households 1 and 2 ("<3"); clone 1 also caps household 3,
    which the union over clones would add ("3-9", C-44)."""

    identities = _transform_capped(
        monkeypatch, [True, True, False, True, True, True, False, False]
    )

    assert identities["property_wealth_capped_rows"] == "<3"


def test_a_declared_stage_on_a_frame_without_areas_refuses_before_drawing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import microcosm.build.uk_runtime.was_wealth as module

    def never(*args, **kwargs):
        raise AssertionError("the chain ran")

    monkeypatch.setattr(module, "impute_was_wealth", never)
    transform = UKWASWealthStageTransform(
        stage=_area_stage(), engine=_FakeEngine(), donor=_raw_was()
    )
    with pytest.raises(ValueError, match="constituency_code"):
        transform(_frame())


def _parts_frame(capital_shift: float = 0.0) -> object:
    """The test frame with the engine's capital-income parts and HBAI
    equivalence scale. Household 1 holds interest, household 2 dividends and
    other investment income; each person's parts sum to their capital_income
    unless ``capital_shift`` moves the second person's."""

    frame = _frame()
    person = frame.table("person").copy()
    parts = {
        "savings_interest_income": [0.5, 2.0, 0.0, 0.0],
        "tax_free_savings_income": [0.5, 0.0, 0.0, 0.0],
        "dividend_income": [0.0, 0.0, 2.5, 0.0],
        "individual_savings_account_dividend_income": [0.0, 0.0, 1.0, 0.0],
        "other_investment_income": [0.0, 0.0, 0.5, 0.0],
    }
    for variable, values in parts.items():
        person[variable] = values
    person["capital_income"] = person["capital_income"] + [0.0, capital_shift, 0, 0]
    household = frame.table("household").copy()
    household[UK_WAS_DECILE_EQUIVALISATION_VARIABLE] = [1.5, 1.2]
    return uk_national_frame(
        person=person,
        benunit=frame.table("benunit"),
        household=household,
        time_period="2023",
        household_weights=frame.weights_for("household").values,
    )


def _deflation(interest: float = 4.0, other: float = 1.25) -> RecipientDeflation:
    return RecipientDeflation(
        plan="was_wealth",
        column="capital_income",
        total="capital_income",
        parts=(
            RecipientDeflationPart(
                name="interest",
                variables=("savings_interest_income", "tax_free_savings_income"),
                factor=interest,
                lineage={"basis": "engine_parameter"},
            ),
            RecipientDeflationPart(
                name="dividends_and_other",
                variables=(
                    "dividend_income",
                    "individual_savings_account_dividend_income",
                    "other_investment_income",
                ),
                factor=other,
                lineage={"basis": "engine_variable"},
            ),
        ),
    )


def test_the_recipients_capital_income_is_its_parts_each_taken_back() -> None:
    frame = _parts_frame()
    predictors, receipt = recipient_predictors_with_receipt(
        frame, _FakeEngine(), capital_income_deflation=_deflation()
    )
    # Household 1's interest of 3 comes back by 4, household 2's dividends and
    # other investment income of 4 by 1.25.
    assert predictors["capital_income"].tolist() == pytest.approx([0.75, 3.2])
    plain, none = recipient_predictors_with_receipt(frame, _FakeEngine())
    assert none is None
    assert plain["capital_income"].tolist() == [3.0, 4.0]
    pd.testing.assert_frame_equal(
        predictors.drop(columns="capital_income"),
        plain.drop(columns="capital_income"),
    )
    # The receipt records the parts and withholds what two households carry.
    assert set(receipt["parts"]) == {"interest", "dividends_and_other"}
    assert receipt["parts"]["interest"]["factor"] == 4.0
    assert receipt["all"] == {
        "implied_factor": "<3",
        "shares": {"interest": "<3", "dividends_and_other": "<3"},
        "support": "<3",
    }


def test_parts_that_miss_the_engines_capital_income_stop_the_stage() -> None:
    with pytest.raises(ValueError, match="is not the sum of"):
        recipient_predictors_with_receipt(
            _parts_frame(capital_shift=1.0),
            _FakeEngine(),
            capital_income_deflation=_deflation(),
        )


def _deflation_receipt(interest, dividends, *, sources=None, weights=None) -> dict:
    rows = len(interest)
    zeros = np.zeros(rows)
    return capital_income_deflation_receipt(
        _deflation(),
        {
            "savings_interest_income": np.asarray(interest, dtype=float),
            "tax_free_savings_income": zeros,
            "dividend_income": np.asarray(dividends, dtype=float),
            "individual_savings_account_dividend_income": zeros,
            "other_investment_income": zeros,
        },
        income=np.arange(rows, dtype=float),
        equivalisation=np.ones(rows),
        weights=np.ones(rows) if weights is None else np.asarray(weights, float),
        sources=np.arange(rows) if sources is None else np.asarray(sources),
    )


def test_the_capital_income_receipt_gives_the_factor_the_parts_come_to() -> None:
    # Six households live on interest of 4 and six on dividends of 1.25: on
    # round-8 terms each holds 1.
    receipt = _deflation_receipt([4.0] * 6 + [0.0] * 6, [0.0] * 6 + [1.25] * 6)
    assert receipt["all"]["implied_factor"] == pytest.approx(31.5 / 12.0)
    assert receipt["all"]["shares"] == pytest.approx(
        {"interest": 24.0 / 31.5, "dividends_and_other": 7.5 / 31.5}
    )
    assert receipt["all"]["support"] == "10-29"
    assert receipt["unit"] == "recipient household"
    # Twelve households over ten deciles leave one or two in each.
    deciles = receipt["by_income_decile"]
    assert set(deciles) == {str(decile) for decile in range(1, 11)}
    assert {cell["implied_factor"] for cell in deciles.values()} == {"<3"}


def test_the_capital_income_receipt_withholds_what_one_or_two_carry() -> None:
    # Ten households on interest and two on dividends: the factor and either
    # share would give the two households' dividends back.
    receipt = _deflation_receipt([4.0] * 10 + [0.0] * 2, [0.0] * 10 + [1.25] * 2)
    assert receipt["all"]["implied_factor"] == "<3"
    assert receipt["all"]["shares"] == {
        "interest": "<3",
        "dividends_and_other": "<3",
    }
    assert receipt["all"]["support"] == "10-29"
    # A household's clones count once, and a row of zero weight carries nothing.
    clones = _deflation_receipt(
        [4.0] * 6,
        [0.0] * 6,
        sources=[1, 1, 1, 2, 2, 3],
        weights=[1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    )
    assert clones["all"]["support"] == "<3"
    assert clones["all"]["implied_factor"] == "<3"
    # Without capital income there is no factor to give.
    empty = _deflation_receipt([0.0] * 4, [0.0] * 4)
    assert empty["all"] == {
        "implied_factor": None,
        "shares": {"interest": None, "dividends_and_other": None},
        "support": 0,
    }


def _capital_draws(capital) -> pd.DataFrame:
    """Draws whose financial capital is ``capital``, over the three columns."""

    capital = np.asarray(capital, dtype=float)
    return pd.DataFrame(
        {
            "savings": capital / 2.0,
            "cash_isa": capital / 4.0,
            "corporate_wealth": capital / 4.0,
        }
    )


_CAPITAL_FACTORS = {"savings": 2.0, "cash_isa": 2.0, "corporate_wealth": 2.0}


def test_the_threshold_receipt_counts_households_each_side_of_the_aging() -> None:
    # Ten households below the threshold either way, ten above it only as
    # drawn (half that without the aging) and ten above it both ways.
    receipt = capital_threshold_receipt(
        _capital_draws([50.0] * 10 + [150.0] * 10 + [300.0] * 10),
        factors=_CAPITAL_FACTORS,
        thresholds={"limit": ("gov.invented.limit", 100.0)},
        weights=np.full(30, 2.0),
        sources=np.arange(30),
    )
    assert receipt["withheld_for_a_small_group"] is False
    assert receipt["capital"] == ["savings", "cash_isa", "corporate_wealth"]
    assert receipt["thresholds"]["limit"] == {
        "parameter": "gov.invented.limit",
        "value": 100.0,
        "above": {"weighted": 40.0, "support": "10-29"},
        "above_without_aging": {"weighted": 20.0, "support": "10-29"},
        "crossing": {"weighted": 20.0, "support": "10-29"},
    }


def test_the_threshold_receipt_withholds_what_differences_could_give_back() -> None:
    # One household sits between two cut points, so the two thresholds'
    # counts would give it back by difference: every figure but an exact zero
    # is withheld.
    receipt = capital_threshold_receipt(
        _capital_draws([50.0] * 10 + [150.0] * 10 + [300.0] * 10 + [110.0]),
        factors=_CAPITAL_FACTORS,
        thresholds={
            "low": ("gov.invented.low", 100.0),
            "high": ("gov.invented.high", 120.0),
            "top": ("gov.invented.top", 1000.0),
        },
        weights=np.ones(31),
        sources=np.arange(31),
    )
    assert receipt["withheld_for_a_small_group"] is True
    weighted = {
        key: cell[key]["weighted"]
        for cell in receipt["thresholds"].values()
        for key in ("above", "above_without_aging", "crossing")
        if cell[key]["support"] != 0
    }
    assert set(weighted.values()) == {"<3"}
    assert receipt["thresholds"]["low"]["above"]["support"] == "10-29"
    assert receipt["thresholds"]["top"]["above"] == {"weighted": 0.0, "support": 0}
    # The clones of two households count as two.
    receipt = capital_threshold_receipt(
        _capital_draws([300.0] * 10 + [150.0] * 4),
        factors=_CAPITAL_FACTORS,
        thresholds={"limit": ("gov.invented.limit", 100.0)},
        weights=np.ones(14),
        sources=np.array([*range(10), 50, 50, 51, 51]),
    )
    cell = receipt["thresholds"]["limit"]
    assert cell["crossing"] == {"weighted": "<3", "support": "<3"}
    assert cell["above_without_aging"]["weighted"] == "<3"
    assert cell["above"] == {"weighted": "<3", "support": "10-29"}


def test_a_stage_without_a_plan_neither_deflates_nor_counts_thresholds() -> None:
    assert was_capital_income_deflation(_stage()) is None
    assert was_capital_threshold_inputs(_stage()) is None


def test_the_packaged_stage_deflates_the_engines_parts_and_reads_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import microcosm.build.uk_runtime.was_wealth as module

    indices = install_invented_engine_indices(monkeypatch)
    stage = load_country_spec("uk").sources.stage_map()["was_wealth"]
    deflation = was_capital_income_deflation(stage)
    assert deflation is not None
    assert sorted(deflation.variables) == sorted(UK_WAS_CAPITAL_INCOME_PARTS)
    inputs = was_capital_threshold_inputs(stage)
    assert inputs is not None
    factors, thresholds = inputs
    assert set(factors) == {"savings", "cash_isa", "corporate_wealth"}
    assert set(thresholds) == set(UK_WAS_CAPITAL_THRESHOLDS)
    for name, path in UK_WAS_CAPITAL_THRESHOLDS.items():
        assert thresholds[name][0] == path
        assert thresholds[name][1] == pytest.approx(indices.read(path, 2024))
    # A plan that deflates other parts than the stage reads is refused.
    drifted = RecipientDeflation(
        plan="was_wealth",
        column="capital_income",
        total="capital_income",
        parts=_deflation().parts[:1],
    )
    monkeypatch.setattr(module, "resolve_recipient_deflation", lambda plan: drifted)
    with pytest.raises(ValueError, match="reads capital_income as"):
        was_capital_income_deflation(stage)


def test_a_planned_stage_deflates_its_recipients_and_writes_both_receipts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import microcosm.build.uk_runtime.was_wealth as module

    install_invented_engine_indices(monkeypatch)
    seen: dict[str, pd.DataFrame] = {}

    def fake_impute(donor, predictors, *args, **kwargs):
        seen["predictors"] = predictors.copy()
        return module.UKWASWealthImputationResult(
            draws=donor.loc[:, _DRAW_COLUMNS].reset_index(drop=True),
            fit_weight_records=(),
        )

    monkeypatch.setattr(module, "impute_was_wealth", fake_impute)
    stage = SourceStageSpec.from_mapping(
        {
            "stage": "was_wealth",
            "survey": "test",
            "source": "test",
            "grain": "household",
            "artifacts": [],
            "operations": [
                {
                    "kind": "age_donor_columns",
                    "spec": "donor_aging.json",
                    "plan": "was_wealth",
                },
                _materialize_operation(),
                _chain_operation(),
            ],
            "outputs": list(UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS),
            "nonnegative_outputs": [
                name
                for name in UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS
                if name != "net_financial_wealth"
            ],
        }
    )
    transform = UKWASWealthStageTransform(
        stage=stage, engine=_FakeEngine(), donor=_raw_was()
    )
    transform(_parts_frame())
    deflation = resolve_recipient_deflation(
        "was_wealth", indices=invented_engine_indices()
    )
    factor = {part.name: part.factor for part in deflation.parts}
    assert seen["predictors"]["capital_income"].tolist() == pytest.approx(
        [3.0 / factor["interest"], 4.0 / factor["dividends_and_other"]]
    )
    evidence = transform.checkpoint_metadata()["evidence"]
    assert evidence["donor_aging"] is not None
    assert evidence["capital_income_deflation"]["all"]["support"] == "<3"
    thresholds = evidence["capital_thresholds"]
    assert set(thresholds["thresholds"]) == set(UK_WAS_CAPITAL_THRESHOLDS)
    assert thresholds["unit"] == "recipient household"


# --- the stage shares the columns it leaves unchanged ------------------------


def _sharing_frame():
    return with_receipts(with_platform_independent_floats(_frame()))


def _impute_wealth(frame):
    return UKWASWealthStageTransform(
        stage=_stage(), engine=_FakeEngine(), donor=_raw_was()
    )(frame)


#: The stage, which adds its columns to the person and household tables and
#: passes the benefit unit table on. It fits a chain of quantile forests, so
#: its digest is recorded per machine.
_SHARING_STEPS = {
    "was_wealth.UKWASWealthStageTransform.__call__": SharingStep(
        run=_impute_wealth,
        source=_sharing_frame,
        digest=on_this_machine(
            "b62fc2b389734f6688d4ced237011e19e70264085d87248308a2789681dbccd4"
        ),
    ),
}


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_shares_the_columns_it_leaves_unchanged(step_name) -> None:
    check_result_shares_unchanged_columns(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_leaves_its_input_unchanged_and_carries_its_receipts(step_name) -> None:
    check_input_unchanged_and_receipts_carried(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_adds_columns_to_a_table_of_many_blocks_without_a_warning(
    step_name,
) -> None:
    check_no_fragmentation_warning(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_has_the_recorded_contents(step_name) -> None:
    check_recorded_contents(step_name, _SHARING_STEPS[step_name])
