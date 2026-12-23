"""Engine-free tests for the WAS Lifetime ISA stage (microcosm#1003)."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime import donor_aging as uk_donor_aging
from microcosm.build.uk_runtime.hmrc_isa_statistics import (
    HMRCISAStatisticsError,
    load_hmrc_isa_statistics,
)
from microcosm.build.uk_runtime.household_income import (
    UK_HBAI_NET_INCOME_PREDICTOR,
    UK_HBAI_NET_INCOME_VARIABLE,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_national_frame,
    uk_time_period,
)
from microcosm.build.uk_runtime.stage_health import uk_stage_health_gate
from microcosm.build.uk_runtime.was_lisa import (
    BALANCE_COLUMN,
    HOUSEHOLD_BALANCE_COLUMN,
    HOUSEHOLD_PREDICTORS,
    OWNERSHIP_COLUMN,
    PERSON_ENGINE_PREDICTORS,
    RULE_IMPOSSIBLE_HOLDER,
    UK_WAS_LISA_ENGINE_PREDICTORS,
    UK_WAS_LISA_MASS_CONSERVATION_REASON,
    UK_WAS_LISA_OUTPUT_COLUMNS,
    UK_WAS_LISA_STAGE_NAME,
    UK_WAS_LISA_SUPPORT_CLIP_COLUMNS,
    BalanceModelSpec,
    OwnershipModelSpec,
    UKWASLISAStageTransform,
    WASLISAColumns,
    WASLISAError,
    age_was_lisa_donor,
    cap_lifetime_isa_to_financial_wealth,
    clean_was_lisa_donor,
    fit_ownership_model,
    impute_lifetime_isa_balance,
    impute_lifetime_isa_ownership,
    recipient_predictors,
)
from microcosm.build.uk_runtime.was_wealth import (
    UK_WAS_ENGINE_PREDICTOR_ENTITIES,
    UK_WAS_ENGINE_PREDICTORS,
)
from microcosm.build.uk_runtime.was_wealth import (
    recipient_predictors as was_household_predictors,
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
    step_engine_indices,
)
from test_support.microcosm_build.uk_isa_statistics import (
    ISA_FACTS_VERIFY_OPERATION,
    LISA_ANCHOR_OPERATION,
    synthetic_isa_statistics_payload,
)
from test_support.paths import paths_for
from tools.graph_uk_spine_fixture import _was_donor, _was_person_donor

_PATHS = paths_for("microcosm-build")

#: The declared operation parameters (the committed manifest carries these).
CLEAN = {
    "household_key": "CASER8",
    "person_columns": {
        "person_number": "PersonR8",
        "is_dependent_child": "IsDepR8",
        "age_band": "DVAge17R8",
        "sex": "SexR8",
        "employment_income": "DVGIEmpR8",
        "holds_lifetime_isa": "fisa_binary3r8_i",
        "holding_imputed": "fisa_binary3r8_iflag",
        "reported_value": "FLISAVR8",
        "value_imputed": "flisavr8_iflag",
        "reported_band": "FLISABR8",
        "band_imputed": "flisabr8_iflag",
        "lifetime_isa_balance": "DVFLISAvR8",
    },
    "household_aggregate": "DVFLISAVR8_aggr",
    "aggregate_tolerance_gbp": 1.0,
    "non_dependent_code": 2,
    "female_code": 2,
    "age_band_edges": list(range(0, 85, 5)),
    "sentinel_codes": [-9, -8, -7, -6],
    "sentinel_recode_columns": ["employment_income"],
    "household_predictors": [
        "hbai_household_net_income",
        "num_adults",
        "num_children",
        "gross_financial_wealth",
        "savings",
        "cash_isa",
        "stocks_and_shares_isa",
    ],
    "credibility_rule": {
        "maximum_holder_age_band_lower": 45,
        "balance_ceiling_gbp": 40000,
    },
}
OWNERSHIP = {
    "output": "has_lifetime_isa",
    "seed": 0,
    "salt": "was_lisa:has_lifetime_isa",
    "model": "weighted_ridge_logistic",
    "penalty_c": 1.0,
    "solver": "lbfgs",
    "max_iter": 5000,
    "standardise": "donor_unweighted_mean_sd",
    "age_group_lower_bounds": [0, 25, 35, 45, 55],
    "log1p_predictors": [
        "employment_income",
        "hbai_household_net_income",
        "gross_financial_wealth",
        "cash_isa",
        "stocks_and_shares_isa",
        "savings",
    ],
    "indicator_predictors": ["is_private_renter", "is_female"],
    "count_predictors": ["num_children"],
    "population": {"minimum_age": 18},
}
BALANCE = {
    "output": "lifetime_isa_balance",
    "seed": 0,
    "salt": "was_lisa:lifetime_isa_balance",
    "model": "regime_gated_qrf",
    "n_estimators": 4,
    "training_rows": "credible_holders",
    "expected_regime": "positive_only",
    "predictors": [
        "age_band",
        "is_female",
        "employment_income",
        "hbai_household_net_income",
        "gross_financial_wealth",
        "savings",
        "cash_isa",
        "stocks_and_shares_isa",
        "is_private_renter",
        "num_children",
    ],
}
CAP = {
    "column": "lifetime_isa_balance",
    "cap_column": "gross_financial_wealth",
    "method": "pro_rata_within_household",
    "ownership_output": "has_lifetime_isa",
}


@pytest.fixture(autouse=True)
def _invented_engine_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    """The packaged stage ages its donor on the engine's indices; these tests
    read invented ones, as engine-free CI has no engine."""

    install_invented_engine_indices(monkeypatch)


class _FakeEngine:
    """Returns engine variables at their native entity, like the real adapter."""

    country = "uk"

    def variable_metadata(self, name):
        return SimpleNamespace(entity=UK_WAS_ENGINE_PREDICTOR_ENTITIES[name])

    def materialize(self, frame, variables, period):
        assert period == uk_time_period(frame)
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
            "stage": UK_WAS_LISA_STAGE_NAME,
            "survey": "test",
            "source": "test",
            "grain": "person",
            "artifacts": [],
            "operations": [
                {"kind": "clean_was_lisa_donor", **CLEAN},
                {"kind": "impute_lifetime_isa_ownership", **OWNERSHIP},
                {"kind": "impute_lifetime_isa_balance", **BALANCE},
                {"kind": "cap_lifetime_isa_to_financial_wealth", **CAP},
            ],
            "outputs": list(UK_WAS_LISA_OUTPUT_COLUMNS),
            "nonnegative_outputs": [BALANCE_COLUMN, HOUSEHOLD_BALANCE_COLUMN],
        }
    )


def _committed_stage(n_estimators: int = 4) -> SourceStageSpec:
    """The packaged ``was_lisa`` declaration, with a small balance forest."""

    spec = load_country_spec("uk")
    assert spec.sources is not None
    committed = spec.sources.stage_map()[UK_WAS_LISA_STAGE_NAME]
    operations = [
        {
            "kind": operation.kind,
            **dict(operation.parameters),
            **(
                {"n_estimators": n_estimators}
                if operation.kind == "impute_lifetime_isa_balance"
                else {}
            ),
        }
        for operation in committed.operations
    ]
    return SourceStageSpec.from_mapping(
        {
            "stage": committed.stage,
            "survey": committed.survey,
            "source": committed.source,
            "grain": committed.grain,
            "artifacts": [dict(artifact) for artifact in committed.artifacts],
            "operations": operations,
            "outputs": list(committed.outputs),
            "nonnegative_outputs": list(committed.nonnegative_outputs),
        }
    )


def _columns() -> WASLISAColumns:
    return WASLISAColumns.from_parameters(CLEAN)


def _donor():
    return clean_was_lisa_donor(_was_person_donor(), _was_donor(), columns=_columns())


def _recipient_frame(households: int = 64, time_period: str = "2024"):
    """FRS-like recipients in the synthetic donor's ranges (the fixture's scale)."""

    persons: list[dict[str, object]] = []
    benunits: list[dict[str, object]] = []
    homes: list[dict[str, object]] = []
    person_id = 1
    tenures = [
        "RENT_PRIVATELY",
        "OWNED_WITH_MORTGAGE",
        "OWNED_OUTRIGHT",
        "RENT_FROM_HA",
    ]
    for household in range(1, households + 1):
        adults = 1 + household % 2
        children = household % 3
        benunit = household * 10
        for index in range(adults + children):
            adult = index < adults
            persons.append(
                {
                    "person_id": person_id,
                    "person_benunit_id": benunit,
                    "person_household_id": household,
                    "age": (18 + (household * 7 + index * 11) % 60)
                    if adult
                    else (3 + household % 14),
                    "gender": "FEMALE" if (household + index) % 2 else "MALE",
                    "employment_income": 15_000.0 + 1_000.0 * ((household + index) % 40)
                    if adult
                    else 0.0,
                    "self_employment_income": 0.0,
                    "private_pension_income": 0.0,
                    "capital_income": 0.0,
                    "property_income": 0.0,
                    "is_uc_claimant": adult,
                }
            )
            person_id += 1
        benunits.append(
            {"benunit_id": benunit, "num_adults": adults, "num_children": children}
        )
        wealth = 30.0 + household % 64
        if household == 2:
            wealth = 0.0
        if household == 3:
            wealth = 5.0
        homes.append(
            {
                "household_id": household,
                "household_weight": 1.0 + household % 5,
                "region": "LONDON" if household % 2 else "WALES",
                "num_bedrooms": 1 + household % 4,
                "council_tax": 1_000.0 + 10.0 * household,
                "council_tax_rebate": 0.0,
                # The paid bill council_tax_localise keeps, which the WAS
                # predictors read (microcosm#931).
                "council_tax_frs_bill": 1_000.0 + 10.0 * household,
                UK_HBAI_NET_INCOME_VARIABLE: 20_000.0 + 1_000.0 * (household % 60),
                # The engine's other net income, which the stage never reads.
                "household_net_income": 1_000_000.0 + household,
                "is_renting": bool(household % 4 == 0),
                "tenure_type": tenures[household % 4],
                "gross_financial_wealth": wealth,
                "savings": 500.0 + 20.0 * (household % 60),
                "cash_isa": 7.0 + household % 60,
                "stocks_and_shares_isa": 5.0 + household % 60,
            }
        )
    return uk_national_frame(
        person=pd.DataFrame(persons),
        benunit=pd.DataFrame(benunits),
        household=pd.DataFrame(homes),
        time_period=time_period,
    )


# --------------------------------------------------------------------------
# Donor cleaning
# --------------------------------------------------------------------------


def test_clean_joins_persons_to_households_and_applies_the_credibility_rule() -> None:
    donor = _donor()
    receipt = donor.receipt

    assert receipt["persons_read"] == 190
    assert receipt["donor_adults"] == 127
    assert receipt["dependent_children_excluded"] == 63
    assert receipt["holders_released"] == 15
    # The household-6 holder is recorded in the 60-64 band: no LISA holder can
    # be that old, so the rule recodes them to a non-holder.
    assert receipt["holders_after_rule"] == 14
    assert receipt["credible_holders_in_balance_fit"] == 14
    assert receipt["credibility_rule"]["holders_recoded_for_age"] == 1
    assert receipt["aggregate_check"]["max_abs_difference_gbp"] == 0.0
    assert receipt["sentinel_recodes"] == {"employment_income": 1}
    assert receipt["released_flag_value_disagreements"] == 0
    classes = {k: v["persons"] for k, v in receipt["response_classes"].items()}
    assert classes[RULE_IMPOSSIBLE_HOLDER] == 1
    assert classes["holder_banded_value"] == 1
    assert classes["imputed_holder"] == 1
    assert classes["observed_holder_exact_value"] == 12
    assert classes["imputed_non_holder"] > 0
    assert sum(classes.values()) == receipt["donor_adults"]
    recoded = donor.person.loc[donor.person["household_key"] == 6].iloc[0]
    assert recoded["holds"] == 0
    assert recoded[BALANCE_COLUMN] == 0.0
    assert recoded["lisa_response_class"] == RULE_IMPOSSIBLE_HOLDER
    # A missing answer never becomes a zero: holders keep their released value.
    holders = donor.person["holds"] == 1
    assert (donor.person.loc[holders, BALANCE_COLUMN] > 0).all()
    assert (donor.person.loc[~holders, BALANCE_COLUMN] == 0).all()


def test_clean_keeps_holders_above_the_ceiling_as_owners_outside_the_balance_fit() -> (
    None
):
    person = _was_person_donor()
    household = _was_donor()
    row = person.index[(person["CASER8"] == 1) & (person["PersonR8"] == 1)][0]
    person.loc[row, "DVFLISAvR8"] = 60_000.0
    household.loc[household["CASER8"] == 1, "DVFLISAVR8_aggr"] = 60_000.0

    donor = clean_was_lisa_donor(person, household, columns=_columns())

    above = donor.person.loc[donor.person["household_key"] == 1].iloc[0]
    assert above["holds"] == 1
    assert np.isnan(above[BALANCE_COLUMN])
    assert donor.receipt["credibility_rule"]["holders_above_ceiling"] == 1
    assert donor.receipt["credible_holders_in_balance_fit"] == 13


def test_clean_refuses_a_person_total_that_misses_the_household_aggregate() -> None:
    household = _was_donor()
    household.loc[0, "DVFLISAVR8_aggr"] += 50.0

    with pytest.raises(WASLISAError, match="does not sum to the household"):
        clean_was_lisa_donor(_was_person_donor(), household, columns=_columns())


def test_clean_refuses_persons_without_a_household() -> None:
    person = _was_person_donor()
    person.loc[0, "CASER8"] = 9_999.0

    with pytest.raises(WASLISAError, match="have no household row"):
        clean_was_lisa_donor(person, _was_donor(), columns=_columns())


def test_clean_refuses_a_missing_released_value_instead_of_reading_a_zero() -> None:
    person = _was_person_donor()
    adult = person.index[person["IsDepR8"] == 2][3]
    person.loc[adult, "DVFLISAvR8"] = np.nan

    with pytest.raises(WASLISAError, match="never read as a zero balance"):
        clean_was_lisa_donor(person, _was_donor(), columns=_columns())


def test_clean_refuses_a_repeated_person() -> None:
    person = pd.concat([_was_person_donor(), _was_person_donor().iloc[:1]])

    with pytest.raises(WASLISAError, match=r"repeats a \(case, person\) pair"):
        clean_was_lisa_donor(person, _was_donor(), columns=_columns())


def test_clean_refuses_an_undeclared_column() -> None:
    person = _was_person_donor().drop(columns=["FLISABR8"])

    with pytest.raises(WASLISAError, match="FLISABR8"):
        clean_was_lisa_donor(person, _was_donor(), columns=_columns())


def test_declaration_drift_is_refused() -> None:
    # The engine's household_net_income in place of the HBAI income.
    with pytest.raises(WASLISAError, match="household_predictors drifted"):
        WASLISAColumns.from_parameters(
            {
                **CLEAN,
                "household_predictors": [
                    "household_net_income",
                    *CLEAN["household_predictors"][1:],
                ],
            }
        )
    with pytest.raises(WASLISAError, match="weighted_ridge_logistic"):
        OwnershipModelSpec.from_parameters(
            {**OWNERSHIP, "model": "hist_gradient_boosting"}
        )
    with pytest.raises(WASLISAError, match="credible holders"):
        BalanceModelSpec.from_parameters({**BALANCE, "training_rows": "all_adults"})
    donor = _donor()
    recipient = recipient_predictors(
        _recipient_frame(), _FakeEngine(), age_band_edges=CLEAN["age_band_edges"]
    )
    with pytest.raises(WASLISAError, match="regime"):
        impute_lifetime_isa_balance(
            donor.person,
            recipient,
            holds=np.zeros(len(recipient), dtype=bool),
            spec=BalanceModelSpec.from_parameters(
                {**BALANCE, "expected_regime": "zero_inflated_positive"}
            ),
        )


# --------------------------------------------------------------------------
# Ownership
# --------------------------------------------------------------------------


def test_ownership_logistic_reproduces_the_weighted_donor_share() -> None:
    donor = _donor()
    spec = OwnershipModelSpec.from_parameters(OWNERSHIP)

    _, receipt = fit_ownership_model(donor.person, spec)

    # The unpenalised intercept's score equation: the model's weighted mean
    # probability on the donor is the donor's weighted ownership share.
    assert receipt["donor_weighted_mean_probability"] == pytest.approx(
        receipt["donor_weighted_ownership_share"], rel=1e-3
    )
    assert list(receipt["coefficients"]) == list(spec.feature_names())
    assert receipt["iterations"] < spec.max_iter
    assert receipt["donor_holders"] == 14


def test_ownership_draw_is_keyed_on_person_id_and_skips_minors() -> None:
    donor = _donor()
    spec = OwnershipModelSpec.from_parameters(OWNERSHIP)
    recipient = recipient_predictors(
        _recipient_frame(), _FakeEngine(), age_band_edges=CLEAN["age_band_edges"]
    )
    shuffled = recipient.sample(frac=1.0, random_state=3)

    forward = impute_lifetime_isa_ownership(donor.person, recipient, spec=spec)
    backward = impute_lifetime_isa_ownership(donor.person, shuffled, spec=spec)

    by_id = pd.Series(backward.holds, index=shuffled["person_id"].to_numpy())
    assert np.array_equal(
        forward.holds, by_id.reindex(recipient["person_id"].to_numpy()).to_numpy()
    )
    minors = recipient["age"].to_numpy() < 18
    assert minors.any()
    assert not forward.holds[minors].any()
    assert (forward.probability[minors] == 0.0).all()
    assert forward.holds.any()


# --------------------------------------------------------------------------
# Balance
# --------------------------------------------------------------------------


def test_balance_is_positive_exactly_for_owners_and_inside_credible_support() -> None:
    donor = _donor()
    recipient = recipient_predictors(
        _recipient_frame(), _FakeEngine(), age_band_edges=CLEAN["age_band_edges"]
    )
    holds = impute_lifetime_isa_ownership(
        donor.person, recipient, spec=OwnershipModelSpec.from_parameters(OWNERSHIP)
    ).holds
    spec = BalanceModelSpec.from_parameters(BALANCE)

    drawn = impute_lifetime_isa_balance(donor.person, recipient, holds=holds, spec=spec)

    assert np.array_equal(drawn.balance > 0, holds)
    credible = donor.person.loc[donor.person["holds"] == 1, BALANCE_COLUMN].dropna()
    assert drawn.balance[holds].min() >= credible.min()
    assert drawn.balance[holds].max() <= credible.max()
    assert drawn.receipt["regime"] == "positive_only"
    assert drawn.receipt["training_rows"] == 14

    shuffled = recipient.sample(frac=1.0, random_state=5)
    order = shuffled.index
    again = impute_lifetime_isa_balance(
        donor.person,
        shuffled,
        holds=pd.Series(holds, index=recipient.index).reindex(order).to_numpy(),
        spec=spec,
    )
    by_id = pd.Series(again.balance, index=shuffled["person_id"].to_numpy())
    assert np.array_equal(
        drawn.balance, by_id.reindex(recipient["person_id"].to_numpy()).to_numpy()
    )


# --------------------------------------------------------------------------
# Coherence cap
# --------------------------------------------------------------------------


def test_cap_scales_a_household_over_its_financial_wealth_pro_rata() -> None:
    capped, receipt = cap_lifetime_isa_to_financial_wealth(
        person_household_ids=np.asarray([1, 1, 2, 3, 3]),
        balances=np.asarray([60.0, 60.0, 10.0, 10.0, 0.0]),
        household_ids=np.asarray([1, 2, 3]),
        household_financial_wealth=np.asarray([100.0, 0.0, 1_000.0]),
        household_weights=np.asarray([2.0, 1.0, 1.0]),
    )

    assert capped.tolist() == [50.0, 50.0, 0.0, 10.0, 0.0]
    assert receipt["households_over_financial_wealth"] == 2
    assert receipt["households_over_with_zero_financial_wealth"] == 1
    assert receipt["persons_scaled"] == 2
    assert receipt["owners_cleared"] == 1
    assert receipt["gbp_removed_unweighted"] == pytest.approx(30.0)
    assert receipt["gbp_removed_weighted"] == pytest.approx(2 * 20.0 + 10.0)


# --------------------------------------------------------------------------
# Stage transform
# --------------------------------------------------------------------------


def test_the_donor_ages_after_its_credibility_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every money column of the cleaned donor moves by its declared index,
    a holder above the ceiling keeps no balance, and the credible holders'
    balance receipt is taken again on the aged balances."""

    monkeypatch.setattr(
        uk_donor_aging, "engine_indices", lambda: step_engine_indices(1.5)
    )
    donor = _donor()
    aged = age_was_lisa_donor(donor, _committed_stage())

    before, after = donor.person, aged.person
    for column in (
        BALANCE_COLUMN,
        "gross_financial_wealth",
        "savings",
        "employment_income",
        UK_HBAI_NET_INCOME_PREDICTOR,
    ):
        np.testing.assert_allclose(after[column], before[column] * 1.5)
    np.testing.assert_array_equal(
        after[BALANCE_COLUMN].isna(), before[BALANCE_COLUMN].isna()
    )
    for column in ("holds", "age_floor", "num_adults", "weight"):
        pd.testing.assert_series_equal(after[column], before[column])
    receipt = aged.receipt
    assert receipt["donor_aging"]["plan"] == "uk:was_lisa"
    for name, value in donor.receipt["credible_holder_balance_quantiles"].items():
        assert receipt["credible_holder_balance_quantiles"][name] == pytest.approx(
            1.5 * value
        )
    assert receipt["credible_holder_weighted_mean_balance"] == pytest.approx(
        1.5 * donor.receipt["credible_holder_weighted_mean_balance"]
    )
    # The cleaned donor is left as it was.
    assert receipt is not donor.receipt
    assert "donor_aging" not in donor.receipt


def _statistics(lifetime_accounts: float = 0.0):
    """Synthetic ISA facts whose 2024-25 Lifetime ISA accounts are as given.

    The synthetic payload carries 1,100 Lifetime ISA accounts at scale 1; a
    target of zero leaves the drawn holders as they are.
    """

    return load_hmrc_isa_statistics(
        payload=synthetic_isa_statistics_payload(
            scale=max(lifetime_accounts, 1e-9) / 1_100.0
        ),
        verify_feed_identity=False,
    )


def _transform() -> UKWASLISAStageTransform:
    return UKWASLISAStageTransform(
        stage=_committed_stage(),
        engine=_FakeEngine(),
        donor_household=_was_donor(),
        donor_person=_was_person_donor(),
        statistics=_statistics(),
    )


def test_the_support_clip_receipt_gives_the_frames_clone_count() -> None:
    """Every geographic clone's balances are clipped, so the clip receipt
    gives the frame's clone count from two clones up, and the support-clip
    check allows that multiple of its row allowances (microcosm#931)."""

    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    def clip(frame) -> dict:
        transform = _transform()
        transform(frame)
        return transform.checkpoint_metadata()["evidence"]["support_clip"]

    one = clip(_recipient_frame())
    assert set(one) == {"columns"}
    cloned = clip(clone_first_frame(_recipient_frame(), 3))
    assert cloned["clone_count"] == 3
    assert (
        cloned["columns"][BALANCE_COLUMN]["rows_considered"]
        == 3 * one["columns"][BALANCE_COLUMN]["rows_considered"]
    )
    allowances = {
        "columns": [BALANCE_COLUMN],
        "max_clipped_low_rows_by_column": {BALANCE_COLUMN: 0},
        "max_clipped_high_rows_by_column": {BALANCE_COLUMN: 0},
    }
    gate = uk_stage_health_gate(
        evidence={"stage": UK_WAS_LISA_STAGE_NAME, "support_clip": cloned},
        stage=UK_WAS_LISA_STAGE_NAME,
        check="support_clip",
        parameters=allowances,
    )
    assert gate.passed, gate.failures
    assert gate.details["clone_count"] == 3


def test_stage_writes_the_declared_outputs_with_receipts() -> None:
    frame = _recipient_frame()
    transform = _transform()

    result = transform(frame)

    person = result.table("person")
    household = result.table("household")
    assert list(person.columns[-2:]) == [OWNERSHIP_COLUMN, BALANCE_COLUMN]
    assert person[OWNERSHIP_COLUMN].dtype == bool
    assert np.array_equal(
        person[OWNERSHIP_COLUMN].to_numpy(), person[BALANCE_COLUMN].to_numpy() > 0
    )
    assert not person.loc[person["age"] < 18, OWNERSHIP_COLUMN].any()
    totals = person.groupby("person_household_id")[BALANCE_COLUMN].sum()
    np.testing.assert_allclose(
        household[HOUSEHOLD_BALANCE_COLUMN].to_numpy(),
        totals.reindex(household["household_id"]).fillna(0.0).to_numpy(),
    )
    assert (
        household[HOUSEHOLD_BALANCE_COLUMN].to_numpy()
        <= household["gross_financial_wealth"].to_numpy() + 1e-9
    ).all()
    assert person[OWNERSHIP_COLUMN].any()
    receipt = result.mass_log[-1]
    assert receipt.reason == UK_WAS_LISA_MASS_CONSERVATION_REASON
    assert receipt.entity == "household"
    assert receipt.old_total == receipt.new_total > 0
    assert receipt.declared_factor == 1.0
    np.testing.assert_array_equal(
        result.weights_for("household").values, frame.weights_for("household").values
    )

    evidence = transform.checkpoint_metadata()["evidence"]
    assert evidence["stage"] == UK_WAS_LISA_STAGE_NAME
    assert set(evidence) == {
        "stage",
        "support_clip",
        "donor",
        "ownership_model",
        "balance_model",
        "realised",
        "financial_wealth_coherence",
        "population",
        "anchored_holders_after_cap",
    }
    # A zero target leaves the drawn holders as they are (microcosm#1415).
    assert evidence["ownership_model"]["anchor"]["logit_shift"] == 0.0
    assert evidence["support_clip"]["columns"][BALANCE_COLUMN]["clipped_high_rows"] == 0
    assert (
        evidence["financial_wealth_coherence"]["households_over_financial_wealth"] >= 0
    )
    gate = uk_stage_health_gate(
        evidence=evidence,
        stage=UK_WAS_LISA_STAGE_NAME,
        check="support_clip",
        parameters={
            "columns": [BALANCE_COLUMN],
            "max_clipped_low_rows_by_column": {BALANCE_COLUMN: 0},
            "max_clipped_high_rows_by_column": {BALANCE_COLUMN: 0},
        },
    )
    assert gate.passed, gate.failures
    assert [record.fit_name for record in transform.fit_weight_records] == [
        "uk_was_round_8_lifetime_isa:has_lifetime_isa",
        "uk_was_round_8_lifetime_isa:lifetime_isa_balance",
    ]
    assert {record.weight_kind for record in transform.fit_weight_records} == {
        "explicit"
    }


def _counted_holders(frame) -> float:
    person = frame.table("person")
    weights = (
        pd.Series(
            np.asarray(frame.weights_for("household").values, dtype=float),
            index=frame.table("household")["household_id"].to_numpy(),
        )
        .reindex(person["person_household_id"].to_numpy())
        .to_numpy(dtype=float)
    )
    ages = person["age"].to_numpy(dtype=float)
    counted = person[OWNERSHIP_COLUMN].to_numpy(bool) & (ages >= 18) & (ages <= 47)
    return float(weights[counted].sum())


def test_the_declared_anchor_adds_holders_up_to_hmrc_payers() -> None:
    frame = _recipient_frame(households=400)
    drawn = _transform()(frame)
    before = _counted_holders(drawn)
    target = 1.5 * before
    statistics = _statistics(target)
    transform = UKWASLISAStageTransform(
        stage=_committed_stage(),
        engine=_FakeEngine(),
        donor_household=_was_donor(),
        donor_person=_was_person_donor(),
        statistics=statistics,
    )

    result = transform(frame)

    person = result.table("person")
    anchored = person[OWNERSHIP_COLUMN].to_numpy(bool)
    assert not (
        drawn.table("person")[OWNERSHIP_COLUMN].to_numpy(bool) & ~anchored
    ).any()
    np.testing.assert_array_equal(anchored, person[BALANCE_COLUMN].to_numpy() > 0)
    evidence = transform.checkpoint_metadata()["evidence"]
    achieved = evidence["anchored_holders_after_cap"]
    assert achieved == pytest.approx(_counted_holders(result))
    anchor = evidence["ownership_model"]["anchor"]
    assert anchor["target_holders"] == pytest.approx(target)
    # The cap clears holders exactly where the anchor predicted it would.
    assert achieved == pytest.approx(anchor["holders_after"])
    assert target <= achieved <= target + 5.0
    assert anchor["logit_shift"] > 0
    assert anchor["removed_holders"] == 0
    gate = uk_stage_health_gate(
        evidence=evidence,
        stage=UK_WAS_LISA_STAGE_NAME,
        check="was_lisa_anchor",
        parameters={"maximum_relative_deviation": 5.0 / target},
    )
    assert gate.passed, gate.failures


def test_the_anchor_maps_hmrc_facts_to_the_build_year_only() -> None:
    transform = UKWASLISAStageTransform(
        stage=_committed_stage(),
        engine=_FakeEngine(),
        donor_household=_was_donor(),
        donor_person=_was_person_donor(),
        statistics=_statistics(),
    )

    with pytest.raises(HMRCISAStatisticsError, match="build period 2024"):
        transform(_recipient_frame(time_period="2023"))


def test_stage_is_deterministic() -> None:
    first = _transform()(_recipient_frame()).table("person")
    second = _transform()(_recipient_frame()).table("person")

    pd.testing.assert_series_equal(first[BALANCE_COLUMN], second[BALANCE_COLUMN])
    pd.testing.assert_series_equal(first[OWNERSHIP_COLUMN], second[OWNERSHIP_COLUMN])


def test_stage_requires_its_tabs() -> None:
    transform = UKWASLISAStageTransform(stage=_stage(), engine=_FakeEngine())

    with pytest.raises(WASLISAError, match="was_person_tab"):
        transform(_recipient_frame())


def test_committed_declaration_carries_the_tested_parameters() -> None:
    """The packaged manifest declares exactly what these tests exercise."""

    committed = load_country_spec("uk").sources.stage_map()[UK_WAS_LISA_STAGE_NAME]
    by_kind = {
        operation.kind: dict(operation.parameters) for operation in committed.operations
    }

    clean = dict(by_kind["clean_was_lisa_donor"])
    clean.pop("scope")
    clean["credibility_rule"] = {
        key: value for key, value in clean["credibility_rule"].items() if key != "basis"
    }
    assert clean == CLEAN
    assert by_kind["impute_lifetime_isa_ownership"] == OWNERSHIP
    assert by_kind["impute_lifetime_isa_balance"] == {**BALANCE, "n_estimators": 100}
    assert by_kind["cap_lifetime_isa_to_financial_wealth"] == CAP
    # microcosm#1415: the anchor to HMRC's payers and its facts check.
    assert by_kind["anchor_lifetime_isa_ownership"] == {
        key: value for key, value in LISA_ANCHOR_OPERATION.items() if key != "kind"
    }
    assert by_kind["verify_vendored_fact_resource"] == {
        key: value for key, value in ISA_FACTS_VERIFY_OPERATION.items() if key != "kind"
    }
    assert by_kind["aggregate_person_to_household"] == {
        "method": "sum",
        "aggregates": {HOUSEHOLD_BALANCE_COLUMN: BALANCE_COLUMN},
    }
    receipts = by_kind["record_mass_conservation_receipt"]
    assert receipts["reason"] == UK_WAS_LISA_MASS_CONSERVATION_REASON
    assert committed.outputs == UK_WAS_LISA_OUTPUT_COLUMNS
    roles = {artifact["role"]: artifact for artifact in committed.artifacts}
    assert roles["was_person_tab"]["sha256"] == (
        "1ca6fd37d9c677242112e0d7839df8b406eb1611db8322b20771f054e329d71a"
    )
    was_wealth = load_country_spec("uk").sources.stage_map()["was_wealth"]
    assert roles["was_qrf_donor"] == next(
        artifact
        for artifact in was_wealth.artifacts
        if artifact["role"] == "was_qrf_donor"
    )


def _declared_names(value: object):
    """Every string a declaration holds, keys included."""

    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield str(key)
            yield from _declared_names(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _declared_names(item)


def test_household_income_is_the_was_wealth_predictor() -> None:
    """The stage reads household net income as ``was_wealth`` does.

    The donor's is the WAS household tab's ``DVTotinc_bhcR8`` and the
    recipient's the engine's closest concept, its HBAI net income before the
    reset to zero, both under the name ``household_income`` gives that income
    (the LCFS and ETB services stages give it the same name); the engine's
    ``household_net_income`` is never read (microcosm#931). The declared
    engine reads are what the stage materializes, and the realised profile's
    income tertiles carry the same name.
    """

    assert HOUSEHOLD_PREDICTORS[0] == UK_HBAI_NET_INCOME_PREDICTOR
    assert UK_WAS_LISA_ENGINE_PREDICTORS == tuple(
        dict.fromkeys((*UK_WAS_ENGINE_PREDICTORS, *PERSON_ENGINE_PREDICTORS))
    )
    assert UK_HBAI_NET_INCOME_VARIABLE in UK_WAS_LISA_ENGINE_PREDICTORS
    committed = load_country_spec("uk").sources.stage_map()[UK_WAS_LISA_STAGE_NAME]
    by_kind = {
        operation.kind: dict(operation.parameters) for operation in committed.operations
    }
    engine_reads = by_kind["materialize_rules_engine_predictors"]["predictors"]
    assert tuple(engine_reads) == UK_WAS_LISA_ENGINE_PREDICTORS
    logged = by_kind["impute_lifetime_isa_ownership"]["log1p_predictors"]
    assert UK_HBAI_NET_INCOME_PREDICTOR in logged
    assert (
        UK_HBAI_NET_INCOME_PREDICTOR
        in by_kind["impute_lifetime_isa_balance"]["predictors"]
    )
    declared = {
        name
        for operation in committed.operations
        for name in _declared_names(operation.parameters)
    }
    assert "household_net_income" not in declared

    # The recipient's income is the WAS stage's predictor, the engine's HBAI
    # income; the frame's household_net_income decoy is never read.
    frame = _recipient_frame()
    recipient = recipient_predictors(
        frame, _FakeEngine(), age_band_edges=CLEAN["age_band_edges"]
    )
    household = frame.table("household")
    was = pd.Series(
        was_household_predictors(frame, _FakeEngine())[
            UK_HBAI_NET_INCOME_PREDICTOR
        ].to_numpy(dtype=float),
        index=household["household_id"].to_numpy(),
    )
    np.testing.assert_array_equal(
        recipient[UK_HBAI_NET_INCOME_PREDICTOR].to_numpy(dtype=float),
        was.reindex(recipient["person_household_id"].to_numpy()).to_numpy(),
    )
    np.testing.assert_array_equal(
        was.to_numpy(),
        household[UK_HBAI_NET_INCOME_VARIABLE].to_numpy(dtype=float),
    )
    assert "household_net_income" not in recipient

    # The donor's is DVTotinc_bhcR8, through the WAS household cleaning.
    donor = _donor().person
    raw = _was_donor().set_index("CASER8")["DVTotinc_bhcR8"]
    np.testing.assert_array_equal(
        donor[UK_HBAI_NET_INCOME_PREDICTOR].to_numpy(dtype=float),
        raw.reindex(donor["household_key"].to_numpy()).to_numpy(dtype=float),
    )

    # The realised profile's income tertiles carry the predictor's name.
    transform = _transform()
    transform(frame)
    realised = transform.checkpoint_metadata()["evidence"]["realised"]
    for side in ("recipient", "donor"):
        assert f"by_{UK_HBAI_NET_INCOME_PREDICTOR}_tertile" in realised[side]
        assert "by_household_net_income_tertile" not in realised[side]


def _bounds_tool():
    path = _PATHS.repository / "tools/build_uk_was_lisa_support_bounds.py"
    spec = importlib.util.spec_from_file_location(
        "build_uk_was_lisa_support_bounds", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_support_bounds_round_the_credible_range_outward() -> None:
    payload = _bounds_tool().support_bounds_payload(
        _was_person_donor(),
        _was_donor(),
        columns=_columns(),
        household_tab_sha256="a" * 64,
        person_tab_sha256="b" * 64,
    )

    # The synthetic credible holders hold GBP 5-24 (the household-6 holder is
    # recoded by the age rule), so the one-significant-figure bounds are 0-30.
    assert payload["bounds"] == {BALANCE_COLUMN: [0.0, 30]}
    assert payload["source"]["person_tab_sha256"] == "b" * 64


def test_committed_support_bounds_match_the_stage_pins() -> None:
    resource = (
        _PATHS.package / "src/microcosm/build/uk" / "was_lisa_support_bounds.json"
    )
    payload = json.loads(resource.read_text(encoding="utf-8"))
    stage = load_country_spec("uk").sources.stage_map()[UK_WAS_LISA_STAGE_NAME]
    # The microdata tabs are pinned by digest; the vendored ISA facts are a
    # packaged resource (microcosm#1415).
    pins = {
        artifact["role"]: artifact["sha256"]
        for artifact in stage.artifacts
        if "sha256" in artifact
    }

    assert set(payload["bounds"]) == set(UK_WAS_LISA_SUPPORT_CLIP_COLUMNS)
    assert payload["source"]["household_tab_sha256"] == pins["was_qrf_donor"]
    assert payload["source"]["person_tab_sha256"] == pins["was_person_tab"]
    low, high = payload["bounds"][BALANCE_COLUMN]
    assert low == 0.0
    # Outward-rounded to one significant figure: no unit-record value.
    assert high == float(f"{high:.0e}")


# --- the stage shares the columns it leaves unchanged ------------------------


def _sharing_frame():
    return with_receipts(with_platform_independent_floats(_recipient_frame()))


def _impute_lifetime_isas(frame):
    return _transform()(frame)


#: The stage, which adds its columns to the person and household tables and
#: passes the benefit unit table on. It fits an ownership model and a
#: quantile forest, so its digest is recorded per machine.
_SHARING_STEPS = {
    "was_lisa.UKWASLISAStageTransform.__call__": SharingStep(
        run=_impute_lifetime_isas,
        source=_sharing_frame,
        digest=on_this_machine(
            "c4ade1919b46ded47a5b79590c2cc83b0cfec251377deefff8b6721e1123be35"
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
