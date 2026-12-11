"""ACS local lane: car loans and qualified car-loan interest on ACS households
(microcosm#1720)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import acs_local_auto_loans
from microcosm.build.us_runtime.acs_local_auto_loans import (
    ACS_LOCAL_AUTO_LOANS_COLUMNS,
    ACS_LOCAL_AUTO_LOANS_ISSUE,
    ACS_LOCAL_AUTO_LOANS_METHOD,
    ACS_LOCAL_AUTO_LOANS_SHARE_BASIS,
    load_acs_local_auto_loans_donor,
    with_acs_local_auto_loans,
)
from microcosm.build.us_runtime.acs_local_cps_predictors import acs_cps_race_predictors
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.scf_auto_loans import (
    QUALIFIED_AUTO_LOAN_ANNUAL_ISSUANCE_TARGET,
    SCF_2022_FULL_EXTRACT_MEMBER_SHA256,
    impute_us_scf_auto_loans,
)
from microcosm.build.us_runtime.scf_wealth import SCF_WEALTH_PREDICTORS
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_local_obbba_inputs import (
    GROUP_QUARTERS,
    acs_frame,
    replace_table,
    scf_donor,
    with_person_values,
)

_SEED = 23
_TREES = 8
_BALANCE, _INTEREST, _QUALIFIED = ACS_LOCAL_AUTO_LOANS_COLUMNS


def _donor_draws(frame: Frame, donor: pd.DataFrame) -> pd.DataFrame:
    """The donor's SCF model on the ACS rows' crosswalked race items, built
    here independently of the stage."""

    race = acs_cps_race_predictors(frame.table("person"))
    view = frame.with_columns(
        "person",
        PRDTRACE=race["PRDTRACE"].to_numpy(),
        PRDTHSP=race["PRDTHSP"].to_numpy(),
    )
    return impute_us_scf_auto_loans(view, donor, seed=_SEED, n_estimators=_TREES)


def _with_household(frame: Frame, **columns: object) -> Frame:
    household = frame.table("household").copy()
    for column, values in columns.items():
        household[column] = values
    return replace_table(frame, "household", household)


def _release(interest, qualified, weights) -> Frame:
    """A donor release carrying the SCF family's household columns."""

    ids = np.arange(1, len(weights) + 1)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_tax_unit_id": ids,
            "person_spm_unit_id": ids,
            "person_family_id": ids,
            "person_marital_unit_id": ids,
        }
    )
    household = pd.DataFrame({"household_id": ids})
    if interest is not None:
        household[_INTEREST] = interest
        household[_QUALIFIED] = qualified
    return Frame(
        {
            "person": person,
            "household": household,
            "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
        },
        US_SCHEMA,
        {"household": Weights(np.asarray(weights, dtype=float), WeightKind.DESIGN)},
    )


def test_acs_households_get_the_donors_model_and_their_own_share() -> None:
    frame = acs_frame()
    donor = scf_donor()
    identity = {"full_extract": {"member_sha256": "c" * 64}}
    result, receipt = with_acs_local_auto_loans(
        frame,
        scf_donor=donor,
        seed=_SEED,
        donor_identity=identity,
        n_estimators=_TREES,
    )
    after = result.table("household")
    drawn = _donor_draws(frame, donor)
    for column in (_BALANCE, _INTEREST):
        np.testing.assert_array_equal(
            after[column].to_numpy(), drawn[column].to_numpy()
        )

    # The share is computed on the ACS rows' own design weights.
    weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    interest = drawn[_INTEREST].to_numpy()
    positive = interest > 0
    share = QUALIFIED_AUTO_LOAN_ANNUAL_ISSUANCE_TARGET / weights[positive].sum()
    assert 0 < share < 1
    np.testing.assert_allclose(after[_QUALIFIED].to_numpy(), interest * share)
    # Group-quarters households draw as any other household does.
    group_quarters = after["TYPEHUGQ"].isin([2, 3]).to_numpy()
    assert group_quarters.sum() == len(GROUP_QUARTERS)
    assert np.isfinite(after.loc[group_quarters, _INTEREST]).all()
    # The stage adds its three household outputs and nothing else.
    household = frame.table("household")
    assert set(after.columns) - set(household.columns) == set(
        ACS_LOCAL_AUTO_LOANS_COLUMNS
    )
    pd.testing.assert_frame_equal(result.table("person"), frame.table("person"))

    h = len(household)
    person = frame.table("person")
    assert receipt["issue"] == ACS_LOCAL_AUTO_LOANS_ISSUE == "microcosm#1720"
    assert receipt["method"] == ACS_LOCAL_AUTO_LOANS_METHOD
    assert receipt["spine"] == ACS_2024_1YR_SPINE
    assert receipt["seed"] == _SEED
    model = receipt["model"]
    assert model["functions"] == [
        "scf_auto_loans.impute_us_scf_auto_loans",
        "scf_auto_loans.qualified_auto_loan_interest_proxy",
    ]
    assert model["predictors"] == list(SCF_WEALTH_PREDICTORS)
    assert (model["fitted"], model["n_estimators"], model["training_rows"]) == (
        True,
        _TREES,
        len(donor),
    )
    assert receipt["scf_donor"] == identity
    assert receipt["columns"] == {
        column: {"filled_rows": h, "preserved_rows": 0}
        for column in ACS_LOCAL_AUTO_LOANS_COLUMNS
    }
    view = receipt["predictor_view"]
    assert (view["acs_households"], view["acs_persons"]) == (h, len(person))
    assert view["wage_blank_under_15_rows"] == int(person["age"].lt(15).sum())
    assert "taxable_interest_income" not in view["income_components_absent"]
    assert "qualified_dividend_income" in view["income_components_absent"]
    assert view["income_component_blank_rows_read_as_zero"] == {
        "taxable_interest_income": 1,
        "social_security_retirement": 0,
    }
    qualified_share = receipt["qualified_share"]
    assert qualified_share["basis"] == ACS_LOCAL_AUTO_LOANS_SHARE_BASIS
    assert ACS_LOCAL_AUTO_LOANS_SHARE_BASIS == "acs_rows_own_design_weights"
    assert qualified_share["ruling"].startswith("María's ruling of 2026-12-07")
    assert qualified_share["annual_issuance_target"] == (
        QUALIFIED_AUTO_LOAN_ANNUAL_ISSUANCE_TARGET
    )
    assert qualified_share["positive_interest_weighted_households"] == pytest.approx(
        weights[positive].sum()
    )
    assert qualified_share["applied_share"] == pytest.approx(share)
    assert qualified_share["donor_release"] is None
    outcome = receipt["outcome"]
    assert outcome["interest_positive_households"] == int(positive.sum())
    assert outcome["group_quarters_interest_positive_households"] == int(
        (positive & group_quarters).sum()
    )
    # Below a share of 1, the weighted qualifying loans are the target.
    assert outcome["qualified_weighted_total"] == pytest.approx(
        share * float((weights * interest).sum())
    )
    assert outcome["interest_weighted_total"] == pytest.approx(
        float((weights * interest).sum())
    )
    assert outcome["donor_summary"]["qualified_interest_share"] == pytest.approx(share)
    json.dumps(receipt, allow_nan=False)


def test_the_receipt_records_the_donor_releases_share_beside_its_own() -> None:
    frame = acs_frame()
    release = _release([1_000.0, 0.0, 400.0], [250.0, 0.0, 100.0], [100.0, 300.0, 50.0])
    _, receipt = with_acs_local_auto_loans(
        frame,
        scf_donor=scf_donor(),
        seed=_SEED,
        n_estimators=_TREES,
        donor_release=release,
    )
    recorded = receipt["qualified_share"]["donor_release"]
    interest_total = receipt["outcome"]["interest_weighted_total"]
    assert recorded == {
        "available": True,
        "applied_share": pytest.approx(0.25),
        "positive_interest_weighted_households": pytest.approx(150.0),
        "share_on_its_current_weights": 1.0,
        "acs_qualified_weighted_total_at_this_share": pytest.approx(
            0.25 * interest_total
        ),
    }
    # The donor release's share is recorded, not applied.
    assert receipt["qualified_share"]["applied_share"] != pytest.approx(0.25)

    _, receipt = with_acs_local_auto_loans(
        frame,
        scf_donor=scf_donor(),
        seed=_SEED,
        n_estimators=_TREES,
        donor_release=_release(None, None, [1.0, 1.0]),
    )
    assert receipt["qualified_share"]["donor_release"] == {"available": False}
    json.dumps(receipt, allow_nan=False)


def test_stored_amounts_stand_and_a_missing_share_alone_needs_no_fit() -> None:
    frame = acs_frame()
    h = frame.n("household")
    interest = np.linspace(0.0, 2_000.0, h)
    interest[::3] = 0.0
    stored = _with_household(
        frame, auto_loan_balance=interest * 10, auto_loan_interest=interest
    )
    # An empty donor proves no model is fitted.
    result, receipt = with_acs_local_auto_loans(
        stored, scf_donor=scf_donor().iloc[:0], seed=_SEED
    )
    weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    share = min(
        QUALIFIED_AUTO_LOAN_ANNUAL_ISSUANCE_TARGET / weights[interest > 0].sum(), 1
    )
    after = result.table("household")
    assert receipt["model"]["fitted"] is False
    np.testing.assert_allclose(after[_QUALIFIED].to_numpy(), interest * share)
    np.testing.assert_array_equal(after[_INTEREST].to_numpy(), interest)
    assert receipt["columns"] == {
        _BALANCE: {"filled_rows": 0, "preserved_rows": h},
        _INTEREST: {"filled_rows": 0, "preserved_rows": h},
        _QUALIFIED: {"filled_rows": h, "preserved_rows": 0},
    }

    qualified = np.full(h, np.nan)
    qualified[1] = 5.0
    result, receipt = with_acs_local_auto_loans(
        _with_household(
            frame,
            auto_loan_balance=interest * 10,
            auto_loan_interest=interest,
            qualified_passenger_vehicle_loan_interest=qualified,
        ),
        scf_donor=scf_donor().iloc[:0],
        seed=_SEED,
    )
    assert result.table("household")[_QUALIFIED].iloc[1] == 5.0
    assert receipt["columns"][_QUALIFIED] == {"filled_rows": h - 1, "preserved_rows": 1}

    complete = _with_household(
        frame,
        auto_loan_balance=0.0,
        auto_loan_interest=0.0,
        qualified_passenger_vehicle_loan_interest=0.0,
    )
    same, receipt = with_acs_local_auto_loans(
        complete, scf_donor=scf_donor().iloc[:0], seed=_SEED
    )
    assert same is complete
    assert receipt["columns"] == {
        column: {"filled_rows": 0, "preserved_rows": h}
        for column in ACS_LOCAL_AUTO_LOANS_COLUMNS
    }
    json.dumps(receipt, allow_nan=False)


def test_inputs_the_model_cannot_read_are_refused() -> None:
    frame = acs_frame()
    person = frame.table("person")
    missing = replace_table(frame, "person", person.drop(columns=["A_LINENO"]))
    with pytest.raises(ValueError, match=r"\['A_LINENO'\].*microcosm#1720"):
        with_acs_local_auto_loans(missing, scf_donor=scf_donor(), seed=_SEED)

    hispanic = person["HISP"].to_numpy(copy=True).astype(float)
    hispanic[0] = np.nan
    with pytest.raises(ValueError, match="HISP is blank or outside"):
        with_acs_local_auto_loans(
            with_person_values(frame, HISP=hispanic), scf_donor=scf_donor(), seed=_SEED
        )

    wages = person["employment_income_before_lsr"].to_numpy(copy=True)
    wages[0] = np.nan
    with pytest.raises(ValueError, match=r"aged 15\+ have a blank"):
        with_acs_local_auto_loans(
            with_person_values(frame, employment_income_before_lsr=wages),
            scf_donor=scf_donor(),
            seed=_SEED,
        )


def test_the_loader_verifies_both_pinned_extracts(monkeypatch, tmp_path) -> None:
    checks: list[tuple[object, bool]] = []
    loads: list[tuple[object, ...]] = []
    table = scf_donor(6)

    def fake_require(path, *, require_current):
        checks.append((path, require_current))
        return "d" * 64

    def fake_load(
        summary, full, *, expected_summary_member_sha256, expected_full_member_sha256
    ):
        loads.append(
            (summary, full, expected_summary_member_sha256, expected_full_member_sha256)
        )
        return table

    cache = tmp_path / "cache"
    monkeypatch.setattr(
        acs_local_auto_loans, "require_pinned_scf_2022_summary_extract", fake_require
    )
    monkeypatch.setattr(
        acs_local_auto_loans, "load_scf_2022_auto_loan_donor", fake_load
    )
    monkeypatch.setattr(
        acs_local_auto_loans,
        "fetch_scf_2022_summary_extract",
        lambda: cache / "rscfp2022.dta",
    )
    monkeypatch.setattr(
        acs_local_auto_loans, "fetch_scf_2022_full_extract", lambda: cache / "p22i6.dta"
    )

    summary, full = tmp_path / "summary.dta", tmp_path / "full.dta"
    donor = load_acs_local_auto_loans_donor(summary, full)
    assert donor.table is table
    # A given summary member may be any pinned reissue.
    assert checks == [(summary, False)]
    assert loads == [(summary, full, "d" * 64, SCF_2022_FULL_EXTRACT_MEMBER_SHA256)]
    assert donor.identity == {
        "summary_extract": {"path": str(summary.resolve()), "member_sha256": "d" * 64},
        "full_extract": {
            "path": str(full.resolve()),
            "member_sha256": SCF_2022_FULL_EXTRACT_MEMBER_SHA256,
        },
        "training_rows": 6,
    }

    # Without paths, the canonical caches are read, and the summary must be
    # the current reissue.
    load_acs_local_auto_loans_donor()
    assert checks[-1] == (cache / "rscfp2022.dta", True)
    assert loads[-1][:2] == (cache / "rscfp2022.dta", cache / "p22i6.dta")
