"""ACS local lane: the FLSA overtime premium and its ORG inputs on ACS rows
(microcosm#1720)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import acs_local_overtime
from microcosm.build.us_runtime.acs_local_cps_predictors import acs_cps_race_predictors
from microcosm.build.us_runtime.acs_local_overtime import (
    ACS_LOCAL_OVERTIME_COLUMNS,
    ACS_LOCAL_OVERTIME_FLAG_COLUMNS,
    ACS_LOCAL_OVERTIME_ISSUE,
    ACS_LOCAL_OVERTIME_METHOD,
    load_acs_local_overtime_donor,
    with_acs_local_overtime,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_release_predictors import (
    crosswalk_acs_occupation_and_work_experience,
)
from microcosm.build.us_runtime.org_wages import (
    ORG_2024_DONOR_CONTENT_SHA256,
    ORG_PREDICTORS,
    derive_flsa_overtime_premium,
    impute_us_org_wages,
)
from microcosm.frame import Frame
from test_support.microcosm_build.us_acs_local_obbba_inputs import (
    FLSA_TEST_POLICY,
    acs_frame,
    org_donor,
    replace_table,
    with_person_values,
)

_SEED = 19
_TREES = 8
_PERIOD = 2026
_PREMIUM = "fsla_overtime_premium"


def _must_not_run(*args, **kwargs):  # pragma: no cover - fails the test if hit
    raise AssertionError("must not run")


def _run(frame: Frame, **kwargs):
    options = {
        "org_donor": org_donor(),
        "seed": _SEED,
        "time_period": _PERIOD,
        "n_estimators": _TREES,
        "policy": FLSA_TEST_POLICY,
        **kwargs,
    }
    return with_acs_local_overtime(frame, **options)


def _donor_draws(frame: Frame, donor: pd.DataFrame):
    """The donor's ORG model on the ACS rows' crosswalked predictors, built
    here independently of the stage."""

    person = frame.table("person")
    race = acs_cps_race_predictors(person)
    jobs = crosswalk_acs_occupation_and_work_experience(person)
    view = frame.with_columns(
        "person",
        PRDTRACE=race["PRDTRACE"].to_numpy(),
        PRDTHSP=race["PRDTHSP"].to_numpy(),
        **{
            column: jobs[column].to_numpy()
            for column in ("POCCU2", "WEIND", "WEMIND", "WKSWORK")
        },
    )
    return impute_us_org_wages(view, donor, seed=_SEED, n_estimators=_TREES)


def _premium(person: pd.DataFrame, is_paid_hourly: np.ndarray) -> np.ndarray:
    """The donor's derivation on the staged flags, with WAGP's blank under 15
    and WKWN's under 16 read as 0."""

    return derive_flsa_overtime_premium(
        time_period=_PERIOD,
        employment_income=person["employment_income_before_lsr"].fillna(0.0).to_numpy(),
        hours_worked_last_week=person["hours_worked_last_week"].to_numpy(),
        usual_weekly_hours=person["weekly_hours_worked_before_lsr"].to_numpy(),
        weeks_worked=person["weeks_worked"].fillna(0.0).to_numpy(),
        is_paid_hourly=is_paid_hourly,
        has_never_worked=person["has_never_worked"].to_numpy(dtype=bool),
        is_military=person["is_military"].to_numpy(dtype=bool),
        is_executive_administrative_professional=person[
            "is_executive_administrative_professional"
        ].to_numpy(dtype=bool),
        is_farmer_fisher=person["is_farmer_fisher"].to_numpy(dtype=bool),
        is_computer_scientist=person["is_computer_scientist"].to_numpy(dtype=bool),
        policy=FLSA_TEST_POLICY,
    )


def test_acs_rows_get_the_donors_org_model_and_premium(monkeypatch) -> None:
    # Given thresholds, policyengine-us is never read.
    monkeypatch.setattr(acs_local_overtime, "_flsa_policy", _must_not_run)
    frame = acs_frame()
    donor = org_donor()
    result, receipt = _run(
        frame, org_donor=donor, donor_identity={"content_sha256": "b" * 64}
    )
    person = frame.table("person")
    after = result.table("person")

    carried, drawn = _donor_draws(frame, donor)
    for column in ("hourly_wage", "is_paid_hourly", "is_union_member_or_covered"):
        np.testing.assert_array_equal(
            after[column].to_numpy(), drawn[column].to_numpy()
        )
    race = acs_cps_race_predictors(person)
    assert after["cps_race"].tolist() == race["PRDTRACE"].tolist()
    assert after["is_hispanic"].tolist() == race["PRDTHSP"].gt(0).tolist()
    assert after["cps_race"].dtype == np.int16
    assert after["is_paid_hourly"].dtype == bool

    expected = _premium(person, drawn["is_paid_hourly"].to_numpy())
    np.testing.assert_array_equal(after[_PREMIUM].to_numpy(), expected)
    assert after[_PREMIUM].dtype == np.float32
    assert (expected > 0).any()
    # The staged is_military (ACS MIL), not the donor's occupation rule: the
    # armed-forces worker off active duty can carry a premium, and the cook on
    # active duty cannot.
    occupation = person["OCCP"]
    assert after.loc[occupation.eq(9800) & ~person["is_military"], _PREMIUM].gt(0).all()
    assert after.loc[occupation.eq(4020) & person["is_military"], _PREMIUM].eq(0).all()
    # The stage adds the six outputs and nothing else.
    assert set(after.columns) - set(person.columns) == set(ACS_LOCAL_OVERTIME_COLUMNS)
    pd.testing.assert_frame_equal(after.loc[:, list(person.columns)], person)

    n = len(person)
    assert receipt["issue"] == ACS_LOCAL_OVERTIME_ISSUE == "microcosm#1720"
    assert receipt["method"] == ACS_LOCAL_OVERTIME_METHOD
    assert receipt["spine"] == ACS_2024_1YR_SPINE
    assert (receipt["seed"], receipt["time_period"]) == (_SEED, _PERIOD)
    model = receipt["model"]
    assert model["functions"] == [
        "org_wages.impute_us_org_wages",
        "org_wages.derive_flsa_overtime_premium",
    ]
    assert model["predictors"] == list(ORG_PREDICTORS)
    assert (model["fitted"], model["n_estimators"], model["training_rows"]) == (
        True,
        _TREES,
        len(donor),
    )
    assert receipt["org_donor"] == {"content_sha256": "b" * 64}
    assert receipt["columns"] == {
        column: {"filled_rows": n, "preserved_rows": 0}
        for column in ACS_LOCAL_OVERTIME_COLUMNS
    }
    assert receipt["policy"] == {
        "source": "given",
        "hce_salary_threshold": 107_432.0,
        "salary_basis_annual_threshold": 35_568.0,
        "computer_salary_annual_threshold": 57_470.4,
        "hours_threshold": 40.0,
        "rate_multiplier": 1.5,
    }
    view = receipt["predictor_view"]
    assert view["acs_persons"] == n
    assert view["wage_blank_under_15_rows"] == int(person["age"].lt(15).sum())
    assert view["weeks_blank_under_16_rows"] == int(person["age"].lt(16).sum())
    assert view["hispanic_rows"] == int(person["HISP"].gt(1).sum())
    assert sum(view["race_bin_rows"].values()) == n

    flags = receipt["exemption_flags"]
    assert flags["source"] == "acs_local_status_inputs"
    agreement = flags["agreement_with_donor_occupation_rule"]
    assert set(agreement) == set(ACS_LOCAL_OVERTIME_FLAG_COLUMNS)
    assert agreement["is_military"]["staged_only_rows"] == 1
    assert agreement["is_military"]["donor_rule_only_rows"] == 1
    for column in set(ACS_LOCAL_OVERTIME_FLAG_COLUMNS) - {"is_military"}:
        assert agreement[column] == {
            "true_rows": int(person[column].sum()),
            "both_rows": int(person[column].sum()),
            "staged_only_rows": 0,
            "donor_rule_only_rows": 0,
        }
        np.testing.assert_array_equal(
            carried[column].to_numpy(dtype=bool), person[column].to_numpy(dtype=bool)
        )

    outcome = receipt["outcome"]
    positive = expected > 0
    weights = np.asarray(result.resolve_weights("person").values, dtype=np.float64)
    assert outcome["premium_positive_rows"] == int(positive.sum())
    assert outcome["premium_positive_usual_hours_leg_rows"] + outcome[
        "premium_positive_reference_week_leg_rows"
    ] == int(positive.sum())
    assert outcome["premium_positive_usual_hours_leg_rows"] == int(
        (positive & person["weekly_hours_worked_before_lsr"].gt(40.0)).sum()
    )
    assert outcome["premium_weighted_total"] == pytest.approx(
        float((weights * expected.astype(np.float64)).sum())
    )
    assert outcome["paid_hourly_weighted_share"] == pytest.approx(
        weights[drawn["is_paid_hourly"].to_numpy()].sum() / weights.sum()
    )
    assert outcome["donor_summary"] is not None
    json.dumps(receipt, allow_nan=False)


def test_without_given_thresholds_the_build_periods_are_read(monkeypatch) -> None:
    periods: list[int] = []

    def fake_policy(year):
        periods.append(year)
        return FLSA_TEST_POLICY

    monkeypatch.setattr(acs_local_overtime, "_flsa_policy", fake_policy)
    _, receipt = _run(acs_frame(), time_period=2025, policy=None)
    assert periods == [2025]
    assert receipt["policy"]["source"] == (
        "policyengine-us gov.irs.income.exemption.overtime at 2025-01-01"
    )
    assert receipt["policy"]["hours_threshold"] == 40.0


def test_stored_cells_stand_and_the_premium_reads_them() -> None:
    frame = acs_frame()
    n = frame.n("person")
    person = frame.table("person")
    worker = int(np.flatnonzero(person["OCCP"].eq(4020) & ~person["is_military"])[0])
    paid = np.full(n, None, dtype=object)
    paid[worker] = True
    premium = np.full(n, np.nan)
    premium[0] = 777.0
    partial = with_person_values(
        frame, is_paid_hourly=paid, fsla_overtime_premium=premium
    )
    result, receipt = _run(partial)
    after = result.table("person")

    assert after["is_paid_hourly"].iloc[worker]
    assert after[_PREMIUM].iloc[0] == pytest.approx(777.0)
    assert receipt["columns"]["is_paid_hourly"] == {
        "filled_rows": n - 1,
        "preserved_rows": 1,
    }
    assert receipt["columns"][_PREMIUM] == {"filled_rows": n - 1, "preserved_rows": 1}
    # The premium reads the merged is_paid_hourly: the stored cell, not a draw.
    _, drawn = _donor_draws(frame, org_donor())
    merged = drawn["is_paid_hourly"].to_numpy(copy=True)
    merged[worker] = True
    expected = _premium(person, merged)
    np.testing.assert_array_equal(after[_PREMIUM].to_numpy()[1:], expected[1:])


def test_complete_columns_are_returned_untouched() -> None:
    frame = with_person_values(
        acs_frame(),
        cps_race=1,
        is_hispanic=False,
        hourly_wage=0.0,
        is_paid_hourly=False,
        is_union_member_or_covered=False,
        fsla_overtime_premium=0.0,
    )
    n = frame.n("person")
    # An empty donor proves no model is fitted.
    same, receipt = _run(frame, org_donor=org_donor().iloc[:0])
    assert same is frame
    assert receipt["model"]["fitted"] is False
    assert receipt["columns"] == {
        column: {"filled_rows": 0, "preserved_rows": n}
        for column in ACS_LOCAL_OVERTIME_COLUMNS
    }
    json.dumps(receipt, allow_nan=False)


def test_inputs_the_premium_cannot_read_are_refused() -> None:
    frame = acs_frame()
    person = frame.table("person")
    n = len(person)
    hours = np.full(n, 40.0)
    hours[0] = np.nan
    with pytest.raises(
        ValueError, match=r"1 ACS person\(s\) have a blank weekly_hours_worked"
    ):
        _run(with_person_values(frame, weekly_hours_worked_before_lsr=hours))
    with pytest.raises(ValueError, match=r"blank hours_worked_last_week.*#1720"):
        _run(with_person_values(frame, hours_worked_last_week=hours))

    weeks = person["weeks_worked"].to_numpy(copy=True)
    weeks[int(np.flatnonzero(person["age"].ge(16))[0])] = np.nan
    with pytest.raises(ValueError, match=r"aged 16\+ have a blank weeks_worked"):
        _run(with_person_values(frame, weeks_worked=weeks))

    flag = person["is_military"].astype(object).to_numpy(copy=True)
    flag[0] = None
    with pytest.raises(ValueError, match="is_military must be a complete boolean"):
        _run(with_person_values(frame, is_military=flag))
    with pytest.raises(ValueError, match="is_farmer_fisher must be a complete boolean"):
        _run(with_person_values(frame, is_farmer_fisher=2))

    race = person["RAC1P"].to_numpy(copy=True).astype(float)
    race[0] = np.nan
    with pytest.raises(ValueError, match="RAC1P is blank or outside"):
        _run(with_person_values(frame, RAC1P=race))

    missing = replace_table(
        frame, "person", person.drop(columns=["is_computer_scientist"])
    )
    with pytest.raises(ValueError, match=r"\['is_computer_scientist'\].*status-inputs"):
        _run(missing)


def test_the_loader_verifies_the_pinned_donor(monkeypatch, tmp_path) -> None:
    calls: list[tuple[object, object]] = []
    table = org_donor(5)

    def fake_load(path, *, expected_content_sha256):
        calls.append((path, expected_content_sha256))
        return table

    cached = tmp_path / "cache" / "census_cps_org_2024_wages.csv.gz"
    monkeypatch.setattr(acs_local_overtime, "load_org_2024_donor", fake_load)
    monkeypatch.setattr(acs_local_overtime, "fetch_org_2024_donor", lambda: cached)

    source = tmp_path / "given.csv.gz"
    donor = load_acs_local_overtime_donor(source)
    assert donor.table is table
    assert calls == [(source, ORG_2024_DONOR_CONTENT_SHA256)]
    assert donor.identity == {
        "path": str(source.resolve()),
        "content_sha256": ORG_2024_DONOR_CONTENT_SHA256,
        "training_rows": 5,
    }

    # Without a path, the canonical cache is read (built there on first use).
    assert load_acs_local_overtime_donor().identity["path"] == str(cached.resolve())
    assert calls[-1] == (cached, ORG_2024_DONOR_CONTENT_SHA256)
