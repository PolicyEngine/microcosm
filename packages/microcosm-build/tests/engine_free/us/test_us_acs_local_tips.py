"""ACS local lane: tips on ACS rows from the donor's SIPP model (microcosm#1720)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import acs_local_tips
from microcosm.build.us_runtime.acs_local_tips import (
    ACS_LOCAL_TIPS_COLUMNS,
    ACS_LOCAL_TIPS_ISSUE,
    ACS_LOCAL_TIPS_METHOD,
    load_acs_local_tips_donor,
    with_acs_local_tips,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_release_predictors import (
    crosswalk_acs_occupation_and_work_experience,
)
from microcosm.build.us_runtime.sipp_tips import (
    SIPP_2023_TIP_DONOR_DOWNLOAD_REVISION,
    SIPP_2023_TIP_DONOR_REVISION,
    SIPP_2023_TIP_DONOR_SHA256,
    SIPP_TIP_PREDICTORS,
    US_SIPP_TIPS_STAGE_NAME,
    impute_us_sipp_tips,
)
from test_support.microcosm_build.us_acs_local_obbba_inputs import (
    acs_frame,
    replace_table,
    tips_donor,
    with_person_values,
)

_SEED = 17
_TREES = 8
_TIPS, _CODE = ACS_LOCAL_TIPS_COLUMNS
#: The ACS occupations the synthetic frame lists: waiters and bartenders.
_LISTED = {4110: 102, 4040: 101}


def _donor_view(person: pd.DataFrame) -> pd.DataFrame:
    """What the donor function reads, built here independently of the stage:
    WAGP's blank under 15 as no wages, and OCCP through the crosswalk."""

    jobs = crosswalk_acs_occupation_and_work_experience(person)
    return pd.DataFrame(
        {
            "person_household_id": person["person_household_id"].to_numpy(),
            "employment_income_before_lsr": person["employment_income_before_lsr"]
            .fillna(0.0)
            .to_numpy(),
            "age": person["age"].to_numpy(dtype=np.float64),
            "PEIOOCC": jobs["PEIOOCC"].to_numpy(),
        },
        index=person.index,
    )


def test_acs_rows_get_the_donors_tip_model_through_the_crosswalk() -> None:
    frame = acs_frame()
    donor = tips_donor()
    result, receipt = with_acs_local_tips(
        frame,
        sipp_donor=donor,
        seed=_SEED,
        donor_identity={"sha256": "a" * 64},
        n_estimators=_TREES,
    )
    person = frame.table("person")
    after = result.table("person")
    expected = impute_us_sipp_tips(
        _donor_view(person), donor, seed=_SEED, n_estimators=_TREES
    )
    np.testing.assert_array_equal(after[_TIPS].to_numpy(), expected[_TIPS].to_numpy())
    assert after[_TIPS].dtype == np.float64
    assert after[_CODE].dtype == np.int16
    occupation = person["OCCP"]
    for code, ttoc in _LISTED.items():
        assert after.loc[occupation.eq(code), _CODE].eq(ttoc).all()
    assert after.loc[~occupation.isin(list(_LISTED)), _CODE].eq(0).all()
    # The stage adds its two outputs and nothing else; the crosswalked
    # predictors exist for the model call only.
    assert set(after.columns) - set(person.columns) == set(ACS_LOCAL_TIPS_COLUMNS)
    pd.testing.assert_frame_equal(after.loc[:, list(person.columns)], person)
    pd.testing.assert_frame_equal(result.table("household"), frame.table("household"))

    n = len(person)
    listed = occupation.isin(list(_LISTED)).to_numpy()
    positive = expected[_TIPS].to_numpy() > 0
    weights = np.asarray(result.resolve_weights("person").values, dtype=np.float64)
    assert receipt["issue"] == ACS_LOCAL_TIPS_ISSUE == "microcosm#1720"
    assert receipt["method"] == ACS_LOCAL_TIPS_METHOD
    assert receipt["spine"] == ACS_2024_1YR_SPINE
    assert receipt["seed"] == _SEED
    assert receipt["model"] == {
        "stage": US_SIPP_TIPS_STAGE_NAME,
        "function": "sipp_tips.impute_us_sipp_tips",
        "predictors": list(SIPP_TIP_PREDICTORS),
        "occupation_source": "OCCP via crosswalk_acs_occupation_and_work_experience",
        "n_estimators": _TREES,
        "fitted": True,
        "training_rows": len(donor),
    }
    assert receipt["sipp_donor"] == {"sha256": "a" * 64}
    assert receipt["columns"] == {
        column: {"filled_rows": n, "preserved_rows": 0}
        for column in ACS_LOCAL_TIPS_COLUMNS
    }
    assert receipt["predictor_view"] == {
        "acs_persons": n,
        "wage_blank_under_15_rows": int(person["age"].lt(15).sum()),
        "occupation_blank_rows": int(occupation.isna().sum()),
        "listed_occupation_rows": int(listed.sum()),
    }
    outcome = receipt["outcome"]
    assert outcome["tip_positive_rows"] == int(positive.sum()) > 0
    assert outcome["tip_positive_weighted_share"] == pytest.approx(
        weights[positive].sum() / weights.sum()
    )
    assert outcome["listed_occupation_weighted_share"] == pytest.approx(
        weights[listed].sum() / weights.sum()
    )
    assert outcome["tip_positive_outside_listed_rows"] == int(
        (positive & ~listed).sum()
    )
    assert outcome["tip_weighted_total"] == pytest.approx(
        float((weights * expected[_TIPS].to_numpy()).sum())
    )
    assert outcome["donor_summary"]["tip_income_nonzero_share"] == pytest.approx(
        outcome["tip_positive_weighted_share"]
    )
    json.dumps(receipt, allow_nan=False)


def test_stored_cells_stand_and_complete_columns_are_returned_untouched() -> None:
    frame = acs_frame()
    n = frame.n("person")
    stored = np.full(n, np.nan)
    stored[0] = 1_234.0
    result, receipt = with_acs_local_tips(
        with_person_values(frame, tip_income=stored),
        sipp_donor=tips_donor(),
        seed=_SEED,
        n_estimators=_TREES,
    )
    assert result.table("person")[_TIPS].iloc[0] == 1_234.0
    assert receipt["columns"] == {
        _TIPS: {"filled_rows": n - 1, "preserved_rows": 1},
        _CODE: {"filled_rows": n, "preserved_rows": 0},
    }

    complete = with_person_values(
        frame, tip_income=0.0, treasury_tipped_occupation_code=0
    )
    # An empty donor proves no model is fitted.
    same, receipt = with_acs_local_tips(
        complete, sipp_donor=tips_donor().iloc[:0], seed=_SEED
    )
    assert same is complete
    assert receipt["model"]["fitted"] is False
    assert receipt["columns"] == {
        column: {"filled_rows": 0, "preserved_rows": n}
        for column in ACS_LOCAL_TIPS_COLUMNS
    }
    assert "outcome" not in receipt
    json.dumps(receipt, allow_nan=False)


def test_a_missing_code_alone_is_derived_from_the_occupation_without_a_fit() -> None:
    frame = with_person_values(acs_frame(), tip_income=5.0)
    n = frame.n("person")
    result, receipt = with_acs_local_tips(
        frame, sipp_donor=tips_donor().iloc[:0], seed=_SEED
    )
    after = result.table("person")
    occupation = frame.table("person")["OCCP"]
    assert receipt["model"]["fitted"] is False
    assert after[_TIPS].eq(5.0).all()
    assert after.loc[occupation.eq(4110), _CODE].eq(102).all()
    assert after.loc[~occupation.isin(list(_LISTED)), _CODE].eq(0).all()
    assert receipt["columns"] == {
        _TIPS: {"filled_rows": 0, "preserved_rows": n},
        _CODE: {"filled_rows": n, "preserved_rows": 0},
    }
    assert receipt["outcome"]["tip_positive_rows"] == n


def test_inputs_the_model_cannot_read_are_refused() -> None:
    frame = acs_frame()
    person = frame.table("person")
    wages = person["employment_income_before_lsr"].to_numpy(copy=True)
    wages[int(np.flatnonzero(person["age"].eq(15))[0])] = np.nan
    with pytest.raises(
        ValueError, match=r"aged 15\+ have a blank employment_income_before_lsr"
    ):
        with_acs_local_tips(
            with_person_values(frame, employment_income_before_lsr=wages),
            sipp_donor=tips_donor(),
            seed=_SEED,
        )

    # A worker's blank occupation breaks the crosswalk before any fit.
    occupation = person["OCCP"].to_numpy(copy=True)
    occupation[int(np.flatnonzero(person["ESR"].eq(1))[0])] = np.nan
    with pytest.raises(ValueError, match="OCCP is blank inside its observed"):
        with_acs_local_tips(
            with_person_values(frame, OCCP=occupation),
            sipp_donor=tips_donor(),
            seed=_SEED,
        )

    missing = replace_table(
        frame, "person", person.drop(columns=["employment_income_before_lsr"])
    )
    with pytest.raises(
        ValueError, match=r"\['employment_income_before_lsr'\] \(microcosm#1720\)"
    ):
        with_acs_local_tips(missing, sipp_donor=tips_donor(), seed=_SEED)


def test_the_loader_verifies_the_pinned_extract(monkeypatch, tmp_path) -> None:
    calls: list[tuple[object, object]] = []
    table = tips_donor(5)

    def fake_load(path, *, expected_sha256):
        calls.append((path, expected_sha256))
        return table

    cached = tmp_path / "cache" / "sipp_2023_tips.csv.gz"
    monkeypatch.setattr(acs_local_tips, "load_sipp_2023_tip_donor", fake_load)
    monkeypatch.setattr(acs_local_tips, "fetch_sipp_2023_tip_donor", lambda: cached)

    source = tmp_path / "given.csv.gz"
    donor = load_acs_local_tips_donor(source)
    assert donor.table is table
    assert calls == [(source, SIPP_2023_TIP_DONOR_SHA256)]
    assert donor.identity == {
        "path": str(source.resolve()),
        "sha256": SIPP_2023_TIP_DONOR_SHA256,
        "revision": SIPP_2023_TIP_DONOR_REVISION,
        "download_revision": SIPP_2023_TIP_DONOR_DOWNLOAD_REVISION,
        "training_rows": 5,
    }

    # Without a path, the canonical cache is read.
    assert load_acs_local_tips_donor().identity["path"] == str(cached.resolve())
    assert calls[-1] == (cached, SIPP_2023_TIP_DONOR_SHA256)
