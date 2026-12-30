"""Independent row-level checks of the support-base analytical wage."""

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import prior_year_income as stage
from microcosm.build.us_runtime.puf_support import (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    clone_us_frame_for_puf_support,
)
from test_support.microcosm_build.us_prior_year_income import (
    _QRF,
    _frame,
    _signal_frame,
    _source_frame,
    us_prior_year_income_signal_gate,
)

WAGE = "cps_employment_income_last_year"
FORMULA = "employment_income_last_year"


def _expected(person):
    records = {(row.source_year, row.PERIDNUM): row for row in person.itertuples()}
    years = set(person.source_year)
    invalid = {-1, -9999}
    for row in person.itertuples():
        year = row.source_year - 1
        prior = records.get((year, row.PERIDNUM))
        if prior and (
            prior.I_ERNVAL
            or prior.I_SEVAL
            or prior.WSAL_VAL in invalid
            or prior.SEMP_VAL in invalid
        ):
            prior = None
        fallback = row.WSAL_VAL if year in years else 0
        if pd.isna(fallback) or fallback in invalid:
            fallback = 0
        matched = prior is not None and pd.notna(prior.WSAL_VAL)
        yield (
            prior.WSAL_VAL if matched else fallback,
            matched and pd.notna(prior.SEMP_VAL),
        )


def _support(frame, monkeypatch):
    monkeypatch.setattr(stage, "QRF", _QRF)
    direct = stage.with_us_prior_year_income_inputs(frame, seed=427, time_period=2025)
    assert WAGE not in direct.person
    expanded = clone_us_frame_for_puf_support(direct)
    return stage.with_us_prior_year_income_inputs(expanded, seed=427, time_period=2025)


@pytest.mark.parametrize("seed", [427, 1575, 73])
def test_support_wages_follow_adjacent_keys_and_joint_predictions(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    rows = [
        (year, str(i), rng.integers(100000), rng.integers(-1000, 4000), 0, 0)
        for year in (2022, 2023, 2025)
        for i in range(64)
        if i < 8 or rng.random() > 0.15
    ]
    person = pd.DataFrame(
        rows,
        columns=[
            "source_year",
            "PERIDNUM",
            "WSAL_VAL",
            "SEMP_VAL",
            "I_ERNVAL",
            "I_SEVAL",
        ],
    )
    person.loc[0, ["WSAL_VAL", "SEMP_VAL"]] = [12345, np.nan]
    person.loc[1, "WSAL_VAL"] = np.nan
    person.loc[2, "I_ERNVAL"] = 1
    person.loc[3, "I_SEVAL"] = 1
    person.loc[4, "SEMP_VAL"] = -1
    person.loc[5, "WSAL_VAL"] = -9999
    person.loc[6, "WSAL_VAL"] = 0
    frame = _frame(person.sample(frac=1, random_state=seed))
    # Engine predictors are complete even where a raw ASEC component is absent.
    frame = frame.with_columns(
        "person",
        employment_income_before_lsr=frame.person.employment_income_before_lsr.fillna(
            0
        ),
        self_employment_income_before_lsr=frame.person.self_employment_income_before_lsr.fillna(
            0
        ),
    )
    expected, available = zip(*_expected(frame.person), strict=True)
    result = _support(frame, monkeypatch)
    assert FORMULA not in result.person
    roles = result.person.person_support_channel
    asec = result.person.loc[roles == BASE_ASEC_SUPPORT_CHANNEL]
    puf = result.person.loc[roles == PUF_TAX_DETAIL_SUPPORT_CHANNEL]
    np.testing.assert_array_equal(asec[WAGE], expected)
    np.testing.assert_array_equal(asec.previous_year_income_available, available)
    np.testing.assert_array_equal(puf[WAGE], np.arange(len(expected)) + 1000)
    np.testing.assert_array_equal(puf.previous_year_income_available, available)
    partial = asec.loc[(asec.source_year == 2023) & (asec.PERIDNUM == "0")]
    assert partial[WAGE].item() == 12345
    assert not partial.previous_year_income_available.item()
    gate = stage.us_prior_year_income_source_reconciliation_gate(result)
    assert gate.passed, gate.failures


def test_reconciliation_rejects_moved_or_missing_wages(monkeypatch):
    result = _support(_source_frame(), monkeypatch)
    person = result.person.copy()
    indices = person.index[person.person_support_channel == BASE_ASEC_SUPPORT_CHANNEL][
        :2
    ]
    assert person.loc[indices, WAGE].nunique() == 2
    person.loc[indices, WAGE] = person.loc[indices, WAGE].to_numpy()[::-1]
    gate = stage.us_prior_year_income_source_reconciliation_gate
    moved = gate(stage._replace_person_table(result, person))
    assert not moved.passed
    assert moved.details["mismatch_counts"][WAGE] == 2
    missing = gate(stage._replace_person_table(result, person.drop(columns=WAGE)))
    assert not missing.passed
    assert missing.details["missing_outputs"] == [WAGE]


@pytest.mark.parametrize("bad", [-5.0, np.nan, np.inf, 0.0])
def test_signal_rejects_invalid_or_constant_auxiliary_wages(bad):
    frame = _signal_frame()
    wages = np.arange(len(frame.person), dtype=float)
    valid = frame.with_columns("person", **{WAGE: wages})
    assert us_prior_year_income_signal_gate(valid).passed
    wages[:] = bad
    invalid = frame.with_columns("person", **{WAGE: wages})
    gate = us_prior_year_income_signal_gate(invalid)
    assert not gate.passed
    assert any(WAGE in failure for failure in gate.failures)
