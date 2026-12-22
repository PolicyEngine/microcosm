"""Synthetic tax units through the base and national holder checks."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import acs_income_universe, puf_support
from microcosm.build.us_runtime.battery_bindings import us_declared_thresholds
from microcosm.build.us_runtime.dependent_drawn_income import (
    us_dependent_drawn_income_gate,
)
from microcosm.build.us_runtime.retirement_contributions import (
    US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    spine_source_id_column,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.build.us_runtime.unit_placement import TAX_UNIT_ROLE_COLUMN
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_gate_shadow import load_us_gate_tool
from test_support.microcosm_build.us_national_gate_battery import (
    open_national_check_run,
)

BASE = "us_base_dependent_drawn_income"
NATIONAL = "us_national_dependent_drawn_income"
WAGES = "employment_income_before_lsr"
RENT = "rental_income"
TAX = "real_estate_taxes"
FLAG = "business_is_sstb"
TUITION = "qualified_tuition_expenses"
PREDICTED_AGAIN = {
    "traditional_ira_contributions_desired",
    "self_employed_pension_contributions_desired",
}


def _frame(
    survey=1, copies=1, *, weights=None, acs=False, support=True, missing=(), **values
):
    """One head, spouse and dependent per household, survey households first."""

    n = survey + copies
    ids = np.arange(1, n + 1)
    tables = {
        group: pd.DataFrame({f"{group}_id": ids}) for group in US_SCHEMA.group_entities
    }
    columns = (
        puf_support._PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS
        | puf_support.PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS
        | puf_support._PUF_TAX_DETAIL_ALL_MEMBER_PERSON_OUTPUTS
        | set(acs_income_universe.ACS_INCOME_UNIVERSE_INPUTS)
    )
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 3 * n + 1),
            **{
                US_SCHEMA.membership_column(group): np.repeat(ids, 3)
                for group in US_SCHEMA.group_entities
            },
            TAX_UNIT_ROLE_COLUMN: ["HEAD", b"spouse", "dependent"] * n,
            "age": [40, 41, 17] * n,
            **{
                col: False
                if col in acs_income_universe.ACS_INCOME_UNIVERSE_FLAG_INPUTS
                else 0.0
                for col in columns
            },
            **values,
        }
    )
    if support:
        rank = np.repeat([0] * survey + [1 + i % 2 for i in range(copies)], 3)
        person[support_clone_index_column("person")] = rank
        if acs:
            person[support_channel_column("person")] = "acs"
            person[spine_source_id_column("person")] = np.tile([10, 11, 12], n)
            person[support_source_id_column("person")] = np.tile([1, 2, 3], n)
        else:
            person[support_channel_column("person")] = np.where(
                rank, PUF_TAX_DETAIL_SUPPORT_CHANNEL, BASE_ASEC_SUPPORT_CHANNEL
            )
    tables["person"] = person.drop(columns=list(missing))
    mass = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    return Frame(
        tables,
        US_SCHEMA,
        {"person": Weights(np.repeat(mass, 3), WeightKind.DESIGN)},
    )


def _gate(frame, entry=BASE):
    result = us_dependent_drawn_income_gate(frame, **us_declared_thresholds(entry))
    json.dumps(result.details, allow_nan=False)
    for failure in result.failures:
        assert "microcosm#2105" in failure
        assert "exclu" not in failure.lower()
    return result


@pytest.mark.parametrize("entry", [BASE, NATIONAL])
def test_dependent_with_filer_amount_fails(entry):
    frame = _frame(weights=[1, 3], **{TAX: [0, 0, 0, 0, 0, 20]})
    result = _gate(frame, entry)
    assert not result.passed
    (message,) = result.failures
    assert (
        TAX in message and "1 record," in message and "60 weighted dollars" in message
    )
    assert result.details["filer_only"][TAX] == {
        "records": 1,
        "weighted_holders": 3,
        "weighted_dollars": 60,
        "weighted_absolute_dollars": 60,
    }


def test_national_run_records_the_real_failure_without_stopping_at_this_stage(tmp_path):
    release = load_us_gate_tool("national")
    stage = "national.dependent_drawn_income"
    frame = _frame(**{TAX: [0] * 5 + [20]})
    with open_national_check_run(release, tmp_path, at_stage=stage):
        checked = release._national_waiting_check(
            stage, release.EvidenceContext(frame=frame), degraded=False
        )
        assert checked.blocks
        assert checked.verdict.failures == _gate(frame, NATIONAL).failures


@pytest.mark.parametrize(
    "holder", [2, 3, 4], ids=["survey-dependent", "head", "spouse"]
)
def test_survey_dependent_and_copied_filers_may_hold_property_tax(holder):
    tax = np.zeros(6)
    tax[holder] = 20
    result = _gate(_frame(**{TAX: tax}))
    assert result.passed
    assert result.details["filer_only"][TAX]["records"] == 0


def test_flag_on_a_dependent_fails():
    result = _gate(_frame(weights=[1, 4], **{FLAG: [False] * 5 + [True]}))
    assert not result.passed
    assert FLAG in result.failures[0]
    detail = result.details["filer_only"][FLAG]
    assert detail["records"] == 1 and detail["weighted_holders"] == 4
    assert detail["weighted_dollars"] == 0


def test_zero_weight_holder_still_fails():
    result = _gate(_frame(weights=[1, 0], **{TAX: [0] * 5 + [1]}))
    assert not result.passed
    assert (
        "1 record," in result.failures[0] and "0 weighted dollars" in result.failures[0]
    )


def test_dependents_keep_wages_and_tuition():
    result = _gate(_frame(**{WAGES: [100, 0, 5, 900, 0, 5], TUITION: [0] * 5 + [50]}))
    assert result.passed
    levels = result.details["survey_held"][WAGES]
    assert levels["ratio"] == 1 and not levels["judged"]
    assert levels["tax_file"]["weighted_dollars"] == 5
    assert TUITION not in result.details["filer_only"]
    assert TUITION not in result.details["survey_held"]
    assert TUITION not in result.details["acs_under_age"]


@pytest.mark.parametrize("entry", [BASE, NATIONAL])
@pytest.mark.parametrize("amount, passed", [(1999, True), (2000, True), (2001, False)])
def test_ratio_limit(entry, amount, passed):
    # Neither filer's income enters either half of the comparison.
    wages = [8000, 9000, 1000] + [0, 0, amount] * 100
    result = _gate(_frame(copies=100, **{WAGES: wages}), entry)
    assert result.passed is passed
    levels = result.details["survey_held"][WAGES]
    assert levels["judged"] and levels["ratio"] == pytest.approx(amount / 1000)
    if not passed:
        (message,) = result.failures
        assert WAGES in message and "100 records" in message
        assert "200100 weighted dollars" in message and "ratio 2.001" in message


@pytest.mark.parametrize("column", sorted(PREDICTED_AGAIN))
@pytest.mark.parametrize("amount", [75, 1000])
def test_contributions_a_later_step_predicts_are_reported(column, amount):
    """The contributions step runs after placement and predicts these columns
    on the copies of CPS records, so a dependent there may hold them."""

    assert column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
    amounts = [0, 0, 100] + [0, 0, amount] * 100
    result = _gate(_frame(copies=100, **{column: amounts}))
    assert result.passed
    assert result.details["filer_only"][column]["records"] == 0
    assert column not in result.details["survey_held"]
    assert column not in result.details["filer_only_on_survey_dependents"]
    levels = result.details["predicted_contributions"][column]
    assert levels["ratio"] == amount / 100
    assert levels["tax_file"]["records"] == 100


@pytest.mark.parametrize("column", sorted(PREDICTED_AGAIN))
@pytest.mark.parametrize("holder", [5, 8], ids=["copy", "tail"])
def test_contribution_on_a_copied_acs_dependent_fails(column, holder):
    """The contributions step skips ACS records, so nothing writes one there."""

    result = _gate(_frame(1, 2, acs=True, **{column: 500 * (np.arange(9) == holder)}))
    assert not result.passed
    (message,) = result.failures
    assert column in message and "1 record," in message


@pytest.mark.parametrize("column", sorted(PREDICTED_AGAIN))
def test_acs_records_stay_out_of_the_contributions_ratio(column):
    # Households: CPS survey, ACS survey, CPS copy, ACS copy. Together the
    # copies' dependents hold 1.25 times the survey's.
    person_columns = {
        support_channel_column("person"): np.repeat(["asec", "acs"] * 2, 3),
        spine_source_id_column("person"): np.tile([10, 11, 12, 20, 21, 22], 2),
        support_source_id_column("person"): np.tile([1, 2, 3, 4, 5, 6], 2),
    }
    frame = _frame(
        2, 2, acs=True, **{column: [0, 0, 100, 0, 0, 100, 0, 0, 250, 0, 0, 0]}
    )
    frame = frame.with_columns("person", **person_columns)
    result = _gate(frame)
    assert result.passed
    levels = result.details["predicted_contributions"][column]
    assert levels["ratio"] == 2.5
    assert levels["survey"]["dependents"] == levels["tax_file"]["dependents"] == 1


def test_filer_only_amounts_on_survey_dependents_are_reported():
    result = _gate(_frame(weights=[3, 1], **{TAX: [0, 0, 20, 0, 0, 0]}))
    assert result.passed
    assert result.details["filer_only_on_survey_dependents"] == {
        TAX: {
            "records": 1,
            "weighted_holders": 3,
            "weighted_dollars": 60,
            "weighted_absolute_dollars": 60,
        }
    }


@pytest.mark.parametrize(
    "survey, copied, listed", [(20, 20_000, True), (0, 5, True), (20, 40, False)]
)
def test_a_thin_column_over_the_limit_is_listed(survey, copied, listed):
    alimony = [0, 0, survey] + [0, 0, copied] * 30
    result = _gate(_frame(copies=30, alimony_income=alimony))
    assert result.passed
    assert result.details["over_limit_with_too_few_holders"] == (
        ["alimony_income"] if listed else []
    )


@pytest.mark.parametrize("holders", [99, 100])
@pytest.mark.parametrize("baseline", [0, 1])
def test_minimum_counts_only_nonzero_tax_file_dependents(holders, baseline):
    values = [0, 0, baseline] + [0, 0, -9] * holders + [0, 0, 0] * 10
    result = _gate(_frame(copies=holders + 10, **{RENT: values}))
    assert result.passed is (holders == 99)
    levels = result.details["survey_held"][RENT]
    assert levels["judged"] is (holders == 100)
    assert levels["tax_file"]["records"] == holders
    if not baseline:
        assert levels["ratio"] is None
        if holders == 100:
            assert "zero survey level" in result.failures[0]


def test_weighted_absolute_dollars_include_nonholders():
    # Survey (2*5 + 30) / 8 = 5. Each copied block (4*20 + 10) / 6 = 15.
    # Without weights the ratio is (20 + 10) / (5 + 30), which passes.
    values = [0, 0, -5, 0, 0, 30, 0, 0, 0] + [0, 0, -20, 0, 0, 10, 0, 0, 0] * 50
    frame = _frame(3, 150, weights=[2, 1, 5] + [4, 1, 1] * 50, **{RENT: values})
    result = _gate(frame)
    assert not result.passed
    levels = result.details["survey_held"][RENT]
    assert levels["ratio"] == 3
    assert levels["survey"] == {
        "records": 2,
        "weighted_holders": 3,
        "weighted_dollars": 20,
        "weighted_absolute_dollars": 40,
        "dependents": 3,
        "weighted_dependents": 8,
        "per_dependent": 5,
    }
    assert levels["tax_file"] == {
        "records": 100,
        "weighted_holders": 250,
        "weighted_dollars": -3500,
        "weighted_absolute_dollars": 4500,
        "dependents": 150,
        "weighted_dependents": 300,
        "per_dependent": 15,
    }


@pytest.mark.parametrize("holder", [2, 5, 8], ids=["original", "copy", "tail"])
@pytest.mark.parametrize("age", [14, 15])
def test_acs_loss_at_age_boundary(holder, age):
    losses = np.zeros(9)
    losses[holder] = -8
    frame = _frame(
        1, 2, acs=True, age=[40, 41, age] * 3, weights=[2, 3, 4], **{RENT: losses}
    )
    result = _gate(frame)
    assert result.passed is (age == 15)
    detail = result.details["acs_under_age"][RENT]
    assert detail["records"] == int(age == 14)
    if age == 14:
        assert RENT in result.failures[0]
        assert detail["weighted_dollars"] == {2: -16, 5: -24, 8: -32}[holder]


def test_blank_acs_wages_and_flags_are_counted():
    wages = pd.array([1, 0, pd.NA, 2, 0, pd.NA], dtype="Float64")
    flags = pd.array([False, False, pd.NA, False, False, pd.NA], dtype="boolean")
    frame = _frame(acs=True, age=[40, 41, 14] * 2, **{WAGES: wages, FLAG: flags})
    result = _gate(frame)
    assert result.passed
    assert result.details["acs_under_age"][WAGES]["blanks"] == 2
    assert result.details["acs_under_age"][FLAG]["blanks"] == 1
    assert pd.isna(frame.table("person")[WAGES].iloc[2])


@pytest.mark.parametrize("holder, passed", [(2, True), (5, False)])
def test_acs_childs_flag_is_read_on_the_copies_only(holder, passed):
    """The QBI step gives the survey half the engine's default flags."""

    flags = np.arange(6) == holder
    result = _gate(
        _frame(acs=True, age=[40, 41, 14] * 2, rental_income_would_be_qualified=flags)
    )
    assert result.passed is passed


def test_acs_head_and_copied_child_flag_are_checked_even_when_part_one_fails():
    result = _gate(
        _frame(
            acs=True,
            age=[40, 41, 12, 14, 41, 17],
            **{
                FLAG: [False, False, False, True, False, False],
                WAGES: [0, 0, 0, 7, 0, 0],
                TAX: [0] * 5 + [1],
            },
        )
    )
    assert not result.passed
    assert {message.split()[0] for message in result.failures} == {FLAG, WAGES, TAX}
    assert set(result.details["acs_under_age"]) == set(
        acs_income_universe.ACS_INCOME_UNIVERSE_INPUTS
    )
    assert (
        set(result.details["filer_only"])
        == puf_support._PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS
    )
    assert (
        set(result.details["survey_held"])
        == puf_support.PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS
    )
    assert set(result.details["predicted_contributions"]) == PREDICTED_AGAIN


def test_copied_survey_child_headed_units_are_reported_once():
    frame = _frame(
        1,
        2,
        weights=[1, 3, 2],
        age=[14, 16, 12] * 3,
        **{WAGES: [99, 0, 0, 10, 15, 0, 0, 0, 0], RENT: [0, 0, 0, -25, 0, 0, 0, 0, 0]},
    )
    result = _gate(frame)
    assert result.passed
    report = result.details["copied_child_headed_units"]
    assert report["units"] == 1
    assert report["columns"][WAGES]["units"] == 1
    assert report["columns"][WAGES]["weighted_dollars"] == 75
    assert report["columns"][RENT]["weighted_dollars"] == -75


@pytest.mark.parametrize(
    "column",
    [TAX_UNIT_ROLE_COLUMN, "age", TAX, WAGES, *sorted(PREDICTED_AGAIN)],
)
def test_missing_column_fails_by_name(column):
    result = _gate(_frame(missing=[column]))
    assert not result.passed
    assert column in result.failures[0]


@pytest.mark.parametrize("age, passed", [(14, False), (15, True)])
def test_acs_income_columns_are_needed_only_for_an_acs_child(age, passed):
    frame = _frame(acs=True, age=[40, 41, age] * 2, missing=["strike_benefits"])
    result = _gate(frame)
    assert result.passed is passed
    if not passed:
        assert "strike_benefits" in result.failures[0]


def test_a_base_passes_before_its_education_step():
    """Both base paths check holders, then write educational assistance."""

    frame = _frame(age=[40, 41, 12] * 2, missing=["educational_assistance"])
    result = _gate(frame)
    assert result.passed and result.details["judged"]
    assert "educational_assistance" not in result.details["acs_under_age"]


@pytest.mark.parametrize("role", ["GUEST", None])
def test_unknown_or_absent_role_fails(role):
    result = _gate(_frame(**{TAX_UNIT_ROLE_COLUMN: ["HEAD", "SPOUSE", role] * 2}))
    assert not result.passed
    assert TAX_UNIT_ROLE_COLUMN in result.failures[0]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_missing_or_nonfinite_age_and_weight_fail(monkeypatch, bad):
    result = _gate(_frame(age=[40, 41, 17, 40, bad, 17]))
    assert not result.passed and "age" in result.failures[0]
    # A typed weight vector would reject the bad value before the check.
    frame = _frame()
    monkeypatch.setattr(
        Frame,
        "resolve_weights",
        lambda self, entity: SimpleNamespace(values=[bad] + [1] * 5),
    )
    result = _gate(frame)
    assert not result.passed and "person_weight" in result.failures[0]


@pytest.mark.parametrize("kwargs", [{"survey": 0}, {"copies": 0}, {"support": False}])
def test_no_comparison_without_two_halves(kwargs):
    result = _gate(_frame(**kwargs, missing=[TAX, "age"]))
    assert result.passed and not result.details["judged"]
    assert result.details["reason"]


def test_new_filer_column_is_checked(monkeypatch):
    monkeypatch.setattr(
        puf_support,
        "_PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS",
        puf_support._PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS
        | {"another_return_amount"},
    )
    result = _gate(_frame(another_return_amount=[0] * 5 + [-2]))
    assert not result.passed
    assert "another_return_amount" in result.failures[0]
