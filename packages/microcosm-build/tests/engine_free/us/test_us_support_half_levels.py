"""Made-up support halves through the real check, with both entries' numbers."""

import json
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.battery_bindings import us_declared_thresholds
from microcosm.build.us_runtime.support_half_levels import us_support_half_levels_gate
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    support_channel_column,
    support_clone_index_column,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

PREDICTED = "child_support_received"
ENERGY = "spm_unit_energy_subsidy"
BASE = "us_base_support_half_levels"
NATIONAL = "us_national_support_half_levels"
#: The fewest copies with an amount on which either entry judges a column.
FLOOR = 250


def _frame(
    survey, copies, *, weights=None, entity="person", column=PREDICTED, roles=True
):
    amounts = np.array([*survey, *copies], dtype=float)
    ids = np.arange(1, len(amounts) + 1)
    tables = {
        group: pd.DataFrame({f"{group}_id": ids}) for group in US_SCHEMA.group_entities
    }
    # Two people per unit on the SPM fixture, with separate person weights.
    membership = ids if entity == "person" else np.repeat(ids, 2)
    tables["person"] = pd.DataFrame(
        {
            "person_id": np.arange(1, len(membership) + 1),
            **{
                US_SCHEMA.membership_column(g): membership
                for g in US_SCHEMA.group_entities
            },
        }
    )
    table = tables[entity]
    table[column] = amounts
    if roles:
        clone = np.zeros(len(amounts), dtype=int)
        clone[len(survey) :] = 1 + np.arange(len(copies)) % 2
        table[support_clone_index_column(entity)] = clone
        table[support_channel_column(entity)] = np.where(
            clone, PUF_TAX_DETAIL_SUPPORT_CHANNEL, BASE_ASEC_SUPPORT_CHANNEL
        )
    if weights is None:
        weights = np.ones(len(ids))
    vectors = {entity: Weights(np.asarray(weights, dtype=float), WeightKind.DESIGN)}
    if entity != "person":
        vectors["person"] = Weights(np.ones(len(membership)), WeightKind.DESIGN)
    return Frame(tables, US_SCHEMA, vectors)


def _gate(frame, *columns, entry=NATIONAL):
    columns = columns or (PREDICTED,)
    parameters = us_declared_thresholds(entry)
    assert set(columns) <= set(parameters["columns"])
    return us_support_half_levels_gate(frame, **{**parameters, "columns": columns})


@pytest.mark.parametrize("entry", [BASE, NATIONAL])
def test_repeated_amount_fails_and_explains_the_prediction(entry):
    result = _gate(_frame([10] * FLOOR, [80] * FLOOR), entry=entry)
    assert not result.passed
    (message,) = result.failures
    assert PREDICTED in message
    assert "tax-file per head 80," in message
    assert "survey per head 10," in message
    assert "ratio 8 " in message
    assert "copied one amount to many records" in message
    assert "exclu" not in message.lower()
    assert result.details["columns"][PREDICTED]["tax_file_modal_share"] == 1


def test_a_high_level_fails_without_a_repeated_amount():
    # The commonest amount's share is evidence only.
    result = _gate(_frame([10], np.arange(1_000, 1_000 + FLOOR)))
    assert not result.passed
    detail = result.details["columns"][PREDICTED]
    assert detail["tax_file_modal_share"] == 1 / FLOOR


@pytest.mark.parametrize("entity", US_SCHEMA.entities)
def test_a_column_is_judged_on_the_table_that_holds_it(entity):
    result = _gate(_frame([10], [80] * FLOOR, entity=entity))
    assert not result.passed
    assert result.details["columns"][PREDICTED]["entity"] == entity


@pytest.mark.parametrize(
    "ratio, passed", [(1, True), (4.999, True), (5, True), (5.001, False)]
)
@pytest.mark.parametrize("entry", [BASE, NATIONAL])
def test_strict_upper_limit(ratio, passed, entry):
    result = _gate(_frame([1_000], [round(1_000 * ratio)] * FLOOR), entry=entry)
    assert result.passed is passed
    detail = result.details["columns"][PREDICTED]
    assert detail["judged"]
    assert detail["ratio"] == pytest.approx(ratio)


def test_swapping_halves_turns_a_failure_into_a_reported_low_ratio():
    high, low = [80] * FLOOR, [10] * FLOOR
    assert not _gate(_frame(low, high)).passed
    result = _gate(_frame(high, low))
    assert result.passed
    assert result.details["columns"][PREDICTED]["ratio"] == 0.125


def test_no_copy_holders_is_not_judged():
    result = _gate(_frame([100], [0] * 2 * FLOOR))
    assert result.passed
    detail = result.details["columns"][PREDICTED]
    assert not detail["judged"]
    assert detail["tax_file_nonzero_rows"] == detail["ratio"] == 0
    assert detail["tax_file_modal_share"] is None


@pytest.mark.parametrize("entry", [BASE, NATIONAL])
@pytest.mark.parametrize("count", [FLOOR - 1, FLOOR])
def test_zero_survey_level_at_holder_minimum(count, entry):
    result = _gate(_frame([0], [1] * count + [0] * 20), entry=entry)
    assert result.passed is (count < FLOOR)
    detail = result.details["columns"][PREDICTED]
    assert detail["judged"] is (count == FLOOR)
    assert detail["tax_file_nonzero_rows"] == count
    assert detail["survey_nonzero_rows"] == detail["survey_per_head"] == 0
    assert detail["ratio"] is None
    if count == FLOOR:
        assert "zero survey level" in result.failures[0]
    json.dumps(result.details, allow_nan=False)


def test_survey_holders_do_not_count_towards_the_minimum():
    result = _gate(_frame([10], [80] * (FLOOR - 1)))
    assert result.passed
    detail = result.details["columns"][PREDICTED]
    assert not detail["judged"]
    assert detail["ratio"] == 8
    assert detail["survey_nonzero_rows"] == 1


def test_signed_amounts_and_weighted_mode_on_the_owning_spm_table():
    frame = _frame(
        [-5, 30, 0],
        [10, 10, -10, 40, 0, 90] * 50,
        weights=[2, 1, 5] + [1, 1, 4, 2, 2, 0] * 50,
        entity="spm_unit",
        column=ENERGY,
    )
    result = _gate(frame, ENERGY)
    assert result.passed
    # Survey (10 + 30) / 8. Copies (10 + 10 + 40 + 80) / 10 per block.
    # -10 holds 4 of the 8 units of holder weight. +10 occurs twice.
    # The net totals keep the signs: 30 - 10, and 10 + 10 - 40 + 80 per block.
    assert result.details["columns"][ENERGY] == {
        "entity": "spm_unit",
        "judged": True,
        "survey_total": 40,
        "tax_file_total": 7_000,
        "survey_net_total": 20,
        "tax_file_net_total": 3_000,
        "survey_per_head": 5,
        "tax_file_per_head": 14,
        "survey_nonzero_rows": 2,
        "tax_file_nonzero_rows": 250,
        "tax_file_modal_share": 0.5,
        "ratio": 2.8,
    }


def test_zero_weight_holder_counts_but_adds_no_mass():
    result = _gate(_frame([1], [6] * (FLOOR - 1) + [999], weights=[1] * FLOOR + [0]))
    assert not result.passed
    detail = result.details["columns"][PREDICTED]
    assert detail["tax_file_nonzero_rows"] == 250
    assert detail["tax_file_total"] == 1_494
    assert detail["ratio"] == 6
    assert detail["tax_file_modal_share"] == 1


@pytest.mark.parametrize(
    ("survey", "copies", "roles"),
    [([1], [], True), ([], [1] * FLOOR, True), ([10], [80] * FLOOR, False)],
)
def test_no_comparison_without_two_roles(survey, copies, roles):
    result = us_support_half_levels_gate(
        _frame(survey, copies, roles=roles), **us_declared_thresholds(NATIONAL)
    )
    assert result.passed
    assert all(not column["judged"] for column in result.details["columns"].values())


@pytest.mark.parametrize("fault", ["no support roles", "only one support half"])
@pytest.mark.parametrize(
    ("whole", "column", "broken", "unjudged"),
    [
        ("person", PREDICTED, "spm_unit", ENERGY),
        ("spm_unit", ENERGY, "person", PREDICTED),
    ],
)
def test_a_table_without_both_halves_fails_once_another_has_them(
    whole, column, broken, unjudged, fault
):
    frame = _frame([1], [1] * FLOOR, entity=whole, column=column)
    rows = len(frame.table(broken))
    added = {unjudged: np.ones(rows)}
    if fault == "only one support half":
        added[support_clone_index_column(broken)] = np.zeros(rows, dtype=int)
        added[support_channel_column(broken)] = [BASE_ASEC_SUPPORT_CHANNEL] * rows
    result = _gate(frame.with_columns(broken, **added), column, unjudged)
    assert not result.passed
    (message,) = result.failures
    assert message.startswith(f"{unjudged}: {fault} on the {broken} table")
    assert result.details["columns"][column]["judged"]
    assert not result.details["columns"][unjudged]["judged"]


def test_roles_that_disagree_raise():
    frame = _frame([10], [80] * FLOOR)
    frame = frame.with_columns(
        "person",
        **{support_channel_column("person"): [BASE_ASEC_SUPPORT_CHANNEL] * (FLOOR + 1)},
    )
    with pytest.raises(ValueError, match="are inconsistent"):
        _gate(frame)


@pytest.mark.parametrize("entry", [BASE, NATIONAL])
def test_complete_entry_reports_all_columns_and_collects_failures(entry):
    parameters = us_declared_thresholds(entry)
    # The prior-year fit drops the formula-owned wage output. The national
    # build predicts the two premiums, so the base may lack them.
    absent = {"employment_income_last_year"}
    if entry == BASE:
        absent.update(
            {
                "other_health_insurance_premiums",
                "health_insurance_premiums_without_medicare_part_b",
            }
        )
    assert set(parameters["optional_columns"]) == absent
    frame = _frame([1], [6] * FLOOR)
    frame = frame.with_columns(
        "person",
        **{
            name: np.ones(FLOOR + 1)
            for name in parameters["columns"]
            if name not in absent and name != PREDICTED
        },
    )
    frame = frame.with_columns("person", disability_benefits=[1] + [7] * FLOOR)
    result = us_support_half_levels_gate(frame, **parameters)
    assert not result.passed
    assert set(result.details["columns"]) == set(parameters["columns"])
    assert {line.split(":")[0] for line in result.failures} == {
        PREDICTED,
        "disability_benefits",
    }
    assert all(not result.details["columns"][name]["judged"] for name in absent)


def test_missing_required_column_fails_and_only_base_allows_absent_premiums():
    frame = _frame([1], [1] * FLOOR)
    missing = _gate(frame, ENERGY)
    assert not missing.passed and ENERGY in missing.failures[0]
    premium = "other_health_insurance_premiums"
    assert not _gate(frame, premium).passed
    optional = _gate(frame, premium, entry=BASE)
    assert optional.passed
    assert not optional.details["columns"][premium]["judged"]
    high = _frame([1], [6] * FLOOR, column=premium)
    assert not _gate(high, premium, entry=BASE).passed


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("half", ["survey", "copies"])
@pytest.mark.parametrize("copies", [1, FLOOR])
def test_invalid_amount_fails_on_either_half_and_below_the_minimum(half, bad, copies):
    survey, predicted = [1, 1], [6] * copies
    (survey if half == "survey" else predicted)[0] = bad
    result = _gate(_frame(survey, predicted))
    assert not result.passed
    (message,) = result.failures
    assert message == f"{PREDICTED}: missing or non-finite amount."


@pytest.mark.parametrize(
    "values",
    [
        pd.array([1, pd.NA] + [1] * FLOOR, dtype="Int64"),
        pd.array(["1", "unknown"] + ["1"] * FLOOR, dtype=object),
    ],
    ids=["nullable", "text"],
)
def test_an_amount_that_is_no_number_is_not_read_as_zero(values):
    frame = _frame([1, 1], [1] * FLOOR).with_columns("person", **{PREDICTED: values})
    result = _gate(frame)
    assert not result.passed
    assert result.failures == (f"{PREDICTED}: missing or non-finite amount.",)


@pytest.mark.parametrize("half", ["survey", "copies"])
def test_a_half_without_weight_fails(half):
    weights = [0] + [1] * FLOOR if half == "survey" else [1] + [0] * FLOOR
    result = _gate(_frame([10], [80] * FLOOR, weights=weights))
    assert not result.passed
    (message,) = result.failures
    assert message.startswith(PREDICTED) and "no positive weight" in message


@pytest.mark.parametrize("half", ["survey", "copies"])
@pytest.mark.parametrize("bad", [None, np.nan, np.inf])
def test_invalid_weight_names_the_column(monkeypatch, bad, half):
    # Typed Weights rejects invalid vectors before the gate can see them.
    def resolve_weights(self, entity):
        if bad is None:
            raise ValueError("no weights")
        values = [bad, 1] if half == "survey" else [1, bad]
        return SimpleNamespace(values=np.array(values))

    frame = _frame([1], [1])
    monkeypatch.setattr(Frame, "resolve_weights", resolve_weights)
    result = _gate(frame)
    assert not result.passed
    assert PREDICTED in result.failures[0] and "weight" in result.failures[0]


def test_both_entries_cover_every_survey_to_support_prediction():
    package = files("microcosm.build.us")
    stages = json.loads(package.joinpath("source_stages.json").read_text())["stages"]
    checks = json.loads(package.joinpath("checks.json").read_text())["checks"]
    # Account for the non-model outputs of mixed stages explicitly so a new
    # output even on one of these stages requires review.
    other_outputs = {
        "prior_year_income": {"previous_year_income_available"},  # linkage flag
        "retirement_contributions": {
            "traditional_ira_contributions_desired",
            "self_employed_pension_contributions_desired",
        },
        "retirement_distributions": {  # direct ASEC copy and tax-file amount
            "tax_exempt_ira_distributions",
            "taxable_ira_distributions",
        },
        "acs_rent": {  # drawn from the ACS; the tax file gives its own property tax
            "pre_subsidy_rent",
            "real_estate_taxes",
            "spm_unit_tenure_type",
            "tenure_type",
        },
        "other_health_insurance_premiums": {  # final deterministic attribution
            "health_insurance_premiums",
            "is_self_employed",
        },
    }
    predicted = set()
    for stage in stages:
        if stage["stage"].endswith("_to_puf_support") or any(
            op["kind"].endswith("_to_puf_support") for op in stage["operations"]
        ):
            outputs = set(stage["outputs"])
            other = other_outputs.get(stage["stage"], set())
            assert other <= outputs
            predicted.update(outputs - other)
    for entry, part in [(BASE, "base"), (NATIONAL, "national")]:
        check = next(check for check in checks if check["id"] == entry)
        assert check["stage"] == f"{part}.support_half_levels"
        assert check["criticality"] == "release_blocking"
        assert check["check"] == "us_support_half_levels"
        parameters = us_declared_thresholds(entry)
        assert len(parameters["columns"]) == len(predicted) == 20
        assert set(parameters["columns"]) == predicted
        assert parameters["max_ratio"] == 5
        assert parameters["min_tax_file_rows"] == FLOOR
