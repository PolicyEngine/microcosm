"""Small returns with known limits and weights for the premium pass."""

from __future__ import annotations

import json
from importlib.resources import files

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.other_health_insurance as health
from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime.puf_support import (
    PUF_SE_HEALTH_DEDUCTION,
    clone_us_frame_for_puf_support,
)
from microcosm.build.us_runtime.se_health_placement import EARNED_INCOME_LIMIT
from test_support.microcosm_build.us_other_health_insurance import (
    _FLAG_OUTPUT,
    _OTHER,
    _PREMIUMS_OUTPUT,
    _REPORTED,
    _frame,
    _ZeroPremiumEngine,
)


def _people(limits, **inputs):
    ids = np.arange(1, len(limits) + 1)
    return pd.DataFrame(
        {
            "person_id": ids,
            "person_tax_unit_id": ids,
            "person_support_channel": "puf_tax_detail",
            "tax_unit_role_input": "HEAD",
            "age": 40,
            "social_security_disability": 0,
            "has_esi": False,
            "self_employment_income_before_lsr": np.asarray(limits) + 100,
            "sstb_self_employment_income_before_lsr": 0,
            "farm_operations_income": 0,
            "partnership_self_employment_net_earnings": 0,
            EARNED_INCOME_LIMIT: limits,
            _REPORTED: 789,
            _OTHER: 321,
            **inputs,
        }
    )


def _returns(amounts, weights=1, status="SINGLE"):
    return pd.DataFrame(
        {
            "tax_unit_id": np.arange(1, len(amounts) + 1),
            "filing_status_input": status,
            "tax_unit_weight": weights,
            PUF_SE_HEALTH_DEDUCTION: amounts,
        }
    )


def _place(person, units, seed=31):
    receipt = {}
    result = health.attribute_us_se_health_premiums(
        person, tax_unit=units, seed=seed, receipt=receipt
    )
    pd.testing.assert_frame_equal(
        result[[_REPORTED, _OTHER]], person[[_REPORTED, _OTHER]]
    )
    assert set(receipt) == {"asec", "puf_tax_detail"}
    json.dumps(receipt, allow_nan=False)
    return result.set_index("person_id").sort_index(), receipt


def _counts(returns, dollars):
    return {"weighted_returns": returns, "weighted_dollars": dollars}


def test_keeps_one_eligible_holder_per_return_and_ignores_dependents():
    person = _people(
        [1000, 2000, 3000, 1500, 2000, 4000, 2000, 2000],
        person_tax_unit_id=[1, 1, 1, 2, 2, 3, 4, 4],
        tax_unit_role_input=[
            "HEAD",
            "SPOUSE",
            "DEPENDENT",
            "HEAD",
            "SPOUSE",
            "HEAD",
            "SPOUSE",
            "HEAD",
        ],
        has_esi=[0, 0, 1, 0, 1, 0, 0, 0],
    )
    units = _returns([100, 200, 0, 350], status=["JOINT", "JOINT", "SINGLE", "JOINT"])
    result, receipt = _place(person, units)
    # A covered dependent leaves both filers eligible. A covered spouse
    # bars both. Only the empty single return can take the displaced 200.
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 100, 0, 0, 0, 200, 350, 0]
    assert receipt["puf_tax_detail"]["usable_as_drawn"] == _counts(2, 450)
    assert receipt["puf_tax_detail"]["moved"] == _counts(1, 200)
    other, other_receipt = _place(person.iloc[::-1], units.iloc[::-1])
    pd.testing.assert_frame_equal(other, result)
    assert other_receipt == receipt


def test_weighted_rank_splits_returns_and_conserves_both_totals():
    # Two units of 100 and one of 400 supply three unit-weight recipients.
    person = _people([50, 1, 3000, 1000, 2000, 500])
    units = _returns([100, 400, 0, 0, 0, 500], [2, 1, 1, 1, 1, 2])
    result, receipt = _place(person, units)
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 400, 100, 100, 500]
    evidence = receipt["puf_tax_detail"]
    assert evidence == {
        "drawn": _counts(5, 1600),
        "usable_as_drawn": _counts(2, 1000),
        "moved": _counts(3, 600),
        "not_placed": _counts(0, 0),
        "held": _counts(5, 1600),
        "excess_weighted_returns": 0,
    }
    # A receiver of weight two straddles the two donor amounts.
    result, receipt = _place(
        _people([50, 1, 3000, 1000]), _returns([100, 400, 0, 0], [2, 1, 2, 1])
    )
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 250, 100]
    assert receipt["puf_tax_detail"]["held"] == pytest.approx(_counts(3, 600), rel=0.01)


def test_insufficient_earnings_cap_and_unplaced_weight():
    person = _people([100, 400, 700])
    result, receipt = _place(person, _returns([2000, 0, 0], [3, 1, 1]))
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 400, 700]
    evidence = receipt["puf_tax_detail"]
    assert evidence["not_placed"] == _counts(1, 4900)
    assert evidence["moved"] == _counts(2, 1100)
    result, receipt = _place(person, _returns([2000, 500, 701]))
    assert not result[_PREMIUMS_OUTPUT].any()
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(3, 3201)


def test_spare_capacity_keeps_the_weighted_dollars():
    result, receipt = _place(_people([0, 50, 150]), _returns([100, 0, 0], [2, 1, 1]))
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 50, 150]
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(0, 0)


@pytest.mark.parametrize("edge", [25000, 50000, 100000, 200000, 500000])
def test_income_bands_start_at_the_boundary(edge):
    # Use non-wage income to put one receiver just below the donor's band.
    person = _people(
        [0, 1000, 1000],
        employment_income_before_lsr=[edge - 100, edge - 1101, edge - 1101],
        taxable_interest_income=[0, 0, 1],
    )
    for seed in range(8):
        result, _ = _place(person, _returns([100, 0, 0]), seed)
        assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 100]


def test_neighbor_before_pooling_and_each_groups_first_claim():
    person = _people(
        [0, 1000, 1000, 1000],
        employment_income_before_lsr=[0, 30000, 0, 150000],
    )
    units = _returns([100, 0, 0, 0], status=["JOINT", "JOINT", "SINGLE", "JOINT"])
    result, _ = _place(person, units)
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 100, 0, 0]
    # A second donor claims the neighboring receiver first.
    person.loc[3, "employment_income_before_lsr"] = 30000
    units.loc[3, PUF_SE_HEALTH_DEDUCTION] = 1200
    result, _ = _place(person, units)
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 1000, 100, 0]


def test_receivers_are_random_by_key_and_seed():
    person = _people([0, 0] + [1000] * 8)
    units = _returns([500, 100] + [0] * 8)
    first, evidence = _place(person, units)
    second, _ = _place(person, units)
    reversed_rows, reversed_evidence = _place(person.iloc[::-1], units.iloc[::-1])
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first, reversed_rows)
    assert evidence == reversed_evidence
    different, _ = _place(person, units, seed=79)
    assert not first.equals(different)
    assert first.loc[first[_PREMIUMS_OUTPUT] > 0, _PREMIUMS_OUTPUT].tolist() == [
        100,
        500,
    ]


def test_medicare_and_business_rules_apply_to_both_halves():
    person = _people(
        [900] * 12,
        person_support_channel=["asec"] * 6 + ["puf_tax_detail"] * 6,
        age=[40, 40, 40, 65, 40, 40] * 2,
        social_security_disability=[0, 0, 0, 0, 1, 0] * 2,
        self_employment_income_before_lsr=[-5000, -5000, 100, 1000, 1000, 0] * 2,
        sstb_self_employment_income_before_lsr=[0, 0, -101, 0, 0, 1500] * 2,
        farm_operations_income=[1100, 0, 0, 0, 0, 0] * 2,
        partnership_self_employment_net_earnings=[0, 1200, 0, 0, 0, 0] * 2,
    )
    result, receipt = _place(person, _returns([0] * 6 + [100] * 6))
    assert result[_FLAG_OUTPUT].tolist() == [True, True, False, True, True, True] * 2
    assert result[_PREMIUMS_OUTPUT].tolist() == [
        789,
        789,
        0,
        0,
        0,
        789,
        100,
        100,
        0,
        0,
        0,
        100,
    ]
    assert receipt["asec"]["held"] == _counts(3, 2367)
    assert receipt["asec"]["drawn"] == _counts(0, 0)
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(3, 300)


def test_medical_and_medicaid_fallback_changes_only_for_a_holder():
    person = _people(
        [800] * 5,
        person_support_channel=[
            "asec",
            "asec",
            "puf_tax_detail",
            "puf_tax_detail",
            "puf_tax_detail",
        ],
        age=[30, 65, 40, 40, 70],
    )
    result, _ = _place(person, _returns([0, 0, 0, 300, 0]))
    direct = result[_PREMIUMS_OUTPUT].to_numpy()
    assert direct.tolist() == [789, 0, 0, 300, 0]
    for part_b in (150, 200):
        fallback = person[_REPORTED] + np.where(person["age"] >= 65, part_b, 0)
        medical = np.where(direct > 0, direct, fallback)
        np.testing.assert_array_equal(medical - fallback, [0, 0, 0, -489, 0])


def test_stage_uses_engine_limit_and_removes_build_column(monkeypatch):
    frame = clone_us_frame_for_puf_support(_frame())
    with pytest.raises(SourceRuntimeError, match=PUF_SE_HEALTH_DEDUCTION):
        health.with_us_se_health_inputs(frame, seed=0, time_period=2024)
    # Schedule C of 20,000, no wage cap binding, pension of 500.
    limit = 20_000 - 20_000 * 0.9235 * 0.153 / 2 - 500
    assert limit == pytest.approx(18087.045)
    frame = frame.with_columns(
        "tax_unit", puf_se_health_deduction=np.r_[np.zeros(10), 19_000, np.zeros(9)]
    ).with_columns("person", self_employed_pension_contributions_desired=500.0)

    class LimitEngine(_ZeroPremiumEngine):
        def calculate_variables(self, simulation, frame, variables, period):
            assert variables == [EARNED_INCOME_LIMIT]
            assert PUF_SE_HEALTH_DEDUCTION not in frame.table("tax_unit")
            assert period == 2024
            return {
                EARNED_INCOME_LIMIT: np.where(
                    frame.person.self_employment_income_before_lsr > 0, limit, 0
                )
            }

    monkeypatch.setattr(health, "PolicyEngineUSEngine", LimitEngine)
    result, receipt = health.with_us_se_health_inputs(
        frame, seed=4, time_period=2024, maximum_microsim_batch_size=3
    )
    assert PUF_SE_HEALTH_DEDUCTION in frame.table("tax_unit")
    assert all(
        PUF_SE_HEALTH_DEDUCTION not in result.table(entity)
        for entity in result.entities
    )
    assert EARNED_INCOME_LIMIT not in result.person
    assert result.person[_PREMIUMS_OUTPUT].iloc[15] == pytest.approx(limit)
    assert receipt["puf_tax_detail"]["not_placed"]["weighted_dollars"] == pytest.approx(
        (19000 - limit) / 2
    )
    assert receipt["asec"]["held"] == _counts(0.5, 1500)
    # The release gate must accept a tax premium different from the report.
    result = result.with_columns("person", **{_OTHER: result.person[_REPORTED]})
    assert health.us_other_health_insurance_signal_gate(result).passed
    changed = result.person.copy()
    changed.loc[changed.index[15], "has_esi"] = True
    assert not health.us_other_health_insurance_signal_gate(
        result.replace_tables(person=changed)
    ).passed


def test_operation_schema_exactly_matches_live_keys():
    operation = health.us_other_health_insurance_stage_spec().operations[1]
    schema = json.loads(
        files("microcosm.build.spec_engine")
        .joinpath("schema/sources.schema.json")
        .read_text()
    )
    blocks = schema["$defs"]["source_parameter_record"]["oneOf"]
    matching = [
        block
        for block in blocks
        if block.get("properties", {}).get("kind", {}).get("const") == operation.kind
    ]
    assert len(matching) == 1
    block = matching[0]
    assert (
        set(block["properties"])
        == set(block["required"])
        == {"kind", *operation.parameters}
    )


def test_weighted_draw_can_replace_the_last_return_and_reports_rounding():
    for seed in range(5):
        result, receipt = _place(
            _people([0, 500, 600]), _returns([100, 0, 0], [2, 1, 2]), seed
        )
        assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 100]
        assert receipt["puf_tax_detail"]["held"] == _counts(2, 200)
    # An indivisible return of weight three is closer to two than zero.
    _, receipt = _place(_people([0, 600]), _returns([100, 0], [2, 3]))
    assert receipt["puf_tax_detail"]["held"] == _counts(3, 200)
    assert receipt["puf_tax_detail"]["excess_weighted_returns"] == 1


def test_refit_export_refuses_unconsumed_draw_even_without_source_checks(monkeypatch):
    from microcosm.build.us_runtime import l0_refit_export

    frame = _frame().with_columns("tax_unit", puf_se_health_deduction=100)
    monkeypatch.setattr(l0_refit_export, "load_us_frame", lambda _: frame)
    with pytest.raises(ValueError, match="premium placement"):
        l0_refit_export.export_us_l0_refit_h5(
            base_h5="base",
            weights_npz="weights",
            output_h5="result",
            require_source_columns=False,
        )
