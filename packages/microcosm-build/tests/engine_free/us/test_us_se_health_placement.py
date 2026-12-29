"""Small returns with known limits and weights for the premium pass."""

from __future__ import annotations

import json
from fractions import Fraction
from importlib.resources import files
from itertools import accumulate

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.other_health_insurance as health
import microcosm.build.us_runtime.se_health_placement as placement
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


def test_weighted_stretches_split_returns_and_conserve_both_totals():
    # Two units of 100 and one of 400 supply three unit-weight recipients.
    person = _people([49, 1, 3000, 1000, 2000, 500])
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
        _people([49, 1, 3000, 1000]), _returns([100, 400, 0, 0], [2, 1, 2, 1])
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
    result, receipt = _place(_people([100, 100, 100]), _returns([2000, 500, 701]))
    assert not result[_PREMIUMS_OUTPUT].any()
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(3, 3201)


def test_keep_at_least_half_and_displace_a_third():
    result, receipt = _place(
        _people([5000, 100, 100, 8000, 9000]),
        _returns([5001, 200, 300, 0, 0], [2, 1, 3, 3, 3]),
    )
    # The two caps free 102 dollars but no weight. Only one return moves.
    assert result[_PREMIUMS_OUTPUT].tolist() == [5000, 100, 0, 0, 300]
    evidence = receipt["puf_tax_detail"]
    assert evidence["usable_as_drawn"] == _counts(3, 10100)
    assert evidence["not_placed"] == _counts(0, 102)
    assert evidence["moved"] == _counts(3, 900)

    result, receipt = _place(_people([5000, 8000]), _returns([5001, 0]))
    assert result[_PREMIUMS_OUTPUT].tolist() == [5000, 0]
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(0, 1)


def test_proportional_fill_respects_weight_and_redistributes_at_limits():
    # With seed 31 the order is 6, 5, 4. The largest premium cannot grow.
    # The two smaller premiums have equal weighted dollars. Split 60 equally.
    units = _returns([400, 200, 100, 0, 0, 0, 160], [1, 1, 2, 2, 1, 1, 1])
    result, receipt = _place(_people([0, 0, 0, 300, 500, 500, 100]), units)
    np.testing.assert_allclose(result[_PREMIUMS_OUTPUT], [0, 0, 0, 115, 230, 400, 100])
    assert receipt["puf_tax_detail"]["held"] == pytest.approx(_counts(5, 960))
    result, _ = _place(_people([0, 0, 0, 300, 210, 500, 100]), units)
    np.testing.assert_allclose(result[_PREMIUMS_OUTPUT], [0, 0, 0, 125, 210, 400, 100])


def test_clipped_dollars_cannot_pile_up_on_one_large_business():
    result, receipt = _place(
        _people([0] * 100 + [100] * 99 + [1_000_000]),
        _returns([6000] * 100 + [0] * 100),
    )
    assert result[_PREMIUMS_OUTPUT].tolist() == [0] * 100 + [100] * 99 + [6000]
    evidence = receipt["puf_tax_detail"]
    assert evidence["not_placed"] == _counts(0, 584100)


def test_three_draw_sizes_and_four_limits_share_clipped_dollars():
    result, receipt = _place(
        _people([0] * 100 + [300] * 40 + [3000] * 30 + [30000] * 25 + [400000] * 5),
        _returns([3000] * 50 + [8000] * 40 + [20000] * 10 + [0] * 100),
    )
    premiums = result[_PREMIUMS_OUTPUT]
    assert premiums.max() == 20000
    np.testing.assert_allclose(
        np.sort(premiums[premiums > 0]),
        [300] * 40 + [3000] * 30 + [18400] * 20 + [20000] * 10,
    )
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(0, 0)


def test_skip_unaffordable_stretch_then_widen_before_clipping():
    person = _people(
        [0, 0, 150, 90, 600], employment_income_before_lsr=[0, 0, 0, 0, 30000]
    )
    result, receipt = _place(person, _returns([500, 100, 0, 0, 0]))
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 100, 0, 500]
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(0, 0)


def test_each_band_finishes_before_widening_again():
    # The joint group must wait for the singles to finish their neighbor
    # search before it can take a single return in the middle band.
    person = _people(
        [0, 0, 600, 600],
        employment_income_before_lsr=[0, 60000, 30000, 250000],
    )
    units = _returns([400, 500, 0, 0], status=["JOINT", "SINGLE", "SINGLE", "SINGLE"])
    result, _ = _place(person, units)
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 500, 400]


def test_last_resort_uses_the_largest_open_limit():
    result, receipt = _place(_people([0, 10, 20, 70]), _returns([100, 0, 0, 0]))
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 0, 70]
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(0, 30)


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
    person.loc[3, EARNED_INCOME_LIMIT] = 0
    units.loc[3, PUF_SE_HEALTH_DEDUCTION] = 1000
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
    assert first.index[first[_PREMIUMS_OUTPUT] > 0].tolist() == [7, 9]
    assert first.loc[[7, 9], _PREMIUMS_OUTPUT].tolist() == [100, 500]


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
    assert not health.require_se_health_draw(_frame()).any()
    with pytest.raises(SourceRuntimeError, match="Rebuild.*puf_se_health_deduction"):
        health.require_se_health_draw(frame)
    with pytest.raises(SourceRuntimeError, match="can't take this stacked pool"):
        health.require_se_health_draw(frame, pooled_base=True)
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
    full = {}
    result, receipt = health.with_us_se_health_inputs(
        frame,
        seed=4,
        time_period=2024,
        maximum_microsim_batch_size=3,
        full_receipt=full,
    )
    assert PUF_SE_HEALTH_DEDUCTION in frame.table("tax_unit")
    assert all(
        PUF_SE_HEALTH_DEDUCTION not in result.table(entity)
        for entity in result.entities
    )
    assert EARNED_INCOME_LIMIT not in result.person
    assert result.person[_PREMIUMS_OUTPUT].iloc[15] == pytest.approx(limit)
    # Of a $19,000 draw the file shows the part that fits. The receipt says no more.
    assert receipt == {
        "asec": {"held": _counts(0.5, 1500)},
        "puf_tax_detail": {"held": pytest.approx(_counts(0.5, limit / 2))},
    }
    # The build's own copy has the rest, and the placed share follows from it.
    assert full["puf_tax_detail"]["drawn"] == _counts(0.5, 9_500)
    assert placement.placed_premium_shares(full) == {
        "weighted_returns": 1,
        "weighted_dollars": round(limit / 19_000, 3),
    }
    assert limit / 19_000 != round(limit / 19_000, 3)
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


def test_last_weight_must_close_more_than_half_the_gap():
    # At a tie the neighboring return gets a chance.
    person = _people([0, 600, 700], employment_income_before_lsr=[0, 0, 30000])
    result, _ = _place(person, _returns([100, 0, 0], [2, 4, 2]))
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 100]
    _, receipt = _place(_people([0, 600]), _returns([100, 0], [2, 3]))
    assert receipt["puf_tax_detail"]["held"] == _counts(3, 200)
    assert receipt["puf_tax_detail"]["excess_weighted_returns"] == 1
    _, receipt = _place(_people([0, 600]), _returns([100, 0], [2, 5]))
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(2, 200)


def test_rounding_offsets_skipped_weight_only_in_the_same_group():
    # The low draw rounds up by one. The larger draw has no receiver.
    person = _people([0, 0, 100])
    for status, over in (("SINGLE", 0), ("JOINT", 1)):
        _, receipt = _place(
            person,
            _returns([500, 100, 0], [1, 2, 3], [status, "SINGLE", "SINGLE"]),
        )
        evidence = receipt["puf_tax_detail"]
        assert evidence["excess_weighted_returns"] == over
        assert evidence["not_placed"] == _counts(over, 500)


def test_last_stretch_widens_after_an_earlier_overshoot():
    # The small draw overshoots by 1.5. The large one still needs its turn.
    person = _people([0, 0, 1000, 50000], employment_income_before_lsr=[0, 0, 0, 30000])
    units = _returns([20000, 300, 0, 0], [1, 2, 3.5, 1])
    result, receipt = _place(person, units)
    np.testing.assert_allclose(
        result[_PREMIUMS_OUTPUT], [0, 0, 600 / 3.5, 20000], rtol=1e-12
    )
    evidence = receipt["puf_tax_detail"]
    assert evidence["not_placed"] == pytest.approx(_counts(0, 0), abs=1e-9)
    assert evidence["excess_weighted_returns"] == 1.5


def test_last_pass_goes_past_a_return_that_is_too_heavy():
    result, receipt = _place(
        _people([0, 0, 30000, 20000, 20000]),
        _returns([50000, 40000, 0, 0, 0], [1, 1, 100, 1, 1]),
    )
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 0, 20000, 20000]
    assert receipt["puf_tax_detail"]["not_placed"] == _counts(0, 50000)


class _CountedLine(list):
    reads = 0

    def __init__(self, line):
        super().__init__((amount, Fraction(width)) for amount, width in line)

    def __getitem__(self, key):
        self.reads += 1
        return super().__getitem__(key)


def _last_pass(line, weights, limits):
    group = placement._Group(line, 0.0)
    moved = np.zeros(len(weights))
    placement._match_level(
        group,
        np.arange(len(weights)),
        np.asarray(weights, dtype=float),
        np.asarray(limits, dtype=float),
        moved,
        clip=True,
    )
    return group, moved


def test_last_pass_refuses_heavy_returns_without_walking_every_draw():
    # The first return takes half the line. The rest would fit twice over what
    # was there before, but not over what's left.
    n = 500
    line = _CountedLine([(1000.0, 1 / 128)] * 512)
    group, moved = _last_pass(
        line, [2.0, *np.linspace(5, 6, n)], [900.0, *np.full(n, 500.0)]
    )
    assert np.flatnonzero(moved).tolist() == [0]
    assert len(group.remaining) == 256
    # One look at the top draw for each return, the first return's walk and
    # the final slice.
    assert line.reads == (n + 1) + 256 + 1


@pytest.mark.parametrize("step", [0.0, 2.0**-43, 1e-6])
def test_last_pass_refuses_returns_at_twice_the_line_at_one_look_each(step):
    # Each return weighs twice the whole line, a tie, or a little more. The
    # smaller step is below the rounding error of a walk over the line.
    n = 500
    line = _CountedLine([(1000.0, 1.0)] * n)
    group, moved = _last_pass(line, 2.0 * n + step * np.arange(n), np.full(n, 500.0))
    assert not moved.any()
    assert len(group.remaining) == n
    assert line.reads == n + 1


def test_long_line_leaves_the_last_small_draw_its_exact_weight():
    # 50,000 subtractions of 250.3 would leave 0.99999 of the last draw. The
    # return of nearly twice its weight still comes closer than no return.
    n = 50_000
    group, moved = _last_pass(
        _CountedLine([(1000.0, 250.3)] * n + [(1000.0, 1.0)]),
        [*np.full(n, 250.3), 1.99999, 1.0],
        [*np.full(n, 900.0), 800.0, 700.0],
    )
    assert moved[:n].all()
    assert moved[n] > 0
    assert moved[n + 1] == 0
    assert group.remaining == []


@pytest.mark.parametrize("limit", [1000, 750])
def test_running_sums_do_not_turn_a_tie_into_a_match(limit):
    # The return weighs three, twice the draws' 1.5. Added up from the end,
    # the draws come to a hair more, which would make the return fit.
    weights = [0.3, 0.4, 0.2, 0.6]
    assert [*accumulate(reversed(weights))][-1] > 1.5 == sum(map(Fraction, weights))
    person = _people([0, 0, 0, 0, limit])
    result, receipt = _place(person, _returns([1000] * 4 + [0], [*weights, 3]))
    assert not result[_PREMIUMS_OUTPUT].any()
    assert receipt["puf_tax_detail"]["not_placed"] == pytest.approx(_counts(1.5, 1500))


def test_a_tie_stays_a_tie_after_part_of_a_draw_is_matched():
    # The first return takes 0.1 of the 0.4 and leaves 0.4 in all. The second
    # weighs twice that. In floats 0.4 - 0.1 + 0.1 is a hair over 0.4, which
    # would let it in.
    assert Fraction(0.4 - 0.1) + Fraction(0.1) > Fraction(0.4)
    person = _people([0, 0, 1000, 750])
    result, receipt = _place(
        person, _returns([1000] * 2 + [0] * 2, [0.4, 0.1, 0.1, 0.8])
    )
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 1000, 0]
    assert receipt["puf_tax_detail"]["not_placed"] == pytest.approx(_counts(0.4, 400))


def test_refuses_a_receipt_that_places_more_than_was_drawn(monkeypatch):
    original = placement._spread_extra

    def double(rows, moved, weights, limits, largest, extra):
        original(rows, moved, weights, limits, largest, 2 * extra)

    monkeypatch.setattr(placement, "_spread_extra", double)
    person = _people([600, 0, 0, 5000, 5000])
    units = _returns([1000, 2000, 100, 0, 0])
    with pytest.raises(SourceRuntimeError, match="more than was drawn"):
        _place(person, units)


def test_two_groups_compete_for_the_same_neighbor():
    person = _people(
        [0, 0, 600, 900],
        employment_income_before_lsr=[0, 60000, 30000, 0],
    )
    units = _returns([400, 500, 0, 0], status=["SINGLE"] * 3 + ["JOINT"])
    result, receipt = _place(person, units)
    assert result[_PREMIUMS_OUTPUT].tolist() == [0, 0, 400, 500]
    other, other_receipt = _place(person.iloc[::-1], units.iloc[::-1])
    pd.testing.assert_frame_equal(other, result)
    assert receipt == other_receipt


def test_random_groups_conserve_weight_and_dollars():
    rng = np.random.default_rng(351)
    for trial in range(40):
        n = 30
        draws = rng.integers(1, 15001, size=n)
        limits = rng.uniform(0, 1.2, size=n) * draws
        weights = rng.uniform(0.5, 2.0, size=n)
        enough = trial % 2 == 0
        room = np.full(120, 18000.0) if enough else rng.uniform(100, 6000, size=10)
        caps = np.r_[limits, room]
        # Half the trials spread the draws over every band and filing type.
        groups = 12 if trial % 4 < 2 else 1
        count = n + len(room)
        incomes = rng.uniform(0, 600_000, size=count) if groups > 1 else 0
        person = _people(caps, employment_income_before_lsr=incomes)
        units = _returns(
            np.r_[draws, np.zeros(len(room))],
            np.r_[weights, rng.uniform(0.5, 2.0, size=len(room))],
            rng.choice(["SINGLE", "JOINT"], size=count) if groups > 1 else "SINGLE",
        )
        result, receipt = _place(person, units, trial)
        shuffled, other = _place(
            person.sample(frac=1, random_state=trial),
            units.sample(frac=1, random_state=trial),
            trial,
        )
        pd.testing.assert_frame_equal(shuffled, result)
        assert other == receipt
        premiums = result[_PREMIUMS_OUTPUT].to_numpy()
        assert ((premiums >= 0) & (premiums <= caps)).all()
        assert premiums.max() <= draws.max()
        displaced = limits < draws / 2
        assert premiums[n:].max() <= draws[displaced].max(initial=0)
        evidence = receipt["puf_tax_detail"]
        totals = sum(
            evidence[key]["weighted_dollars"]
            for key in ("usable_as_drawn", "moved", "not_placed")
        )
        assert totals == pytest.approx(draws @ weights)
        w = units.tax_unit_weight.to_numpy()
        assert premiums @ w + evidence["not_placed"][
            "weighted_dollars"
        ] == pytest.approx(draws @ weights)
        if enough:
            # Each group stops within half a return of its own weight.
            gap = abs(w[premiums > 0].sum() - weights.sum())
            assert gap <= groups * w[n:].max() / 2


def test_limit_uses_64_bit_earnings_and_the_supplied_batch_runner(monkeypatch):
    frame = clone_us_frame_for_puf_support(_frame())
    earnings = frame.person.self_employment_income_before_lsr.to_numpy().copy()
    earnings[15] = 100.30
    frame = frame.with_columns(
        "person", self_employment_income_before_lsr=earnings
    ).with_columns(
        "tax_unit", puf_se_health_deduction=np.r_[np.zeros(15), 101, np.zeros(4)]
    )
    calls = []

    class LimitEngine(_ZeroPremiumEngine):
        def calculate_variables(self, simulation, frame, variables, period):
            calls.append(len(frame.person))
            return {EARNED_INCOME_LIMIT: np.full(len(frame.person), np.float32(100.30))}

    def run_batches(copies, plan, compute, place, **kwargs):
        calls.append("runner")
        assert compute is health.business_limit_batch
        assert PUF_SE_HEALTH_DEDUCTION not in copies.table("tax_unit")
        results = []
        health.run_input_batches_here(copies, plan, compute, results.append, **kwargs)
        for result in reversed(results):
            place(result)

    monkeypatch.setattr(health, "PolicyEngineUSEngine", LimitEngine)
    result, _ = health.with_us_se_health_inputs(
        frame,
        seed=1,
        time_period=2024,
        maximum_microsim_batch_size=3,
        run_batches=run_batches,
    )
    assert calls == ["runner", 3, 3, 3, 1]
    assert result.person[_PREMIUMS_OUTPUT].iloc[15] == 100.30
    result = result.with_columns("person", **{_OTHER: result.person[_REPORTED]})
    assert health.us_other_health_insurance_signal_gate(result).passed
    changed = result.person.copy()
    changed.loc[changed.index[15], _PREMIUMS_OUTPUT] = float(np.float32(100.30))
    assert not health.us_other_health_insurance_signal_gate(
        result.replace_tables(person=changed)
    ).passed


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
