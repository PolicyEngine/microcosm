"""The finalization donor-level pin (microcosm#1248, ruling R13).

The pin sets the PUF arm's weighted level per carrier, by sign leg, to the
donor's for every amount output. The property tests check the leg rule on
random sides; the finalize examples check the placement around it: person
shares, joint outputs, the ASEC arm and the receipt.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.puf_support as puf_support_module
from microcosm.build.us_runtime.puf_support import (
    PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    PUF_ABSENT_CELLS_PRESERVE_NULLS,
    PUF_SE_HEALTH_DEDUCTION,
    PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE,
    PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_RULE,
    PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    clone_us_frame_for_puf_support,
    finalize_us_puf_tax_detail_predictions,
    puf_tax_detail_donor_level_pin_identity,
    support_channel_column,
    support_source_id_column,
)
from microcosm.build.us_runtime.qbi_inputs import (
    US_QBI_OUTPUT_COLUMNS,
    with_us_qbi_input_reconciliation,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_MIN_CARRIERS = puf_support_module._PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RECEIPT_MIN_CARRIERS
_RECEIPT_FIELDS = {
    "status",
    "factor",
    "arm_over_donor_level_before",
    "arm_carrier_rate",
    "withheld",
}
_SIGNED = "partnership_income"
_TAX_UNIT_OUTPUT = "health_savings_account_ald"
_PERSON_OUTPUTS = (*PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS, _SIGNED)


def _level(values: np.ndarray, weights: np.ndarray, sign: float) -> float | None:
    carriers = (np.sign(values) == sign) & (weights > 0.0)
    carrier_weight = float(weights[carriers].sum())
    if carrier_weight <= 0.0:
        return None
    return float((values[carriers] * weights[carriers]).sum()) / carrier_weight


# The leg rule ---------------------------------------------------------------

_values = st.one_of(
    st.just(0.0),
    st.floats(min_value=1.0, max_value=1e6),
    st.floats(min_value=-1e6, max_value=-1.0),
)
_weights = st.one_of(st.just(0.0), st.floats(min_value=0.01, max_value=1e4))


@st.composite
def _sides(
    draw: st.DrawFn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arm = draw(st.integers(min_value=1, max_value=25))
    donor = draw(st.integers(min_value=1, max_value=25))
    return (
        np.asarray(draw(st.lists(_values, min_size=arm, max_size=arm))),
        np.asarray(draw(st.lists(_weights, min_size=arm, max_size=arm))),
        np.asarray(draw(st.lists(_values, min_size=donor, max_size=donor))),
        np.asarray(draw(st.lists(_weights, min_size=donor, max_size=donor))),
    )


@settings(
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(_sides())
def test_each_leg_takes_the_donor_level_per_carrier(
    sides: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    arm_values, arm_weights, donor_values, donor_weights = sides

    legs = puf_support_module._donor_level_pin_legs(
        arm_values, arm_weights, donor_values, donor_weights
    )

    factor = np.ones_like(arm_values)
    factor[arm_values > 0.0] = legs["positive"].factor
    factor[arm_values < 0.0] = legs["negative"].factor
    pinned = arm_values * factor
    assert np.isfinite(factor).all() and (factor >= 0.0).all()
    # Zeros stay zero and no value changes sign; a value only goes to zero.
    assert (pinned[arm_values == 0.0] == 0.0).all()
    assert ((pinned == 0.0) | (np.sign(pinned) == np.sign(arm_values))).all()
    for leg, sign in (("positive", 1.0), ("negative", -1.0)):
        arm_level = _level(arm_values, arm_weights, sign)
        donor_level = _level(donor_values, donor_weights, sign)
        receipt = legs[leg].receipt
        in_leg = np.sign(arm_values) == sign
        # The receipt never repeats a donor level or rate: the donor-aging
        # receipt gives those under its own disclosure rule.
        assert set(receipt) == _RECEIPT_FIELDS
        if arm_level is not None and donor_level is not None:
            assert receipt["status"] == "pinned"
            assert _level(pinned, arm_weights, sign) == pytest.approx(
                donor_level, rel=1e-9
            )
            carriers = min(
                int((in_leg & (arm_weights > 0.0)).sum()),
                int(((np.sign(donor_values) == sign) & (donor_weights > 0.0)).sum()),
            )
            disclosed = carriers >= _MIN_CARRIERS
            assert receipt["withheld"] is (not disclosed)
            if disclosed:
                assert receipt["factor"] == legs[leg].factor
                assert receipt["arm_over_donor_level_before"] == pytest.approx(
                    arm_level / donor_level, rel=1e-9
                )
                arm_carriers = in_leg & (arm_weights > 0.0)
                assert receipt["arm_carrier_rate"] == pytest.approx(
                    float(arm_weights[arm_carriers].sum()) / float(arm_weights.sum()),
                    rel=1e-9,
                )
            else:
                assert all(
                    receipt[field] is None
                    for field in (
                        "factor",
                        "arm_over_donor_level_before",
                        "arm_carrier_rate",
                    )
                )
            continue
        assert receipt["arm_over_donor_level_before"] is None
        donors = (np.sign(donor_values) == sign) & (donor_weights > 0.0)
        assert receipt["withheld"] is (int(donors.sum()) < _MIN_CARRIERS)
        if arm_level is not None:
            # A leg the donor lacks goes to zero: the arm keeps the donor's sign.
            assert receipt["status"] == "zeroed_donor_lacks_leg"
            assert (pinned[in_leg] == 0.0).all()
        elif donor_level is not None:
            # Scaling cannot make a leg the arm lacks; the receipt records it.
            assert receipt["status"] == "left_arm_lacks_leg"
            assert legs[leg].factor == 1.0
        else:
            assert receipt["status"] == "absent"
            assert legs[leg].factor == 1.0


def test_fixed_example_of_each_leg_status() -> None:
    # The arm draws gains of 5 and a loss of 3; the donor has gains of 10 only.
    legs = puf_support_module._donor_level_pin_legs(
        np.asarray([5.0, -3.0, 0.0]),
        np.ones(3),
        np.asarray([10.0, 0.0]),
        np.ones(2),
    )
    assert legs["positive"].factor == 2.0
    assert legs["positive"].receipt["status"] == "pinned"
    assert legs["negative"].factor == 0.0
    assert legs["negative"].receipt["status"] == "zeroed_donor_lacks_leg"

    # The donor has a loss leg that the arm lacks (as after a nonnegative clip).
    legs = puf_support_module._donor_level_pin_legs(
        np.asarray([5.0, 0.0]),
        np.ones(2),
        np.asarray([10.0, -4.0]),
        np.ones(2),
    )
    assert legs["negative"].factor == 1.0
    assert legs["negative"].receipt["status"] == "left_arm_lacks_leg"


@pytest.mark.parametrize(
    ("arm_weights", "donor_values", "match"),
    [
        (np.asarray([1.0, -1.0]), np.asarray([1.0]), "nonnegative arm weights"),
        (np.ones(2), np.asarray([np.nan]), "finite donor values"),
        (np.ones(3), np.asarray([1.0]), "one arm weight per arm value"),
    ],
)
def test_the_leg_rule_refuses_malformed_sides(
    arm_weights: np.ndarray, donor_values: np.ndarray, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        puf_support_module._donor_level_pin_legs(
            np.asarray([1.0, 2.0]), arm_weights, donor_values, np.ones(1)
        )


# The pinned units -----------------------------------------------------------


def test_every_amount_output_is_in_exactly_one_pinned_unit() -> None:
    units = puf_support_module._donor_level_pin_units(
        PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
        PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    )

    members = [member for _, _, unit in units for member in unit]
    amounts = puf_support_module._recipient_share_bound_amount_outputs(
        (
            *PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
            *PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
        )
    )
    assert puf_support_module.AOTC_TOTAL in amounts
    assert sorted(members) == sorted(
        name for name in amounts if name != puf_support_module.AOTC_TOTAL
    )
    assert puf_support_module.LLC_TOTAL in members
    assert len(members) == len(set(members))
    joint = puf_tax_detail_donor_level_pin_identity()["joint_outputs"]
    assert {name: list(unit) for name, _, unit in units if len(unit) > 1} == joint
    assert {entity for name, entity, _ in units if name in joint} == {"person"}


def test_a_named_output_selects_its_whole_joint_unit() -> None:
    units = puf_support_module._donor_level_pin_units(
        _PERSON_OUTPUTS,
        (_TAX_UNIT_OUTPUT,),
        ("social_security_disability",),
    )

    assert units == (
        ("social_security", "person", PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS),
    )


@pytest.mark.parametrize(
    "selected",
    [("business_is_sstb",), (_SIGNED, _SIGNED), ("not_an_output",)],
)
def test_named_outputs_must_be_distinct_amount_outputs(
    selected: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match="distinct amount outputs"):
        puf_support_module._donor_level_pin_units(
            (*_PERSON_OUTPUTS, "business_is_sstb"),
            (_TAX_UNIT_OUTPUT,),
            selected,
        )


def test_the_identity_is_json_and_names_the_rule() -> None:
    identity = puf_tax_detail_donor_level_pin_identity()

    assert json.loads(json.dumps(identity)) == identity
    assert identity["rule"] == PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE
    assert identity["scope"] == "every_amount_output_of_the_invocation"
    assert identity["receipt_min_carriers"] == _MIN_CARRIERS
    assert identity["schema_version"] == 3
    assert identity["excluded_outputs"] == [puf_support_module.AOTC_TOTAL]
    assert identity["arm_people"] == "head_and_spouse"
    assert identity["all_member_outputs"] == ["qualified_tuition_expenses"]


# The pin in finalization -----------------------------------------------------


def _two_person_frame(count: int = 14) -> Frame:
    households = np.arange(1, count + 1, dtype=np.int64)
    person_household = np.repeat(households, 2)
    first = np.tile([True, False], count)
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 2 * count + 1, dtype=np.int64),
            "person_household_id": person_household,
            "person_tax_unit_id": person_household,
            "person_spm_unit_id": person_household,
            "person_family_id": person_household,
            "person_marital_unit_id": person_household,
            "tax_unit_role_input": np.where(first, "HEAD", "SPOUSE"),
            # Copied ASEC shares inside each unit: retirement on the first
            # person, disability on the second, line 32 split 3 to 1.
            "social_security_retirement": np.where(first, 600.0, 0.0),
            "social_security_disability": np.where(first, 0.0, 200.0),
            _SIGNED: np.where(first, 300.0, 100.0),
        }
    )
    tables = {
        "person": person,
        "household": pd.DataFrame(
            {
                "household_id": households,
                "state_fips": np.full(count, 6, dtype=np.int64),
            }
        ),
        "tax_unit": pd.DataFrame(
            {"tax_unit_id": households, "filing_status_input": ["SINGLE"] * count}
        ),
        "spm_unit": pd.DataFrame({"spm_unit_id": households}),
        "family": pd.DataFrame({"family_id": households}),
        "marital_unit": pd.DataFrame({"marital_unit_id": households}),
    }
    return clone_us_frame_for_puf_support(
        Frame(
            tables,
            US_SCHEMA,
            {"household": Weights(np.linspace(1.0, 4.0, count), WeightKind.DESIGN)},
        )
    )


def _donor() -> pd.DataFrame:
    rows = 30
    position = np.arange(rows, dtype=np.float64)
    return pd.DataFrame(
        {
            # Retirement benefits only, as on the PUF (E02400).
            "social_security_retirement": np.where(position < 24, 9_000.0, 0.0)
            + 50.0 * position,
            "social_security_disability": 0.0,
            "social_security_dependents": 0.0,
            "social_security_survivors": 0.0,
            # Line 32 with both legs: 12 gains, 12 losses, 6 zeros.
            _SIGNED: np.select(
                [position < 12, position < 24],
                [20_000.0 + 100.0 * position, -50_000.0 - 100.0 * position],
                0.0,
            ),
            _TAX_UNIT_OUTPUT: np.where(position < 15, 1_000.0 + position, 0.0),
            "weight": 1.0 + position / 10.0,
        }
    )


def _predictions(frame: Frame) -> pd.DataFrame:
    tax_unit = frame.table("tax_unit")
    index = tax_unit.index[
        tax_unit[support_channel_column("tax_unit")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    ]
    unit = np.arange(len(index), dtype=np.float64)
    return pd.DataFrame(
        {
            "social_security_retirement": 4_000.0 + 10.0 * unit,
            "social_security_disability": 1_000.0,
            "social_security_dependents": 0.0,
            "social_security_survivors": 0.0,
            # Draws regress toward balance: small gains, small losses.
            _SIGNED: np.where(unit % 2 == 0, 5_000.0 + unit, -2_000.0 - unit),
            _TAX_UNIT_OUTPUT: np.where(unit < 12, 400.0 + unit, 0.0),
        },
        index=index,
    )


def _finalize(frame: Frame, **kwargs: object) -> tuple[Frame, list[dict[str, object]]]:
    diagnostics: list[dict[str, object]] = []
    finalized = finalize_us_puf_tax_detail_predictions(
        frame,
        _donor(),
        _predictions(frame),
        person_outputs=_PERSON_OUTPUTS,
        tax_unit_outputs=(_TAX_UNIT_OUTPUT,),
        tail_bound_diagnostics=diagnostics,
        **kwargs,
    )
    return finalized, diagnostics


def _arm_rows(frame: Frame, entity: str) -> pd.DataFrame:
    table = frame.table(entity)
    arm = table[table[support_channel_column(entity)] == PUF_TAX_DETAIL_SUPPORT_CHANNEL]
    return arm.sort_values(support_source_id_column(entity))


def _unit_totals(frame: Frame, members: tuple[str, ...], entity: str) -> pd.Series:
    arm = _arm_rows(frame, entity)
    totals = arm.loc[:, list(members)].sum(axis=1)
    if entity == "tax_unit":
        return pd.Series(totals.to_numpy(), index=arm["tax_unit_id"].to_numpy())
    return totals.groupby(arm["person_tax_unit_id"].to_numpy(), sort=False).sum()


def _unit_weights(frame: Frame, tax_unit_ids: pd.Index) -> np.ndarray:
    household_weight = pd.Series(
        frame.weights_for("household").values,
        index=frame.table("household")["household_id"],
    )
    person = frame.table("person")
    household_of = person.groupby("person_tax_unit_id")["person_household_id"].first()
    return household_of.reindex(tax_unit_ids).map(household_weight).to_numpy()


_UNITS = (
    ("social_security", PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS, "person"),
    (_SIGNED, (_SIGNED,), "person"),
    (_TAX_UNIT_OUTPUT, (_TAX_UNIT_OUTPUT,), "tax_unit"),
)


def test_finalize_sets_every_unit_to_the_donor_level_per_carrier() -> None:
    frame = _two_person_frame()

    pinned, diagnostics = _finalize(frame)

    donor = _donor()
    donor_weights = donor["weight"].to_numpy()
    records = {
        record["output"]: record
        for record in diagnostics
        if record["rule"] == PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE
    }
    assert set(records) == {name for name, _, _ in _UNITS}
    for name, members, entity in _UNITS:
        totals = _unit_totals(pinned, members, entity)
        weights = _unit_weights(pinned, totals.index)
        donor_totals = donor.loc[:, list(members)].sum(axis=1).to_numpy()
        for leg, sign in (("positive", 1.0), ("negative", -1.0)):
            donor_level = _level(donor_totals, donor_weights, sign)
            arm_level = _level(totals.to_numpy(), weights, sign)
            if donor_level is None:
                assert arm_level is None
                continue
            assert arm_level == pytest.approx(donor_level, rel=1e-9)
            receipt = records[name]["legs"][leg]
            assert receipt["status"] == "pinned"
            # Line 32 draws carry 7 units a leg on the arm: below the floor, so
            # its receipt withholds the numbers.
            assert receipt["withheld"] is (name == _SIGNED)
        assert records[name]["outputs"] == list(members)
        assert records[name]["entity"] == entity


@pytest.mark.parametrize("output", [_TAX_UNIT_OUTPUT, PUF_SE_HEALTH_DEDUCTION])
def test_records_hide_the_level_of_a_draw_that_the_build_moves_later(output) -> None:
    # Both columns hold the same draws. The finished file shows the first one.
    # The build moves the second between returns and drops it.
    frame = _two_person_frame()
    records: list[dict[str, object]] = []
    finalized = finalize_us_puf_tax_detail_predictions(
        frame,
        _donor().rename(columns={_TAX_UNIT_OUTPUT: output}),
        _predictions(frame)[[_TAX_UNIT_OUTPUT]].set_axis([output], axis=1),
        person_outputs=(),
        tax_unit_outputs=(output,),
        tail_bound_diagnostics=records,
    )
    assert (_arm_rows(finalized, "tax_unit")[output] > 0).sum() == 12
    hidden = output == PUF_SE_HEALTH_DEDUCTION
    [bound, pin] = records
    assert bound["rule"] == PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_RULE
    assert pin["rule"] == PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE
    amounts = [value for key, value in bound.items() if "mass" in key or "draw" in key]
    assert len(amounts) == 4
    leg = pin["legs"]["positive"]
    assert leg["status"] == "pinned"
    assert leg["withheld"] is hidden
    amounts += [
        leg["factor"],
        leg["arm_over_donor_level_before"],
        leg["arm_carrier_rate"],
    ]
    assert all((amount is None) is hidden for amount in amounts)


def test_finalize_scales_each_leg_by_one_factor_and_leaves_the_asec_arm() -> None:
    frame = _two_person_frame()

    unpinned, _ = _finalize(frame, donor_level_pin_outputs=())
    pinned, diagnostics = _finalize(frame)

    records = {
        record["output"]: record
        for record in diagnostics
        if record["rule"] == PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE
    }
    for name, members, entity in _UNITS:
        unit_total = _unit_totals(unpinned, members, entity)
        weights = _unit_weights(unpinned, unit_total.index)
        legs = records[name]["legs"]
        factor = pd.Series(1.0, index=unit_total.index)
        for leg, sign in (("positive", 1.0), ("negative", -1.0)):
            if legs[leg]["status"] != "pinned":
                continue
            # The factor is the donor's level per carrier over the draw's.
            donor_totals = _donor().loc[:, list(members)].sum(axis=1).to_numpy()
            factor[np.sign(unit_total) == sign] = _level(
                donor_totals, _donor()["weight"].to_numpy(), sign
            ) / _level(unit_total.to_numpy(), weights, sign)
        before = _arm_rows(unpinned, entity)
        after = _arm_rows(pinned, entity)
        unit_column = "tax_unit_id" if entity == "tax_unit" else "person_tax_unit_id"
        row_factor = before[unit_column].map(factor).to_numpy()
        for member in members:
            # Every value of a leg moves by the leg's factor, so each person keeps
            # its share of the unit and each component its share of the total.
            np.testing.assert_allclose(
                after[member].to_numpy(),
                before[member].to_numpy() * row_factor,
                rtol=1e-12,
            )
    for entity in ("person", "tax_unit"):
        table_before = unpinned.table(entity)
        table_after = pinned.table(entity)
        asec = table_before[support_channel_column(entity)] != (
            PUF_TAX_DETAIL_SUPPORT_CHANNEL
        )
        pd.testing.assert_frame_equal(table_after.loc[asec], table_before.loc[asec])


def test_the_pin_runs_without_a_diagnostics_sink() -> None:
    frame = _two_person_frame()

    with_sink, _ = _finalize(frame, recipient_share_bound_outputs=())
    without_sink = finalize_us_puf_tax_detail_predictions(
        frame,
        _donor(),
        _predictions(frame),
        person_outputs=_PERSON_OUTPUTS,
        tax_unit_outputs=(_TAX_UNIT_OUTPUT,),
        recipient_share_bound_outputs=(),
    )

    for entity in ("person", "tax_unit"):
        pd.testing.assert_frame_equal(
            without_sink.table(entity), with_sink.table(entity)
        )


def test_stage_allows_losses_on_both_capital_terms() -> None:
    from microcosm.build.us_runtime import US_SOURCE_MANIFEST

    stage = US_SOURCE_MANIFEST.stage_map()["puf_tax_detail"]
    for term in puf_support_module.PUF_SCHEDULE_D_JOINT_COLUMNS:
        assert term in stage.outputs
        assert term not in stage.nonnegative_outputs
    assert {
        "long_term_capital_gains_on_collectibles",
        "unrecaptured_section_1250_gain",
    } <= set(stage.nonnegative_outputs)


def test_offsetting_terms_count_as_one_zero_net_return() -> None:
    short, long = puf_support_module.PUF_SCHEDULE_D_JOINT_COLUMNS
    receipt = puf_support_module.puf_capital_gains_by_sign(
        pd.DataFrame({short: [50, 0], long: [-50, -10]}),
        np.array([2.5, 3.0]),
        disclosed_terms={short, long},
    )
    assert receipt["net"]["zero"] == {"weighted_returns": 2.5, "withheld": False}
    assert receipt["short_term"]["zero"]["weighted_returns"] == 3
    assert receipt["long_term"]["negative"]["weighted_returns"] == 5.5


@pytest.mark.parametrize(
    ("donor_losses", "copy_losses", "synthetic", "withheld"),
    [
        (9, 10, False, True),
        (10, 10, True, True),
        (10, 10, None, True),
        (10, 9, False, True),
        (10, 10, False, False),
        (0, 10, False, True),
        (10, 0, False, True),
        (15, 10, False, True),
        (10, 15, False, True),
    ],
)
@pytest.mark.parametrize("small_term", ["short_term", "long_term"])
def test_sign_receipt_uses_the_pin_floor(
    donor_losses, copy_losses, synthetic, withheld, small_term
) -> None:
    terms = puf_support_module.PUF_SCHEDULE_D_JOINT_COLUMNS
    small, other = terms if small_term == "short_term" else terms[::-1]
    frame = _two_person_frame(24)
    index = _predictions(frame).index
    position = np.arange(len(index))
    draws = pd.DataFrame(
        {
            small: np.where(position < copy_losses, -500.0, 500.0),
            other: np.where(position % 2, -500.0, 500.0),
        },
        index=index,
    )
    donor = draws.assign(weight=2.0, tax_unit_id=position + 1)
    donor[small] = np.where(position < donor_losses, -1_000.0, 1_000.0)
    if synthetic is None:
        # An older donor bank carries no record of which IDs were synthetic.
        donor = donor.drop(columns="tax_unit_id")
    elif synthetic:
        donor.loc[index[0], "tax_unit_id"] = 1_000_000
    # The checkpoint replaces source IDs with row numbers.
    model = puf_support_module._tax_detail_model_donor(donor, (), tuple(draws))
    bank = puf_support_module._tax_unit_model_frame(model)
    recorded = bank.table("tax_unit").drop(columns="tax_unit_id")
    recorded["weight"] = bank.weights_for("tax_unit").values
    diagnostics = []
    finalize_us_puf_tax_detail_predictions(
        frame,
        recorded,
        draws,
        person_outputs=tuple(draws),
        tax_unit_outputs=(),
        tail_bound_diagnostics=diagnostics,
        recipient_share_bound_outputs=(),
    )
    receipt = next(d for d in diagnostics if d["rule"] == "capital_gains_by_sign")
    assert set(receipt) == {"rule", "output", "before", "after"}
    for stage in ("before", "after"):
        assert set(receipt[stage]) == {"short_term", "long_term", "net"}
        for term, counts in receipt[stage].items():
            assert set(counts) == {"positive", "negative", "zero"}
            hide = synthetic is None or (withheld and term in {small_term, "net"})
            for cell in counts.values():
                assert set(cell) == {"weighted_returns", "withheld"}
                assert cell["withheld"] is hide
                assert (cell["weighted_returns"] is None) is hide
    if synthetic:
        pin = next(d for d in diagnostics if d["output"] == small)
        assert pin["legs"]["negative"]["withheld"] is True
    if not withheld:
        weights = frame.resolve_weights("tax_unit").values[-len(index) :]
        cancelled = (position < copy_losses) == (position % 2 == 0)
        assert receipt["before"]["net"]["zero"]["weighted_returns"] == pytest.approx(
            weights[cancelled].sum()
        )
        assert receipt["after"]["net"]["zero"]["weighted_returns"] == 0


def test_signed_capital_gains_survive_bounds_placement_and_pin() -> None:
    short, long = puf_support_module.PUF_SCHEDULE_D_JOINT_COLUMNS
    collectibles = "long_term_capital_gains_on_collectibles"
    direct = "non_sch_d_capital_gains"
    section_1250 = "unrecaptured_section_1250_gain"
    frame = _two_person_frame(20)
    # Both spouses report positive amounts in a three to one ratio.
    frame = frame.with_columns("person", **{long: frame.person[_SIGNED].to_numpy()})
    index = _predictions(frame).index
    loss = np.arange(len(index)) % 2 == 0
    draws = pd.DataFrame(
        {
            short: np.where(loss, 1_000.0, -500.0),
            long: np.where(loss, -4_000.0, 2_000.0),
            collectibles: 30.0,
            direct: 40.0,
            "qualified_dividend_income": -20.0,
            "non_qualified_dividend_income": -10.0,
            section_1250: 50.0,
        },
        index=index,
    )
    # The pin sets losses to 8,000 per carrier and triples the gains.
    # One extreme loss hits the recipient floor before the pin.
    donor = draws.copy()
    donor[long] = np.where(loss, -8_000.0, 6_000.0)
    donor["weight"] = 1.0
    donor["tax_unit_id"] = np.arange(1, len(index) + 1)
    donor[["qualified_dividend_income", "non_qualified_dividend_income"]] = 0.0
    draws.loc[index[0], long] = -12_000.0
    original = draws.copy()
    diagnostics = []
    output = finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        draws,
        person_outputs=tuple(draws.columns[:-1]),
        tax_unit_outputs=(section_1250,),
        tail_bound_diagnostics=diagnostics,
        # Leave the dividend clip observable even if the donor has no losses.
        donor_level_pin_outputs=(short, long),
    )
    people = output.person
    copies = people[support_channel_column("person")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    pd.testing.assert_series_equal(
        people.loc[~copies, long], frame.person.loc[~copies, long]
    )
    placed = people.loc[copies]
    weights = frame.resolve_weights("tax_unit").values[-len(index) :]
    loss_weight = weights[loss].sum()
    gain_weight = weights[~loss].sum()
    raw_loss = -4_000 * loss_weight - 8_000 * weights[0]
    bounded_loss = -4_000 * loss_weight - 4_000 * weights[0]
    factor = -8_000 * loss_weight / bounded_loss
    totals = np.where(loss, -4_000.0 * factor, 6_000.0)
    totals[0] *= 2
    np.testing.assert_allclose(
        placed[long].to_numpy().reshape(-1, 2), totals[:, None] * [0.75, 0.25]
    )
    units = placed.groupby("person_tax_unit_id", sort=False).sum(numeric_only=True)
    np.testing.assert_allclose(units[long], totals)
    np.testing.assert_allclose(units[short], np.where(loss, 1_000, -500))
    assert placed["qualified_dividend_income"].eq(0).all()
    assert placed["non_qualified_dividend_income"].eq(0).all()
    # Gross components can coexist with a net loss.
    assert units.loc[loss, collectibles].eq(30).all()
    assert units.loc[loss, direct].eq(40).all()
    assert output.table("tax_unit").loc[index[loss], section_1250].eq(50).all()

    receipt = next(d for d in diagnostics if d["rule"] == "capital_gains_by_sign")
    for stage, values, losses, gains in (
        ("before", original, raw_loss, 2_000 * gain_weight),
        ("after", units, -8_000 * loss_weight, 6_000 * gain_weight),
    ):
        for term, amounts, negative, positive, negatives, positives in (
            ("long_term", values[long], losses, gains, loss_weight, gain_weight),
            (
                "short_term",
                values[short],
                -500 * gain_weight,
                1_000 * loss_weight,
                gain_weight,
                loss_weight,
            ),
            (
                "net",
                values[long] + values[short],
                losses + 1_000 * loss_weight,
                gains - 500 * gain_weight,
                loss_weight,
                gain_weight,
            ),
        ):
            # Check the amounts on the records. The receipt gives counts only.
            assert weights @ amounts.clip(upper=0) == pytest.approx(negative)
            assert weights @ amounts.clip(lower=0) == pytest.approx(positive)
            assert receipt[stage][term] == {
                "negative": {
                    "weighted_returns": pytest.approx(negatives),
                    "withheld": False,
                },
                "positive": {
                    "weighted_returns": pytest.approx(positives),
                    "withheld": False,
                },
                "zero": {"weighted_returns": 0, "withheld": False},
            }


_MAIN = "self_employment_income_before_lsr"
_SERVICE = "sstb_self_employment_income_before_lsr"
_SSTB = "business_is_sstb"
_QUALIFIED = "sstb_self_employment_income_would_be_qualified"
_IRA = "traditional_ira_contributions_desired"
_PENSION = "self_employed_pension_contributions_desired"
_WAGES = "employment_income_before_lsr"


def _place_business(frame, draws, **options):
    frame = frame.with_columns("tax_unit", filing_status_input="JOINT")
    draws = draws.set_axis(_predictions(frame).index)
    return finalize_us_puf_tax_detail_predictions(
        frame,
        draws.assign(weight=1.0),
        draws,
        person_outputs=tuple(draws),
        tax_unit_outputs=(),
        recipient_share_bound_outputs=(),
        donor_level_pin_outputs=(),
        **options,
    )


@pytest.mark.parametrize(
    "absent_cells",
    [PUF_ABSENT_CELLS_LEGACY_ZERO_FILL, PUF_ABSENT_CELLS_PRESERVE_NULLS],
)
@pytest.mark.parametrize(
    ("survey", "partnership", "draw", "count", "owner"),
    [
        ((0, 50_000), (80_000, 0), 50_000, 1, 1),
        ((50_000, 0), (0, 80_000), 50_000, 1, 0),
        ((50_000, -10_000), (0, 0), -500, 1, 1),
        ((-10_000, 50_000), (0, 0), -500, 1, 0),
        ((60_000, 40_000), (0, 0), 100_000, 1, 0),
        ((40_000, 60_000), (0, 0), 100_000, 1, 1),
        ((0, 0), (0, 0), 100_000, 1, 0),
        ((0, 50_000), (80_000, 0), 50_000, 2, 1),
        # With no match on sign, use size. Break equal amounts by activity.
        ((-10, -20), (100, 0), 500, 1, 1),
        ((10, 10), (0, 100), 500, 1, 1),
    ],
)
def test_service_only_flags_and_amount_survive_reconciliation(
    survey, partnership, draw, count, owner, absent_cells
):
    frame = _two_person_frame(1).with_columns(
        "person", age=40, **{_MAIN: list(survey) * 2, _SIGNED: list(partnership) * 2}
    )
    draws = pd.DataFrame(
        [
            {
                _MAIN: 0,
                _SIGNED: sum(partnership),
                **dict.fromkeys(US_QBI_OUTPUT_COLUMNS, 0),
            }
        ],
        dtype=float,
    )
    draws.loc[0, [_SSTB, _QUALIFIED, _SERVICE]] = [count, count, draw]
    placed = _place_business(frame, draws, absent_cells=absent_cells)
    expected = np.arange(2) == owner
    before = _arm_rows(placed, "person")
    for flag in (_SSTB, _QUALIFIED):
        np.testing.assert_array_equal(before[flag], expected | (count == 2))
    if absent_cells == PUF_ABSENT_CELLS_PRESERVE_NULLS:
        # A later transfer fills the survey half before reconciliation reads it.
        person = placed.table("person")
        blank = {
            column: person[column].astype(float).fillna(0.0)
            for column in US_QBI_OUTPUT_COLUMNS
        }
        assert person.loc[~person.index.isin(before.index), _SERVICE].isna().all()
        placed = placed.with_columns("person", **blank)
    after = _arm_rows(with_us_qbi_input_reconciliation(placed), "person")
    for people in (before, after):
        np.testing.assert_array_equal(people[_MAIN], [0, 0])
        np.testing.assert_array_equal(people[_SERVICE], expected * draw)
    for flag in (_SSTB, _QUALIFIED):
        np.testing.assert_array_equal(after[flag], expected)


@pytest.mark.parametrize("column", ["s_corp_income", "estate_income"])
def test_other_business_income_breaks_a_tie_in_the_survey(column):
    frame = _two_person_frame(1).with_columns(
        "person",
        age=40,
        **{_MAIN: [10.0, 10.0] * 2, _SIGNED: 0.0, column: [0.0, 100.0] * 2},
    )
    draws = pd.DataFrame(
        [{_MAIN: 0, _SSTB: 1, _QUALIFIED: 1, _SERVICE: 500}], dtype=float
    )
    placed = _arm_rows(_place_business(frame, draws), "person")
    for name, amount in ((_SSTB, 1), (_QUALIFIED, 1), (_SERVICE, 500)):
        np.testing.assert_array_equal(placed[name], [0, amount])


@pytest.mark.parametrize(
    ("count", "service", "expected"),
    [(0, [0, 0], [-300, -200]), (1, [0, -80], [-500, 0])],
)
def test_service_only_replaces_every_loan_and_keeps_unflagged_split(
    count, service, expected
):
    frame = _two_person_frame(1).with_columns(
        "person", age=40, **{_MAIN: [60.0, 40.0] * 2, _SERVICE: service * 2}
    )
    draws = pd.DataFrame([{_MAIN: 0, _SSTB: count, _SERVICE: -500}], dtype=float)
    placed = _arm_rows(_place_business(frame, draws), "person")
    np.testing.assert_array_equal(placed[_SSTB], [count, 0])
    np.testing.assert_array_equal(placed[_SERVICE], expected)


def test_other_draws_keep_the_previous_placement_bytes():
    rng = np.random.default_rng(174)
    n = 128
    survey = rng.integers(-4, 5, size=(n, 2)).astype(float)
    partnership = rng.integers(-20, 21, size=(n, 2))
    wages = rng.integers(0, 41, size=(n, 2))
    frame = _two_person_frame(n).with_columns(
        "person",
        age=40,
        **{
            _MAIN: np.tile(survey.ravel(), 2),
            _SIGNED: np.tile(partnership.ravel(), 2),
            _WAGES: np.tile(wages.ravel(), 2),
        },
    )
    draws = pd.DataFrame(
        {
            _MAIN: rng.integers(-8, 9, n),
            _IRA: rng.random(n),
            _PENSION: rng.random(n),
            _QUALIFIED: rng.integers(0, 3, n),
            _SSTB: rng.integers(0, 3, n),
            _SERVICE: rng.integers(-8, 9, n),
        },
        dtype=float,
    )
    draws.loc[::2, _SERVICE] = 0
    # Exercise the new rule in the same batch as the unchanged returns.
    draws.loc[1, [_MAIN, _SERVICE]] = [0, 100]
    placed = _arm_rows(_place_business(frame, draws), "person")

    def split(amount, weights):
        if not weights.any():
            return np.array([amount, 0.0])
        return np.where(weights > 0, amount * weights / weights.sum(), 0.0)

    def flags(count, scores):
        if count == 1:
            return (np.arange(2) == scores.argmax()).astype(float)
        return np.full(2, float(count > 0))

    for i, row in draws.iterrows():
        if row[_MAIN] == 0 and row[_SERVICE] != 0:
            continue
        # Previous rule. Main follows survey amounts on its side first.
        # Flags follow placed activity. Service follows its fallback basis.
        own = np.maximum(np.sign(row[_MAIN]) * survey[i], 0)
        main = split(row[_MAIN], own if own.any() else np.abs(survey[i]))
        activity = np.abs(main)
        sstb = flags(row[_SSTB], activity + np.maximum(partnership[i], 0))
        expected = {
            _MAIN: main,
            _QUALIFIED: flags(row[_QUALIFIED], activity),
            _SSTB: sstb,
            _SERVICE: split(row[_SERVICE], sstb + activity),
        }
        if row[_SERVICE] == 0:
            profit = np.maximum(main, 0)
            expected[_PENSION] = split(row[_PENSION], profit)
            expected[_IRA] = split(row[_IRA], wages[i] + profit)
        for column, values in expected.items():
            actual = placed[column].iloc[2 * i : 2 * i + 2].to_numpy()
            assert actual.tobytes() == values.tobytes(), (i, column)


@pytest.mark.parametrize(
    ("survey", "service", "main_draw", "service_draw", "wages", "ira"),
    [
        ([0, 50_000], [0, 0], 0, 100_000, [50_000, 0], [100, 200]),
        ([200, 100], [-5, 0], 300, -500, [50, 0], [100, 200]),
    ],
)
def test_deductions_follow_each_filers_net_business_profit(
    survey, service, main_draw, service_draw, wages, ira
):
    frame = _two_person_frame(1).with_columns(
        "person",
        age=40,
        **{_MAIN: survey * 2, _SERVICE: service * 2, _WAGES: wages * 2},
    )
    draws = pd.DataFrame(
        [
            {
                _WAGES: sum(wages),
                _MAIN: main_draw,
                _IRA: 300,
                _PENSION: 20_000,
                _SSTB: 1,
                _SERVICE: service_draw,
            }
        ],
        dtype=float,
    )
    placed = _arm_rows(_place_business(frame, draws), "person")
    other = draws.drop(columns=[_IRA, _PENSION])
    baseline = _arm_rows(_place_business(frame, other), "person")
    pd.testing.assert_frame_equal(
        placed[list(other)], baseline[list(other)], check_exact=True
    )
    np.testing.assert_array_equal(placed[_MAIN], [0, 0] if not main_draw else survey)
    np.testing.assert_array_equal(
        placed[_SERVICE], [0, 100_000] if not main_draw else [-500, 0]
    )
    np.testing.assert_array_equal(placed[_PENSION], [0, 20_000])
    np.testing.assert_array_equal(placed[_IRA], ira)


def test_schedule_c_survives_placement_bounds_and_pin() -> None:
    from microcosm.build.us_runtime import US_SOURCE_MANIFEST

    stage = US_SOURCE_MANIFEST.stage_map()["puf_tax_detail"]
    assert {_MAIN, _SERVICE}.isdisjoint(stage.nonnegative_outputs)
    assert "employment_income_before_lsr" in stage.nonnegative_outputs
    frame = _two_person_frame(21)
    own = np.tile([-3.0, -1.0], len(frame.person) // 2)
    frame = frame.with_columns("person", age=40, **{_MAIN: own})
    index = _predictions(frame).index
    loss = np.arange(len(index)) < 10
    wages = "employment_income_before_lsr"
    draws = pd.DataFrame(
        {
            _MAIN: np.where(loss, -400, 500),
            _SERVICE: np.where(loss, 100, -100),
            wages: -50.0,
        },
        index=index,
        dtype=float,
    )
    draws.loc[index[-1], _MAIN] = 100
    donor = draws.copy()
    donor[_MAIN] = np.where(loss, -700, 900)
    donor[wages] = 0
    donor["weight"] = 1.0
    donor["tax_unit_id"] = np.arange(len(index)) + 1
    # One draw hits the donor floor. The pin then scales by the sign of
    # the combined amount. The last draw breaks even.
    draws.loc[index[0], _MAIN] = -1_000
    diagnostics = []
    result = finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        draws,
        person_outputs=tuple(draws),
        tax_unit_outputs=(),
        tail_bound_diagnostics=diagnostics,
        # Leave wages outside the donor bounds to test their own clip.
        recipient_share_bound_outputs=(_MAIN, _SERVICE),
        donor_level_pin_outputs=(_MAIN,),
    )
    people = result.person
    copies = people[support_channel_column("person")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    np.testing.assert_array_equal(people.loc[~copies, _MAIN], own[~copies])
    placed = people.loc[copies]
    assert placed[wages].eq(0).all()
    weights = frame.resolve_weights("tax_unit").values[-len(index) :]
    losses, profits = weights[:10].sum(), weights[10:20].sum()
    factor = 600 * losses / (300 * losses + 300 * weights[0])
    expected_main = np.where(loss, -400 * factor, 1_000)
    expected_main[0] = -700 * factor
    expected_main[-1] = 100
    np.testing.assert_allclose(
        placed[_MAIN].to_numpy().reshape(-1, 2), expected_main[:, None] * [0.75, 0.25]
    )
    receipt = next(d for d in diagnostics if d["rule"] == "schedule_c_by_sign")
    for stage, negative, positive in (
        ("before", -300 * losses - 600 * weights[0], 400 * profits),
        ("after", -600 * losses, 800 * profits),
    ):
        for sign, count, dollars in (
            ("positive", profits, positive),
            ("negative", losses, negative),
            ("zero", weights[-1], 0),
        ):
            assert receipt[stage][sign] == {
                "weighted_returns": pytest.approx(count),
                "weighted_dollars": pytest.approx(dollars),
                "withheld": False,
            }


@pytest.mark.parametrize(("main", "service"), [(-200, 0), (0, -200), (-250, 50)])
def test_business_activity_and_flags_follow_the_spouse_with_a_loss(main, service):
    frame = _two_person_frame(2)
    # The spouse alone reported a business, once a profit and once a loss.
    frame = frame.with_columns(
        "person", age=40, **{_SIGNED: 0.0, _MAIN: np.tile([0.0, 60.0, 0.0, -60.0], 2)}
    )
    flags = (
        "self_employment_income_would_be_qualified",
        "sstb_self_employment_income_would_be_qualified",
        "business_is_sstb",
    )
    pools = ("unadjusted_basis_qualified_property", "w2_wages_from_qualified_business")
    draws = pd.DataFrame(
        {
            _MAIN: main,
            **dict.fromkeys(flags, 1),
            _SERVICE: service,
            **dict.fromkeys(pools, 70),
        },
        index=_predictions(frame).index,
        dtype=float,
    )
    donor = draws.assign(weight=1.0, tax_unit_id=[1, 2])
    diagnostics = []
    result = finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        draws,
        person_outputs=tuple(draws),
        tax_unit_outputs=(),
        tail_bound_diagnostics=diagnostics,
    )
    placed = _arm_rows(result, "person")
    for column, amount in draws.iloc[0].items():
        np.testing.assert_allclose(
            placed[column], [0, amount, 0, amount], err_msg=column
        )
    receipt = next(d for d in diagnostics if d["rule"] == "schedule_c_by_sign")
    for stage in ("before", "after"):
        for cell in receipt[stage].values():
            assert cell == {
                "withheld": True,
                "weighted_returns": None,
                "weighted_dollars": None,
            }


def test_schedule_c_receipt_requires_regular_donors_and_both_raw_signs():
    values = np.repeat([-1.0, 1.0], 10)
    for disclosed, raw in ((False, values), (True, np.abs(values))):
        receipt = puf_support_module._schedule_c_receipt(
            raw, values, np.ones(20), disclosed=disclosed
        )
        for stage in ("before", "after"):
            assert all(cell["withheld"] for cell in receipt[stage].values())


def test_service_amount_follows_a_loss_without_a_service_flag():
    frame = _two_person_frame(1).with_columns(
        "person", age=40, **{_MAIN: [0.0, -10.0, 0.0, -10.0]}
    )
    draws = pd.DataFrame(
        {_MAIN: [-150.0], _SERVICE: [-50.0]}, index=_predictions(frame).index
    )
    result = finalize_us_puf_tax_detail_predictions(
        frame,
        draws.assign(weight=1.0, tax_unit_id=1),
        draws,
        person_outputs=tuple(draws),
        tax_unit_outputs=(),
        tail_bound_diagnostics=[],
    )
    np.testing.assert_array_equal(_arm_rows(result, "person")[_SERVICE], [0, -50])


@pytest.mark.parametrize(
    "column",
    [
        "casualty_loss",
        "traditional_ira_contributions_desired",
        "self_employed_pension_contributions_desired",
    ],
)
def test_business_losses_supply_no_positive_earnings_basis(column):
    weights = puf_support_module._nonnegative_allocation_basis_values(
        pd.Series([-10, 0, 50]), output_column=column, basis_column=_MAIN
    )
    np.testing.assert_array_equal(weights, [0, 0, 50])
