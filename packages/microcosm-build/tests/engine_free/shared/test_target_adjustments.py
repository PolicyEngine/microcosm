"""A target's adjustments as typed data (review of microcosm#1791, step 3).

One property holds the rule with made-up rescales: a target that takes at
most one control and then at most one aging has its source value times every
factor, the metadata of each rescale's record in the order applied, and the
saved form of a plain target with that metadata; any other order refuses. A
second property holds the period of a control. The review's cases are fixed
examples: a state AGI band rebased onto its state total (a count, not aged),
a district row of a parent that no rule rebased (aged), and a row that a
second rule would rebase.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.target_adjustments import (
    AGING,
    CONTROL,
    KINDS,
    PublishedTotal,
    Rescale,
    SumOfRows,
    adjust,
    as_adjusted,
    made,
    saved,
    with_period,
)
from microcosm.calibrate import TargetSpec

_FACTOR = st.sampled_from(
    (0.5, 0.9845589348587789, 1.0, 1.0040532610575976, 1.08721346938244, 2.0)
)
_PERIOD = st.sampled_from(("2022", "2023", "2024"))
_SOURCE_PERIOD = "2023"


def _target(value: float = 100.0) -> TargetSpec:
    return TargetSpec(
        name="state_06_amount",
        entity="tax_unit",
        value=value,
        measure="amount",
        period=2024,
        source="test",
        family="irs_soi",
        signed=value < 0,
        metadata={"source_period": _SOURCE_PERIOD, "state_fips": "06"},
    )


def _rescale(kind: str, index: int, factor: float, to_period: str | None) -> Rescale:
    return Rescale(
        rule=f"{kind}_{index}",
        factor=factor,
        control=f"parent_{index}",
        denominator=SumOfRows(f"{kind}_{index}", 1.0),
        to_period=to_period,
        kind=kind,
    )


def _record(kind: str, index: int, factor: float) -> dict[str, str]:
    return {f"{kind}_{index}_factor": repr(factor), f"{kind}_{index}_rule": kind}


_STEP = st.tuples(st.sampled_from(KINDS), _FACTOR, st.one_of(st.none(), _PERIOD))


@settings(max_examples=300, deadline=None)
@given(
    source=st.sampled_from((100.0, -2.5, 0.0, 1e9)),
    steps=st.lists(_STEP, max_size=3),
)
@example(
    source=19010.0, steps=[(CONTROL, 1.0040532610575976, "2023"), (AGING, 1.0, None)]
)
@example(
    source=576259000.0,
    steps=[(CONTROL, 1.0109536186650645, None), (AGING, 1.03324584426947, "2024")],
)
@example(source=50.0, steps=[(CONTROL, 2.0, "2023"), (CONTROL, 1.004, None)])
def test_a_target_is_its_source_value_times_its_factors(source, steps) -> None:
    """At most one control, then at most one aging: the value is the source
    value times each factor, and the record of each rescale is in the
    metadata, in order. The saved form is a plain target with the same bytes,
    equal to the typed one. Any other order refuses."""

    kinds = [kind for kind, _factor, _period in steps]
    legal = (
        kinds.count(CONTROL) <= 1
        and kinds.count(AGING) <= 1
        and (AGING not in kinds or kinds[-1] == AGING)
    )
    target = _target(source)
    value = source
    metadata = dict(target.metadata)
    try:
        for index, (kind, factor, to_period) in enumerate(steps):
            record = _record(kind, index, factor)
            target = adjust(
                target, _rescale(kind, index, factor, to_period), record=record
            )
            value *= factor
            metadata.update(record)
    except ValueError as error:
        assert not legal
        assert re.search(
            "a row takes one control|aged twice|after its aging", str(error)
        )
        return
    assert legal
    typed = as_adjusted(target)
    assert typed.source_value == source
    assert typed.value == value
    assert math.isclose(typed.value, source * typed.factor, rel_tol=1e-12, abs_tol=1e-9)
    assert list(typed.metadata.items()) == list(metadata.items())
    assert [item.kind for item in typed.adjustments] == kinds
    plain = saved(typed)
    assert type(plain) is TargetSpec
    assert plain == typed and typed == plain
    assert json.dumps(plain.to_dict()) == json.dumps(typed.to_dict())
    periods = [period for _kind, _factor, period in steps if period is not None]
    assert typed.value_period(_SOURCE_PERIOD) == (
        periods[-1] if periods else _SOURCE_PERIOD
    )


@settings(max_examples=200, deadline=None)
@given(factor=_FACTOR, first=_PERIOD, second=_PERIOD, aged=st.booleans())
def test_a_control_leaves_its_value_at_one_period(factor, first, second, aged) -> None:
    """A control takes one period, and a second one refuses: a row takes one
    control. A restamp corrects the period. A plain target takes the keys
    only, and a typed target with no control takes no period."""

    target = adjust(_target(), Rescale("bridge", factor, "parent"), record={"f": "1"})
    if aged:
        target = adjust(target, Rescale("aging", 1.0, "not_dollar_amount", kind=AGING))
    at_period = with_period(target, first, record={"uprating_to_period": first})
    assert at_period.control_rescale.to_period == first
    assert at_period.value_period(_SOURCE_PERIOD) == first
    assert at_period.metadata["uprating_to_period"] == first
    assert at_period.value == target.value
    with pytest.raises(ValueError, match="a row takes one control"):
        with_period(at_period, second)
    corrected = with_period(
        at_period, second, record={"uprating_to_period": second}, correct=True
    )
    assert corrected.control_rescale.to_period == second
    assert corrected.metadata["uprating_to_period"] == second
    with pytest.raises(ValueError, match="no period to correct"):
        with_period(target, second, correct=True)
    plain = with_period(_target(), first, record={"uprating_to_period": first})
    assert type(plain) is TargetSpec
    assert plain.metadata["uprating_to_period"] == first
    with pytest.raises(ValueError, match="no control"):
        with_period(as_adjusted(_target()), first)


def test_a_new_target_takes_none_of_the_record_of_the_target_it_copies() -> None:
    """A county row made from its state row (``replace(parent, ...)``) holds
    its own source value and its own rescale, not the state row's."""

    parent = adjust(
        _target(),
        Rescale("national_bridge", 2.0, "national", PublishedTotal("own_total", 9.0)),
    )
    county = made(
        replace(parent, name="county_06001", value=7.0),
        source_value=3.5,
        adjustments=(Rescale("county_bridge", 2.0, parent.name),),
    )
    assert county.source_value == 3.5
    assert [item.rule for item in county.adjustments] == ["county_bridge"]
    assert parent.source_value == 100.0


@pytest.mark.parametrize(
    ("rescale", "refusal"),
    [
        ({"rule": "", "factor": 1.0, "control": "p"}, "needs a rule id"),
        ({"rule": "r", "factor": 1.0, "control": ""}, "needs a control"),
        ({"rule": "r", "factor": math.inf, "control": "p"}, "has the factor inf"),
        ({"rule": "r", "factor": 1.0, "control": "p", "kind": "x"}, "of kind 'x'"),
    ],
)
def test_a_rescale_names_its_rule_control_and_a_finite_factor(rescale, refusal) -> None:
    with pytest.raises(ValueError, match=refusal):
        Rescale(**rescale)
