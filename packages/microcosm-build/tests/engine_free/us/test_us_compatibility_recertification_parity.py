"""The recertification scorer copies three release-tool rules; hold them equal.

``microcosm.data.compatibility_recertification`` scores SOI rows with the
release tool's signed-component rule and its register of SOI concepts that
are one engine variable less another, and refuses the release tool's
population-aggregate formulas in batch engines. The data shard cannot import
the tool, so it carries copies, and these tests are what keeps them the
tool's. Because two copies can share one error, the properties of SOI's
income tax after credits also run on inputs built with the engine's own
float32 arithmetic.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.data import compatibility_recertification as recert
from test_support.microcosm_build.us_post_export_scoring import _load_builder_module


@pytest.fixture(scope="module")
def release_tool():
    return _load_builder_module()


def test_population_aggregate_variables_are_the_release_tools(release_tool):
    assert recert.POPULATION_AGGREGATE_VARIABLES == (
        release_tool.US_POPULATION_AGGREGATE_VARIABLES
    )
    assert set(recert.STATE_AGGREGATE_VARIABLES) <= set(
        release_tool.US_POPULATION_AGGREGATE_VARIABLES
    )


_SOURCES = sorted(
    {
        "adjusted_gross_income",
        "rent_and_royalty_net_income",
        "capital_gains_losses",
        "business_net_losses",
        "estate_losses",
        "partnership_and_s_corp_losses",
        "rent_and_royalty_net_losses",
        "miscellaneous_losses",
        "income_tax",
        "income_tax_after_nonrefundable_credits",
        "eitc",
        "ctc",
        "employment_income",
        "taxable_social_security",
    }
)


@settings(max_examples=300, deadline=None)
@given(
    values=st.lists(
        st.floats(-1e12, 1e12, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=16,
    ),
    source=st.sampled_from(_SOURCES),
)
def test_signed_component_is_the_release_tools(release_tool, values, source):
    np.testing.assert_array_equal(
        recert.signed_component(values, source),
        release_tool._signed_component(np.asarray(values), source),
    )


def test_soi_difference_concepts_are_the_release_tools(release_tool):
    assert recert.SOI_DIFFERENCE_CONCEPTS == release_tool.SOI_DIFFERENCE_CONCEPTS
    assert not set(recert.SOI_DIFFERENCE_CONCEPTS) & set(release_tool.SOI_VARIABLE_MAP)


_AMOUNTS = st.floats(-1e12, 1e12, allow_nan=False, allow_infinity=False)


@settings(max_examples=300, deadline=None)
@given(
    pairs=st.lists(st.tuples(_AMOUNTS, _AMOUNTS), min_size=1, max_size=16),
    concept=st.sampled_from(sorted(recert.SOI_DIFFERENCE_CONCEPTS)),
)
def test_difference_rows_score_as_the_release_tool_builds_them(
    release_tool, pairs, concept
):
    """Both sides floor the minuend less the subtrahend at zero, round it to
    whole dollars and take the SOI column's positive part."""

    minuend, subtrahend = (np.asarray(column) for column in zip(*pairs, strict=True))
    built = release_tool._signed_component(
        release_tool.soi_difference_concept_values(minuend, subtrahend), concept
    )
    scored = recert.signed_component(
        recert.combine_metric_values(
            "positive_whole_dollar_difference", [minuend, subtrahend]
        ),
        concept,
    )
    np.testing.assert_array_equal(scored, built)


# policyengine-us 2.2.1 computes every tax variable in float32. The helpers
# below repeat its arithmetic for the variables line 22 depends on, so the
# properties hold for the values the engine returns, not only for exact ones.
_CONCEPT = "income_tax_after_nonrefundable_credits"
_F32 = np.float32
_TAX = st.floats(0.0, 1e7, allow_nan=False, allow_infinity=False, width=32)


def _engine_capped_credits(tax, credits):
    """``income_tax_capped_non_refundable_credits``: the credits less
    ``income_tax_unavailable_non_refundable_credits``, which is
    ``-min(tax, credits) + credits``, in float32."""

    tax, credits = _F32(tax), _F32(credits)
    return credits - (-np.minimum(tax, credits) + credits)


def _engine_credits(tax, potentials, ctc):
    """``income_tax_non_refundable_credits`` and whether the credits reach the tax.

    Each of ``potentials`` is a credit the engine limits to the tax its
    preceding credits leave, ``max(tax - preceding, 0)``, as
    ``cdcc_credit_limit`` and the other ``*_credit_limit`` variables do, with
    the preceding credits added in list order. ``ctc``, when given, comes last
    as the nonrefundable CTC: ``ctc - refundable_ctc`` with a refundable part of
    ``ctc - min(ctc, ctc_limiting_tax_liability)`` (the phase-in and the
    refundable maximum not binding), so the same float32 cancellation as the
    cap. Every step runs in float32.
    """

    tax = _F32(tax)
    credits, reached = [], False
    for potential in potentials:
        preceding = _F32(0.0)
        for credit in credits:
            preceding = _F32(preceding + credit)
        limit = np.maximum(_F32(tax - preceding), _F32(0.0))
        reached = reached or _F32(potential) >= limit
        credits.append(np.minimum(_F32(potential), limit))
    if ctc is not None:
        preceding = _F32(0.0)
        for credit in credits:
            preceding = _F32(preceding + credit)
        liability = np.maximum(_F32(tax - preceding), _F32(0.0))
        ctc = _F32(ctc)
        reached = reached or ctc >= liability
        credits.append(_F32(ctc - _F32(ctc - np.minimum(ctc, liability))))
    total = _F32(0.0)
    for credit in credits:
        total = _F32(total + credit)
    return total, reached


def _line_22(release_tool, tax, credits):
    return release_tool.soi_difference_concept_values(
        np.asarray(tax, dtype=np.float32), np.asarray(credits, dtype=np.float32)
    )


def test_the_register_reads_the_uncapped_credits(release_tool):
    """The engine's float32 cap leaves a residue where credits exceed the tax.

    A 2024 head of household with $22,040.40 of wages, two children and
    $3,456.78 of child care gets $14.04 of tax before credits and $1,082.98
    of nonrefundable credits from the engine (the engine scenario test
    ``test_us_soi_income_tax_concept`` runs that household). Tax less the
    capped credits comes out at 4.9e-05, which a returns row would count;
    line 22 from the uncapped credits is zero.
    """

    tax, credits = _F32(14.039843559265137), _F32(1_082.97998046875)
    assert np.float64(tax) - np.float64(_engine_capped_credits(tax, credits)) > 0
    assert release_tool.SOI_DIFFERENCE_CONCEPTS[_CONCEPT] == (
        "income_tax_before_credits",
        "income_tax_non_refundable_credits",
    )
    assert _line_22(release_tool, [tax], [credits]).tolist() == [0.0]


@settings(max_examples=500, deadline=None)
@given(tax=_TAX, credits=_TAX)
def test_line_22_is_whole_dollars_between_zero_and_the_tax(release_tool, tax, credits):
    """Invariant 1: 0 <= line 22 <= the tax rounded to whole dollars."""

    value = float(_line_22(release_tool, [tax], [credits])[0])
    assert value >= 0.0
    assert value == np.floor(value)
    assert value <= np.floor(np.float64(_F32(tax)) + 0.5)


@settings(max_examples=500, deadline=None)
@given(tax=_TAX, credits=_TAX)
def test_credits_that_reach_the_tax_leave_no_line_22_tax(release_tool, tax, credits):
    """Invariant 2: where the engine's credits reach its tax, at any size up to
    $10M, line 22 is zero and the unit is no return with tax, whatever residue
    the engine's float32 cap leaves; otherwise line 22 is their difference
    rounded half up."""

    value = _line_22(release_tool, [tax], [credits])
    if _F32(credits) >= _F32(tax):
        assert value.tolist() == [0.0]
        assert release_tool._soi_component_row(
            value, _CONCEPT, indicator=True
        ).tolist() == [0.0]
    else:
        exact = np.float64(_F32(tax)) - np.float64(_F32(credits))
        assert value.tolist() == [np.floor(exact + 0.5)]


@settings(max_examples=500, deadline=None)
@given(
    tax=st.floats(0.0, 2_090_000.0, allow_nan=False, width=32),
    potentials=st.lists(
        st.floats(0.0, 2_500_000.0, allow_nan=False, width=32), max_size=4
    ),
    ctc=st.none() | st.floats(0.0, 50_000.0, allow_nan=False, width=32),
)
def test_credits_limited_to_the_tax_leave_no_line_22_tax(
    release_tool, tax, potentials, ctc
):
    """Invariant 3: credits the engine limits one by one to the tax, or the
    nonrefundable CTC it nets from the refundable part, can use up the tax
    and leave a float32 residue; whole-dollar rounding clears it while the
    tax stays under $2.09M."""

    credits, reached = _engine_credits(tax, potentials, ctc)
    value = float(_line_22(release_tool, [tax], [credits])[0])
    if reached:
        assert value == 0.0
    else:
        exact = float(_F32(tax)) - sum(float(_F32(p)) for p in potentials)
        exact -= 0.0 if ctc is None else float(_F32(ctc))
        assert abs(value - max(exact, 0.0)) <= 1.0


_PAIRS = st.lists(st.tuples(_TAX, _TAX), min_size=1, max_size=32)


@settings(max_examples=300, deadline=None)
@given(tax=_TAX, credits=_TAX, more=_TAX)
def test_line_22_rises_with_the_tax_and_falls_with_the_credits(
    release_tool, tax, credits, more
):
    """Invariant 4: monotone in each input."""

    rule = release_tool.soi_difference_concept_values
    base = rule([tax], [credits])[0]
    assert rule([tax + more], [credits])[0] >= base
    assert rule([tax], [credits + more])[0] <= base


@settings(max_examples=300, deadline=None)
@given(
    pairs=_PAIRS,
    weights=st.lists(st.floats(0.0, 1e5, allow_nan=False), min_size=32, max_size=32),
    mask=st.lists(st.booleans(), min_size=32, max_size=32),
)
def test_returns_with_tax_after_credits_never_outnumber_returns_with_tax_before(
    release_tool, pairs, weights, mask
):
    """Invariant 5: a returns row counts a unit exactly when its amount row
    adds a dollar or more, and N06500 <= N05800 unit by unit, so on every
    mask and weighting."""

    tax, credits = (np.asarray(column) for column in zip(*pairs, strict=True))
    weight = np.asarray(weights[: len(tax)])
    selected = np.asarray(mask[: len(tax)])
    line_22 = _line_22(release_tool, tax, credits)
    amount = release_tool._soi_component_row(line_22, _CONCEPT, indicator=False)
    returns = release_tool._soi_component_row(line_22, _CONCEPT, indicator=True)
    with_tax_before = release_tool._soi_component_row(
        tax.astype(np.float32), "income_tax_before_credits", indicator=True
    )
    np.testing.assert_array_equal(returns, (amount >= 1.0).astype(np.float64))
    assert np.all(returns <= with_tax_before)
    assert np.dot(weight, returns * selected) <= np.dot(
        weight, with_tax_before * selected
    )
