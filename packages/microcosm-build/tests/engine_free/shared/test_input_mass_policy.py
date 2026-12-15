"""The shared input-mass rule, for any country (microcosm#2088).

Properties of :func:`current_build_input_mass_parity_gate` and its declared
comparison terms, with past cases as fixed examples. No country's values:
the gate takes every threshold, receipt and term from its caller.
"""

from __future__ import annotations

from datetime import date

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.input_mass_policy import (
    INPUT_MASS_COLUMN_CLASSES,
    INPUT_MASS_FAILING_CLASSES,
    CarrierWithholding,
    ComparisonTerms,
    CurrentBuildReference,
    InputMassParityPolicy,
    InputMassReference,
    SplitTerm,
    SummedTerm,
    TermCarriers,
    current_build_input_mass_parity_gate,
    split_counts_both,
)

_NOW = date(2026, 12, 15)
_REFERENCE_KIND = CurrentBuildReference(
    name="current_build", scope_note="The current build of the line (test)."
)
_IN_FORCE = ("2026-12-01", "2027-06-01")
_EXPIRED = ("2026-01-01", "2026-06-01")
_PREMATURE = ("2027-01-01", "2027-06-01")


def _receipt(window=_IN_FORCE) -> dict[str, str]:
    return {
        "reason": "A reviewed column in a generated comparison.",
        "approved_by": "María Juaristi",
        "adjudication": "microcosm#2088 property test",
        "approved_on": window[0],
        "expires_on": window[1],
    }


def _reference(totals) -> InputMassReference:
    return InputMassReference(
        totals=totals,
        filename="build.h5",
        revision="currentbuild",
        sha256="a" * 64,
        vintage="2024",
        label="line@currentbuild",
    )


def _gate(candidate, reference_totals, *, tolerance, floor, drop, receipts=None, **kw):
    reference = _reference(reference_totals)
    return current_build_input_mass_parity_gate(
        candidate,
        reference,
        descriptor=_REFERENCE_KIND.descriptor_for(reference),
        policy=InputMassParityPolicy(
            relative_tolerance=tolerance,
            minimum_reference_total=floor,
            maximum_relative_drop=drop,
            reviewed_exclusions=receipts or {},
        ),
        candidate_name="candidate",
        now=_NOW,
        **kw,
    )


def _failed_columns(gate) -> set[str]:
    return {line.split(":", 1)[0] for line in gate.failures if ":" in line}


_TOTALS = st.sampled_from([-40.0, 0.5, 1.0, 4.0, 10.0, 250.0])
_FACTORS = st.sampled_from([None, 0.0, 0.05, 0.2, 0.5, 0.95, 1.0, 1.4, 3.0, -1.0])
_TOLERANCES = st.sampled_from([0.0, 0.1, 0.5, 1.0, 5.998])
_FLOORS = st.sampled_from([0.0, 1.0, 50.0])
_DROPS = st.sampled_from([0.0, 0.5, 0.9, 1.0])


@settings(max_examples=300, deadline=None)
@given(
    reference=_TOTALS,
    factor=_FACTORS,
    tolerance=_TOLERANCES,
    floor=_FLOORS,
    drop=_DROPS,
)
# microcosm#278: a rebuilt artifact zeroes an input column no target binds.
@example(reference=250.0, factor=0.0, tolerance=5.998, floor=1.0, drop=0.9)
# A sign change: no drop limit up to one admits it (the misc income case).
@example(reference=10.0, factor=-1.0, tolerance=5.998, floor=1.0, drop=1.0)
def test_a_column_passes_only_present_nonzero_in_band_and_within_the_drop(
    reference, factor, tolerance, floor, drop
) -> None:
    candidate = {} if factor is None else {"column": reference * factor}
    gate = _gate(
        candidate, {"column": reference}, tolerance=tolerance, floor=floor, drop=drop
    )
    judged = abs(reference) > floor
    if not judged or factor is None or candidate["column"] == 0.0:
        fails = judged
    else:
        drift = (candidate["column"] - reference) / abs(reference)
        fails = abs(drift) > tolerance or drift < -drop
    assert ("column" in _failed_columns(gate)) is fails
    assert gate.passed is not fails


@settings(max_examples=300, deadline=None)
@given(
    reference=_TOTALS,
    factor=_FACTORS,
    tolerance=_TOLERANCES,
    floor=_FLOORS,
    drop=_DROPS,
    window=st.sampled_from([_IN_FORCE, _EXPIRED, _PREMATURE]),
    carried=st.booleans(),
)
def test_a_receipt_fails_when_stale_expired_or_premature_and_is_dormant_off_the_surface(
    reference, factor, tolerance, floor, drop, window, carried
) -> None:
    candidate = {} if factor is None else {"column": reference * factor}
    reference_totals = {"column": reference} if carried else {"other": 100.0}
    candidate.setdefault("other", 100.0)
    receipts = {"column": _receipt(window)}
    gate = _gate(
        candidate,
        reference_totals,
        tolerance=tolerance,
        floor=floor,
        drop=drop,
        receipts=receipts,
    )
    without = _gate(
        candidate, reference_totals, tolerance=tolerance, floor=floor, drop=drop
    )
    in_force = window == _IN_FORCE
    on_surface = carried and abs(reference) > floor
    assert (gate.details["expired_exclusions"] == ["column"]) is (window == _EXPIRED)
    assert (gate.details["premature_exclusions"] == ["column"]) is (
        window == _PREMATURE
    )
    assert (gate.details["dormant_exclusions"] == ["column"]) is (
        in_force and not on_surface
    )
    stale = in_force and on_surface and "column" not in _failed_columns(without)
    assert (gate.details["stale_exclusions"] == ["column"]) is stale
    if in_force and not stale:
        # A live receipt clears the column's own failures, and nothing else.
        assert gate.passed
    if not in_force:
        # Out of force, the receipt suppresses nothing.
        assert _failed_columns(without) <= _failed_columns(gate)
        assert not gate.passed


_COLUMNS = ("long", "short", "partnership", "s_corp", "other")


@settings(max_examples=300, deadline=None)
@given(
    totals=st.dictionaries(st.sampled_from(_COLUMNS), _TOTALS, max_size=5),
    members_alone=st.booleans(),
)
def test_a_summed_term_carries_the_sum_where_its_column_is(
    totals, members_alone
) -> None:
    terms = ComparisonTerms(
        summed=(
            SummedTerm(
                column="long", columns=("long", "short"), members_alone=members_alone
            ),
        )
    )
    summed = terms.summed_totals(totals)
    if "long" in totals:
        assert summed["long"] == totals["long"] + totals.get("short", 0.0)
    else:
        # A side that lost the column stays without it: the gate refuses it.
        assert "long" not in summed
    if members_alone:
        assert summed.get("short") == totals.get("short")
    else:
        assert "short" not in summed
    assert {c: v for c, v in summed.items() if c not in ("long", "short")} == {
        c: v for c, v in totals.items() if c not in ("long", "short")
    }


@settings(max_examples=300, deadline=None)
@given(
    candidate_total=_TOTALS | st.just(0.0) | st.none(),
    reference_split_total=_TOTALS | st.just(0.0),
    candidate_carries=st.booleans(),
    reference_carries=st.booleans(),
)
def test_a_split_term_counts_both_only_against_a_reference_without_the_split(
    candidate_total, reference_split_total, candidate_carries, reference_carries
) -> None:
    term = SplitTerm(column="partnership", split_column="s_corp")
    candidate = (
        {} if candidate_total is None else {"partnership": candidate_total}
    ) | {"s_corp": 3.0}
    reference = {"partnership": 10.0, "s_corp": reference_split_total}
    carriers = TermCarriers(
        candidate={"partnership": candidate_carries},
        reference={"s_corp": reference_carries},
    )
    inconsistent = (candidate_total not in (None, 0.0) and not candidate_carries) or (
        reference_split_total != 0.0 and not reference_carries
    )
    if inconsistent:
        # A record carries every nonzero total.
        with pytest.raises(ValueError, match="no .* record"):
            split_counts_both(term, candidate, reference, carriers)
        return
    counts = split_counts_both(term, candidate, reference, carriers)
    assert counts is (
        candidate_total is not None and candidate_carries and not reference_carries
    )
    aligned = ComparisonTerms(split=(term,)).on_reference_terms(
        candidate, reference, carriers
    )
    if counts:
        assert aligned["partnership"] == candidate_total + 3.0
    else:
        assert aligned == candidate


@settings(max_examples=200, deadline=None)
@given(
    candidate=st.dictionaries(st.sampled_from(_COLUMNS), _TOTALS, max_size=5),
    reference=st.dictionaries(st.sampled_from(_COLUMNS), _TOTALS, min_size=1),
    members_alone=st.booleans(),
    reference_carries_split=st.booleans(),
    tolerance=_TOLERANCES,
    drop=_DROPS,
)
def test_the_gate_on_terms_judges_the_totals_on_those_terms(
    candidate, reference, members_alone, reference_carries_split, tolerance, drop
) -> None:
    terms = ComparisonTerms(
        summed=(
            SummedTerm(
                column="long", columns=("long", "short"), members_alone=members_alone
            ),
        ),
        split=(SplitTerm(column="partnership", split_column="s_corp"),),
    )
    carriers = TermCarriers(
        candidate={"partnership": True},
        reference={
            "s_corp": reference_carries_split or reference.get("s_corp", 0.0) != 0.0
        },
    )
    aligned_candidate, aligned_reference, counts = terms.apply(
        candidate, reference, carriers
    )
    if not aligned_reference:
        return
    on_terms = _gate(
        candidate,
        reference,
        tolerance=tolerance,
        floor=1.0,
        drop=drop,
        terms=terms,
        term_carriers=carriers,
    )
    aligned = _gate(
        aligned_candidate, aligned_reference, tolerance=tolerance, floor=1.0, drop=drop
    )
    assert on_terms.passed == aligned.passed
    assert on_terms.failures == aligned.failures
    assert on_terms.details["worst_drifts"] == aligned.details["worst_drifts"]
    assert {key: on_terms.details[key] for key in counts} == counts


def test_the_15_december_long_term_split_passes_as_its_sum() -> None:
    """The 15 December sample of microcosm#2088: long-term gains alone moved
    past a 0.5 band while their sum with short-term gains stayed inside it.
    Graded only as the sum, the split no target binds does not fail."""

    reference = {"long": 100.0, "short": 20.0}
    candidate = {"long": 150.5, "short": -10.0}
    sum_only = ComparisonTerms(
        summed=(
            SummedTerm(column="long", columns=("long", "short"), members_alone=False),
        )
    )
    alone = _gate(candidate, reference, tolerance=0.5, floor=1.0, drop=0.9)
    as_sum = _gate(
        candidate,
        reference,
        tolerance=0.5,
        floor=1.0,
        drop=0.9,
        terms=sum_only,
        term_carriers=None,
    )
    assert {"long", "short"} <= _failed_columns(alone)
    assert as_sum.passed, as_sum.failures
    assert as_sum.details["long_counts"] == ["long", "short"]


def test_a_term_may_not_name_a_structural_column() -> None:
    terms = ComparisonTerms(
        summed=(
            SummedTerm(column="long", columns=("long", "row_id"), members_alone=True),
        )
    )
    with pytest.raises(ValueError, match="structural columns"):
        _gate(
            {"long": 1.0},
            {"long": 1.0},
            tolerance=0.5,
            floor=0.0,
            drop=0.9,
            structural_columns={"row_id"},
            terms=terms,
        )


def test_comparison_terms_read_their_declaration_back() -> None:
    declared = {
        "summed": {"long": {"columns": ["long", "short"], "members_alone": False}},
        "split": {"partnership": "s_corp"},
    }
    terms = ComparisonTerms.from_declaration(declared)
    assert terms.declaration() == declared
    with pytest.raises(ValueError, match="more than once"):
        ComparisonTerms.from_declaration(
            {
                "summed": {
                    "long": {"columns": ["long", "s_corp"], "members_alone": True}
                },
                "split": {"partnership": "s_corp"},
            }
        )


_CLASS_COLUMNS = ("a", "b", "c", "d", "e")


@settings(max_examples=300, deadline=None)
@given(
    reference=st.dictionaries(st.sampled_from(_CLASS_COLUMNS), _TOTALS, min_size=1),
    factors=st.dictionaries(st.sampled_from(_CLASS_COLUMNS), _FACTORS),
    extra=st.dictionaries(st.sampled_from(("f", "g")), _TOTALS, max_size=2),
    receipts=st.dictionaries(
        st.sampled_from(_CLASS_COLUMNS),
        st.sampled_from([_IN_FORCE, _EXPIRED, _PREMATURE]),
        max_size=3,
    ),
    tolerance=_TOLERANCES,
    floor=_FLOORS,
    drop=_DROPS,
)
def test_the_column_classes_are_the_gates_verdicts(
    reference, factors, extra, receipts, tolerance, floor, drop
) -> None:
    candidate = {
        column: total * factors.get(column, 1.0)
        for column, total in reference.items()
        if factors.get(column, 1.0) is not None
    } | extra
    gate = _gate(
        candidate,
        reference,
        tolerance=tolerance,
        floor=floor,
        drop=drop,
        receipts={column: _receipt(window) for column, window in receipts.items()},
        drift_table=True,
    )
    table = {row["column"]: row for row in gate.details["drift_table"]}
    assert set(table) == set(reference) | set(candidate)
    assert {row["class"] for row in table.values()} <= set(INPUT_MASS_COLUMN_CLASSES)
    failing = {
        column
        for column, row in table.items()
        if row["class"] in INPUT_MASS_FAILING_CLASSES
    }
    assert {line.split(":", 1)[0] for line in gate.failures} & set(table) == failing
    for column, drift in gate.details["worst_drifts"].items():
        assert table[column]["drift"] == drift


def test_a_withheld_column_is_in_the_drift_table_by_name_only() -> None:
    reference = InputMassReference(
        totals={"common": 10.0, "rare": 4.0},
        filename="build.h5",
        revision="currentbuild",
        sha256="a" * 64,
        vintage="2024",
        label="line@currentbuild",
        carriers={"common": 900, "rare": 40},
    )
    gate = current_build_input_mass_parity_gate(
        {"common": 11.0, "rare": 40.0},
        reference,
        descriptor=_REFERENCE_KIND.descriptor_for(reference),
        policy=InputMassParityPolicy(
            relative_tolerance=0.5,
            minimum_reference_total=0.0,
            maximum_relative_drop=0.9,
        ),
        candidate_name="candidate",
        now=_NOW,
        candidate_carriers={"common": 950, "rare": 1},
        withholding=CarrierWithholding(
            floor=3, failure_text="{column}: withheld (fewer than three carriers)."
        ),
        drift_table=True,
    )
    rows = {row["column"]: row for row in gate.details["drift_table"]}
    assert rows["rare"] == {"column": "rare", "class": "out_of_band", "drift": None}
    assert rows["common"]["drift"] == pytest.approx(0.1)
    assert gate.failures == ("rare: withheld (fewer than three carriers).",)


def test_the_drift_table_is_opt_in() -> None:
    gate = _gate({"a": 1.0}, {"a": 1.0}, tolerance=0.5, floor=0.0, drop=0.9)
    assert "drift_table" not in gate.details
