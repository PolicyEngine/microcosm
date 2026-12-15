"""Columns the input-mass gate compares only as a sum.

The calibration targets bind long-term and short-term capital gains only as
their sum, so the gate compares ``long_term_capital_gains_before_response`` as
long-term plus short-term gains on both sides
(``US_INPUT_MASS_SUMMED_COLUMNS``, PolicyEngine/microcosm#2088). The rule is
held as a property: grading a summed column is grading the hand-made sum, a
candidate that loses the column is still refused, and the dry-run preview
agrees with the gate. The fixed examples are the 5% sample of the build at
74701b1a3, whose long-term column alone drifts +51.1% against the 1 July 2026
reference at base weights.
"""

from __future__ import annotations

import importlib.util
from datetime import date, timedelta
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from microcosm.build.gates import input_mass_parity_gate
from microcosm.build.input_mass_policy import TermCarriers
from microcosm.build.us_runtime import release_gate_dry_run as dry
from microcosm.build.us_runtime.input_mass import (
    US_INPUT_MASS_SUMMED_COLUMNS,
    UsLine32Carriers,
    us_input_mass_on_summed_terms,
    us_input_mass_parity_gate,
    us_nonzero_shares_on_summed_terms,
)
from microcosm.build.us_runtime.input_mass_reference import (
    USInputMassReference,
    USReviewedExclusion,
    us_current_build_input_mass_parity_gate,
    us_export_input_mass_policy,
    us_totals_on_terms,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

LONG = "long_term_capital_gains_before_response"
SHORT = "short_term_capital_gains"
OTHER = "taxable_interest_income"
FLOOR = 1e9
TOLERANCE = 0.5
EXCLUDE_SHORT = {SHORT: "graded only inside the long-term sum"}
NO_SPLIT_CARRIERS = UsLine32Carriers(
    candidate_partnership_income=False, reference_s_corp_income=False
)

# The 5% sample of the build at 74701b1a3 at base weights, and its reference
# (populace_us_2024.h5, c2065b64, the release of 1 July 2026), from the sample's
# release-gate dry run of 15 December 2026.
SAMPLE_BASE = {LONG: 1306.170741990e9, SHORT: -13.560406887e9}
REFERENCE = {LONG: 864.397848733e9, SHORT: 118.072381357e9}

_total = st.floats(min_value=-2e12, max_value=2e12) | st.just(0.0)
_share = st.sampled_from([0.0, 0.01, 0.05, 0.2])


@st.composite
def _totals(draw, columns=(LONG, SHORT, OTHER)):
    """Totals over some of ``columns``: each one is present or absent."""
    return {column: draw(_total) for column in columns if draw(st.booleans())}


def _gate(candidate, reference, *, exclusions=EXCLUDE_SHORT, floor=FLOOR):
    return us_input_mass_parity_gate(
        candidate,
        reference,
        carriers=NO_SPLIT_CARRIERS,
        relative_tolerance=TOLERANCE,
        minimum_reference_total=floor,
        reviewed_exclusions=exclusions,
    )


def _record(reference):
    """A current-build record of ``reference``, one carrier each."""
    return USInputMassReference(
        totals=reference,
        filename="microcosm_us_2024.h5",
        revision="populace-us-2024-current",
        sha256="a" * 64,
        vintage="2024",
        label="microcosm-us-2024-national@populace-us-2024-current",
        carriers={name: 1 for name in reference},
    )


def _short_term_receipt():
    """A receipt in force today for the short-term column."""
    today = date.today()
    return USReviewedExclusion(
        reason=EXCLUDE_SHORT[SHORT],
        approved_by="juaristi22",
        adjudication="microcosm#2088 fixed example",
        approved_on=(today - timedelta(days=1)).isoformat(),
        expires_on=(today + timedelta(days=365)).isoformat(),
    )


_NO_TERM_CARRIERS = TermCarriers(candidate={}, reference={})


def _lines(gate, column):
    return [line for line in gate.failures if line.startswith(f"{column}:")]


def test_capital_gains_are_the_declared_sum() -> None:
    assert dict(US_INPUT_MASS_SUMMED_COLUMNS) == {LONG: (LONG, SHORT)}
    with pytest.raises(TypeError):
        US_INPUT_MASS_SUMMED_COLUMNS[OTHER] = (OTHER,)  # type: ignore[index]


@given(totals=_totals())
def test_a_summed_column_carries_its_sum_and_nothing_else_moves(totals) -> None:
    summed = us_input_mass_on_summed_terms(totals)

    assert set(summed) == set(totals)
    for column, total in totals.items():
        if column == LONG:
            assert summed[LONG] == total + totals.get(SHORT, 0.0)
        else:
            assert summed[column] == total


@given(shares=_totals() | st.fixed_dictionaries({LONG: _share, SHORT: _share}))
def test_a_summed_share_is_its_columns_largest(shares) -> None:
    summed = us_nonzero_shares_on_summed_terms(shares)

    assert set(summed) == set(shares)
    for column, share in shares.items():
        if column == LONG:
            assert summed[LONG] == max(share, shares.get(SHORT, 0.0))
        else:
            assert summed[column] == share


@given(candidate=_totals(), reference=_totals())
def test_grading_a_summed_column_is_grading_the_hand_made_sum(
    candidate, reference
) -> None:
    gate = _gate(candidate, reference, floor=0.0)

    def by_hand(totals):
        return {LONG: totals[LONG] + totals.get(SHORT, 0.0)} if LONG in totals else {}

    plain = input_mass_parity_gate(
        by_hand(candidate),
        by_hand(reference),
        relative_tolerance=TOLERANCE,
        minimum_reference_total=0.0,
    )
    assert _lines(gate, LONG) == list(plain.failures)
    # Only the summed column changes: every other column keeps its own verdict.
    alone = input_mass_parity_gate(
        {k: v for k, v in candidate.items() if k == OTHER},
        {k: v for k, v in reference.items() if k == OTHER},
        relative_tolerance=TOLERANCE,
        minimum_reference_total=0.0,
    )
    assert _lines(gate, OTHER) == list(alone.failures)
    if LONG in reference:
        assert gate.details[f"{LONG}_counts"] == [LONG, SHORT]
    else:
        assert f"{LONG}_counts" not in gate.details


@given(short=_total)
def test_a_candidate_without_the_long_term_column_stays_refused(short) -> None:
    # The short-term column never stands in for a lost long-term column.
    (line,) = _lines(_gate({SHORT: short}, REFERENCE), LONG)
    assert "absent" in line


def test_the_sample_passes_as_a_sum_and_fails_alone() -> None:
    gate = _gate(SAMPLE_BASE, REFERENCE)

    assert gate.passed, gate.failures
    assert gate.details["worst_drifts"][LONG] == pytest.approx(0.3157, abs=1e-4)
    assert gate.details[f"{LONG}_counts"] == [LONG, SHORT]
    # The long-term column alone is the failure the sample-first run stopped on.
    alone = input_mass_parity_gate(
        {LONG: SAMPLE_BASE[LONG]},
        {LONG: REFERENCE[LONG]},
        relative_tolerance=TOLERANCE,
        minimum_reference_total=FLOOR,
    )
    (line,) = alone.failures
    assert "+51.1%" in line


def test_lost_long_term_gains_are_still_refused() -> None:
    # Zeroed long-term gains: the sum is the short-term total alone.
    (line,) = _lines(_gate({LONG: 0.0, SHORT: SAMPLE_BASE[SHORT]}, REFERENCE), LONG)
    assert "-101.4%" in line
    (line,) = _lines(_gate({LONG: 0.0, SHORT: 0.0}, REFERENCE), LONG)
    assert "mass is zero" in line
    (line,) = _lines(_gate({SHORT: SAMPLE_BASE[SHORT]}, REFERENCE), LONG)
    assert "absent" in line


def test_the_short_term_column_alone_is_graded_unless_excluded() -> None:
    gate = _gate(SAMPLE_BASE, REFERENCE, exclusions={})

    assert _lines(gate, LONG) == []
    (line,) = _lines(gate, SHORT)
    assert "-111.5%" in line


@given(
    candidate=st.fixed_dictionaries({LONG: _total, SHORT: _total}),
    long_share=_share,
    short_share=_share,
)
def test_the_dry_run_preview_agrees_with_the_gate(
    candidate, long_share, short_share
) -> None:
    # A nonzero total has a nonzero record.
    shares = {
        LONG: long_share or (0.01 if candidate[LONG] else 0.0),
        SHORT: short_share or (0.01 if candidate[SHORT] else 0.0),
    }
    record = _record(REFERENCE)
    receipts = {SHORT: _short_term_receipt()}
    gate = us_current_build_input_mass_parity_gate(
        candidate,
        record,
        term_carriers=_NO_TERM_CARRIERS,
        policy=us_export_input_mass_policy(receipts),
    )
    candidate_on_terms, reference_on_terms = us_totals_on_terms(
        candidate, record, term_carriers=_NO_TERM_CARRIERS
    )
    check = dry.export_input_mass_check(
        gate=gate,
        candidate_totals=candidate_on_terms,
        reference_totals=reference_on_terms,
        candidate_nonzero_shares=us_nonzero_shares_on_summed_terms(shares),
        reviewed_exclusions=receipts,
        relative_tolerance=TOLERANCE,
        minimum_reference_total=FLOOR,
        maximum_relative_drop=TOLERANCE,
        margin=0.1,
        allow_drift=False,
        reference_label=record.label,
    )
    row = {row["column"]: row for row in check.rows}[LONG]
    refused = bool(_lines(gate, LONG))
    assert (
        row["verdict"]
        in {
            "absent",
            "zero_mass",
            "zero_mass_by_cancellation",
            "out_of_band",
            "excess_drop",
        }
    ) is refused
    assert row["reference_mass"] == pytest.approx(REFERENCE[LONG] + REFERENCE[SHORT])
    assert check.details[f"{LONG}_counts"] == [LONG, SHORT]


@pytest.fixture(scope="module")
def builder():
    path = _TEST_PATHS.repository / "tools" / "build_us_fiscal_refresh_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_fiscal_refresh_release_summed_columns", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_release_export_gate_grades_the_sum(builder, monkeypatch) -> None:
    """The release's export check compares the long-term column as the sum on
    both sides, and a receipt for the short-term column, graded alone too,
    excludes it."""
    export = SimpleNamespace(label="export")
    record = _record(REFERENCE)
    monkeypatch.setattr(builder, "_engine_input_variables", lambda: ())
    monkeypatch.setattr(
        builder, "us_input_mass_totals", lambda frame, columns=None: SAMPLE_BASE
    )
    monkeypatch.setattr(
        builder, "us_term_carriers", lambda candidate, reference: _NO_TERM_CARRIERS
    )

    gate = builder._export_input_mass_gate(
        export, record, reviewed_exclusions={SHORT: _short_term_receipt()}
    )

    assert gate.passed, gate.failures
    assert gate.details[f"{LONG}_counts"] == [LONG, SHORT]
