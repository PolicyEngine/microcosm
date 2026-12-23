"""Filer-only PUF amounts land on filers, and the release gate refuses dependents.

``populace-us-2024-spm-20260909`` put home mortgage interest on a DEPENDENT in
141 tax units and real estate taxes in 150. The PUF tax-detail allocator sent a
unit's whole imputed amount to the unit's first CPS row whenever the person
basis was empty, and CPS order can put a child, or a CPS reference person whom
another member claims, before the head. These tests pin the placement rule,
its for-all-inputs invariants, a differential against the legacy rule, and the
gate that refuses a frame with a dependent carrier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.puf_support as puf_support_module
from microcosm.build.us_runtime import (
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    clone_us_frame_for_puf_support,
    support_channel_column,
)
from microcosm.build.us_runtime.filer_only_inputs import (
    FILER_ONLY_DEPENDENT_CARRIERS_CHECK,
    US_FILER_ONLY_DEPENDENT_SOURCE_SUPPORT,
    US_FILER_ONLY_PERSON_INPUTS,
    check_filer_only_dependent_carriers,
    decoded_tax_unit_roles,
    filer_only_dependent_carrier_rows,
)
from microcosm.build.us_runtime.retirement_contributions import (
    US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_MORTGAGE = "home_mortgage_interest"
_PROPERTY_TAX = "real_estate_taxes"
_PENSION = "taxable_private_pension_income"
_INTEREST = "taxable_interest_income"
_EDUCATOR = "educator_expense"
_WAGES = "employment_income_before_lsr"


def _legacy_first_row_totals(
    person: pd.DataFrame,
    *,
    mask: pd.Series,
    column: str,
    totals: pd.Series,
    nonnegative: bool,
    fallback_basis_columns: tuple[str, ...] = (),
) -> None:
    """The role-blind placement this fix replaces, kept as a test oracle.

    Copied from origin/main ``_write_person_tax_unit_totals`` at 36557caba
    (numeric bases only): proportional to the current values, else to the
    fallback basis, else the whole total on the unit's first row.
    """

    row_ids = person.loc[mask, "person_tax_unit_id"]
    current = pd.to_numeric(person.loc[mask, column], errors="coerce").fillna(0.0)
    basis = current.clip(lower=0.0) if nonnegative else current
    basis_sum = basis.groupby(row_ids, sort=False).transform("sum")
    target = row_ids.map(totals).fillna(0.0).to_numpy(dtype=np.float64)
    first = row_ids.groupby(row_ids, sort=False).cumcount() == 0
    allocation = np.zeros(len(row_ids), dtype=np.float64)
    has_basis = basis_sum.to_numpy(dtype=np.float64) != 0.0
    allocation[has_basis] = (
        target[has_basis]
        * basis.to_numpy(dtype=np.float64)[has_basis]
        / basis_sum.to_numpy(dtype=np.float64)[has_basis]
    )
    unallocated = ~has_basis
    if fallback_basis_columns:
        fallback = np.zeros(len(row_ids), dtype=np.float64)
        for basis_column in fallback_basis_columns:
            fallback += np.clip(
                pd.to_numeric(person.loc[mask, basis_column]).to_numpy(
                    dtype=np.float64
                ),
                0.0,
                None,
            )
        fallback_sum = (
            pd.Series(fallback, index=row_ids.index)
            .groupby(row_ids, sort=False)
            .transform("sum")
            .to_numpy(dtype=np.float64)
        )
        use_fallback = unallocated & (fallback_sum > 0.0)
        allocation[use_fallback] = (
            target[use_fallback] * fallback[use_fallback] / fallback_sum[use_fallback]
        )
        unallocated &= ~use_fallback
    allocation[unallocated & first.to_numpy()] = target[unallocated & first.to_numpy()]
    person.loc[mask, column] = allocation


def _place(person: pd.DataFrame, column: str, totals: dict, **kwargs) -> None:
    puf_support_module._write_person_tax_unit_totals(
        person,
        mask=pd.Series(True, index=person.index),
        column=column,
        totals=pd.Series(totals, dtype=np.float64),
        nonnegative=True,
        **kwargs,
    )


def _cps_order_people() -> pd.DataFrame:
    """Three made-up units in CPS row order, one per way the head is not first.

    Unit 10: an own child (DEPENDENT) listed before its parent's partner, the
    HEAD of a head-of-household return. Unit 20: a teenage CPS reference
    person whom the parents claim, listed before them. Unit 30: a spouse
    listed before the head.
    """

    return pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4, 5, 6, 7],
            "person_tax_unit_id": [10, 10, 20, 20, 20, 30, 30],
            "tax_unit_role_input": [
                "DEPENDENT",
                "HEAD",
                "DEPENDENT",
                "HEAD",
                "SPOUSE",
                "SPOUSE",
                "HEAD",
            ],
            "age": [10.0, 40.0, 17.0, 45.0, 45.0, 50.0, 50.0],
            _MORTGAGE: np.nan,
            _PROPERTY_TAX: np.nan,
            _PENSION: 0.0,
            _INTEREST: [100.0, 300.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            _EDUCATOR: np.nan,
            _WAGES: [0.0, 0.0, 9_000.0, 0.0, 0.0, 0.0, 0.0],
        }
    )


# ---------------------------------------------------------------------------
# Register
# ---------------------------------------------------------------------------


def test_register_names_only_nonnegative_puf_person_amounts() -> None:
    register = set(US_FILER_ONLY_PERSON_INPUTS)

    assert {_MORTGAGE, _PROPERTY_TAX} <= register
    assert register <= set(puf_support_module.PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS)
    assert register <= puf_support_module._PUF_TAX_DETAIL_NONNEGATIVE_OUTPUTS
    assert not register & puf_support_module._PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS
    assert not register & puf_support_module._PUF_EARNINGS_UNIVERSE_PERSON_OUTPUTS
    # Retirement contributions are measured per person from ASEC RETCB_VAL and
    # the person's own earnings, so a working dependent may carry them.
    assert not register & set(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)
    assert all(reason.strip() for reason in US_FILER_ONLY_PERSON_INPUTS.values())


def test_source_support_register_names_only_filer_only_inputs() -> None:
    assert set(US_FILER_ONLY_DEPENDENT_SOURCE_SUPPORT) <= set(
        US_FILER_ONLY_PERSON_INPUTS
    )


def test_roles_decode_bytes_and_case_and_fail_closed() -> None:
    roles = decoded_tax_unit_roles(
        [b"HEAD", np.bytes_(b"SPOUSE"), "dependent", "Head"], context="test"
    )
    assert roles.tolist() == ["HEAD", "SPOUSE", "DEPENDENT", "HEAD"]
    with pytest.raises(ValueError, match="1 person\\(s\\) without a"):
        decoded_tax_unit_roles(["HEAD", None], context="test")
    with pytest.raises(ValueError, match="unrecognized tax_unit_role_input"):
        decoded_tax_unit_roles(["HEAD", "CHILD"], context="test")


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


def test_filer_only_amount_skips_a_dependent_listed_first() -> None:
    """The released defect: the dependent row came first and took everything."""

    person = _cps_order_people()
    totals = {10: 8_000.0, 20: 30_000.0, 30: 5_000.0}
    legacy = person.copy()
    _legacy_first_row_totals(
        legacy,
        mask=pd.Series(True, index=legacy.index),
        column=_MORTGAGE,
        totals=pd.Series(totals),
        nonnegative=True,
    )

    _place(person, _MORTGAGE, totals)

    assert legacy[_MORTGAGE].tolist() == [8_000.0, 0.0, 30_000.0, 0, 0, 5_000.0, 0]
    assert person[_MORTGAGE].tolist() == [0.0, 8_000.0, 0.0, 30_000.0, 0, 0, 5_000.0]


def test_filer_only_amount_ignores_a_dependent_basis() -> None:
    """A dependent's copied value, or wages in the fallback basis, never wins."""

    person = _cps_order_people()
    person.loc[2, _PROPERTY_TAX] = 4_000.0
    _place(person, _PROPERTY_TAX, {20: 6_000.0})
    assert person.loc[[2, 3, 4], _PROPERTY_TAX].tolist() == [0.0, 6_000.0, 0.0]

    person = _cps_order_people()
    _place(person, _EDUCATOR, {20: 250.0}, fallback_basis_columns=(_WAGES,))
    assert person.loc[[2, 3, 4], _EDUCATOR].tolist() == [0.0, 250.0, 0.0]


def test_filer_only_amount_splits_over_head_and_spouse_by_basis() -> None:
    person = _cps_order_people()
    person.loc[[3, 4], _WAGES] = [30_000.0, 10_000.0]
    _place(person, _EDUCATOR, {20: 400.0}, fallback_basis_columns=(_WAGES,))
    assert person.loc[[2, 3, 4], _EDUCATOR].tolist() == [0.0, 300.0, 100.0]


def test_empty_basis_income_goes_to_the_head_not_the_first_row() -> None:
    person = _cps_order_people()
    _place(person, _PENSION, {10: 12_000.0, 30: 3_000.0})
    assert person[_PENSION].tolist() == [0.0, 12_000.0, 0, 0, 0, 0, 3_000.0]


def test_income_keeps_a_dependents_basis_share() -> None:
    """Only filer-only amounts exclude dependents: a child's own interest stays."""

    person = _cps_order_people()
    _place(person, _INTEREST, {10: 800.0})
    assert person.loc[[0, 1], _INTEREST].tolist() == [200.0, 600.0]


def test_frame_without_roles_keeps_legacy_order_for_income_only() -> None:
    person = _cps_order_people().drop(columns="tax_unit_role_input")
    _place(person, _PENSION, {10: 12_000.0})
    assert person.loc[[0, 1], _PENSION].tolist() == [12_000.0, 0.0]

    with pytest.raises(ValueError, match="requires person.tax_unit_role_input"):
        _place(person, _MORTGAGE, {10: 1.0})


def test_missing_role_ranks_after_dependents_and_is_never_a_filer() -> None:
    """Preserve-nulls frames may leave a role missing; it must not crash income."""

    person = _cps_order_people()
    person["tax_unit_role_input"] = pd.Series(
        [None, "HEAD", None, "DEPENDENT", "HEAD", "SPOUSE", "HEAD"], dtype="object"
    )
    _place(person, _PENSION, {10: 12_000.0, 20: 600.0})
    assert person.loc[[0, 1], _PENSION].tolist() == [0.0, 12_000.0]
    assert person.loc[[2, 3, 4], _PENSION].tolist() == [0.0, 0.0, 600.0]

    _place(person, _MORTGAGE, {10: 1_000.0})
    assert person.loc[[0, 1], _MORTGAGE].tolist() == [0.0, 1_000.0]

    no_filer = person.loc[[2, 3]].copy()
    with pytest.raises(ValueError, match="no eligible person to carry it"):
        _place(no_filer, _MORTGAGE, {20: 1_000.0})


def test_filer_only_total_without_a_filer_in_the_mask_fails_closed() -> None:
    person = _cps_order_people()
    dependents_only = person["tax_unit_role_input"].eq("DEPENDENT")
    with pytest.raises(ValueError, match="no eligible person to carry it"):
        puf_support_module._write_person_tax_unit_totals(
            person,
            mask=dependents_only,
            column=_MORTGAGE,
            totals=pd.Series({10: 1_000.0}),
            nonnegative=True,
        )
    # A zero total needs no carrier.
    puf_support_module._write_person_tax_unit_totals(
        person,
        mask=dependents_only,
        column=_MORTGAGE,
        totals=pd.Series({10: 0.0}),
        nonnegative=True,
    )
    assert person.loc[dependents_only, _MORTGAGE].eq(0.0).all()


def test_boolean_count_ties_go_to_the_head() -> None:
    person = _cps_order_people()
    person["business_is_sstb"] = pd.Series([pd.NA] * len(person), dtype="boolean")
    puf_support_module._write_person_tax_unit_boolean_counts(
        person,
        mask=pd.Series(True, index=person.index),
        column="business_is_sstb",
        totals=pd.Series({10: 1.0, 20: 1.0, 30: 2.0}),
        preserve_boolean_dtype=True,
    )
    assert person["business_is_sstb"].tolist() == [
        False,
        True,
        False,
        True,
        False,
        True,
        True,
    ]


# ---------------------------------------------------------------------------
# Properties, for every input
# ---------------------------------------------------------------------------

_COLUMNS = (_MORTGAGE, _PENSION, _EDUCATOR)


@st.composite
def _tax_units(draw: st.DrawFn) -> tuple[pd.DataFrame, dict[int, float], str]:
    column = draw(st.sampled_from(_COLUMNS))
    amount = st.one_of(
        st.just(0.0), st.floats(min_value=1.0, max_value=1e6, allow_nan=False)
    )
    rows: list[dict[str, object]] = []
    totals: dict[int, float] = {}
    person_id = 0
    for unit in range(draw(st.integers(min_value=1, max_value=6))):
        roles = ["HEAD"]
        if draw(st.booleans()):
            roles.append("SPOUSE")
        roles += ["DEPENDENT"] * draw(st.integers(min_value=0, max_value=4))
        order = draw(st.permutations(roles))
        tax_unit_id = 100 + unit
        totals[tax_unit_id] = draw(amount)
        for role in order:
            person_id += 1
            rows.append(
                {
                    "person_id": person_id,
                    "person_tax_unit_id": tax_unit_id,
                    "tax_unit_role_input": role,
                    column: draw(amount),
                    _WAGES: draw(amount),
                }
            )
    return pd.DataFrame(rows), totals, column


def _run(person: pd.DataFrame, totals: dict[int, float], column: str, writer) -> None:
    writer(
        person,
        mask=pd.Series(True, index=person.index),
        column=column,
        totals=pd.Series(totals, dtype=np.float64),
        nonnegative=True,
        fallback_basis_columns=(_WAGES,) if column == _EDUCATOR else (),
    )


@settings(max_examples=300, deadline=None)
@given(_tax_units())
def test_placement_invariants(case) -> None:
    """Conservation, sign, filer-only exclusion and row-order invariance."""

    person, totals, column = case
    placed = person.copy()
    _run(placed, totals, column, puf_support_module._write_person_tax_unit_totals)

    sums = placed.groupby("person_tax_unit_id")[column].sum()
    for tax_unit_id, total in totals.items():
        assert sums[tax_unit_id] == pytest.approx(total, rel=1e-9, abs=1e-6)
    assert (placed[column] >= 0.0).all()
    if column in US_FILER_ONLY_PERSON_INPUTS:
        dependent = placed["tax_unit_role_input"].eq("DEPENDENT")
        assert placed.loc[dependent, column].eq(0.0).all()

    shuffled = person.sample(frac=1.0, random_state=len(person)).copy()
    _run(shuffled, totals, column, puf_support_module._write_person_tax_unit_totals)
    pd.testing.assert_series_equal(
        placed.set_index("person_id")[column].sort_index(),
        shuffled.set_index("person_id")[column].sort_index(),
        rtol=1e-12,
        atol=1e-9,
    )


@settings(max_examples=300, deadline=None)
@given(_tax_units())
def test_placement_matches_legacy_wherever_legacy_was_right(case) -> None:
    """The fix changes a unit only where the old rule picked a non-filer.

    When the unit's first row is its head and, for a filer-only amount, no
    dependent carries basis, the old and new rules agree exactly.
    """

    person, totals, column = case
    new = person.copy()
    old = person.copy()
    _run(new, totals, column, puf_support_module._write_person_tax_unit_totals)
    _run(old, totals, column, _legacy_first_row_totals)

    first_role = person.groupby("person_tax_unit_id", sort=False)[
        "tax_unit_role_input"
    ].first()
    dependent = person["tax_unit_role_input"].eq("DEPENDENT")
    basis_columns = [column] + ([_WAGES] if column == _EDUCATOR else [])
    dependent_basis = (
        person.loc[dependent, basis_columns]
        .fillna(0.0)
        .gt(0.0)
        .any(axis=1)
        .groupby(person.loc[dependent, "person_tax_unit_id"])
        .any()
    )
    for tax_unit_id in totals:
        legacy_was_right = first_role[tax_unit_id] == "HEAD" and not (
            column in US_FILER_ONLY_PERSON_INPUTS
            and dependent_basis.get(tax_unit_id, False)
        )
        if not legacy_was_right:
            continue
        rows = person["person_tax_unit_id"].eq(tax_unit_id)
        np.testing.assert_allclose(
            new.loc[rows, column].to_numpy(dtype=np.float64),
            old.loc[rows, column].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-9,
        )


# ---------------------------------------------------------------------------
# Through the finalizer: the production placement path
# ---------------------------------------------------------------------------


def _cps_order_frame() -> Frame:
    """Two ASEC households whose first CPS row is a tax dependent."""

    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4, 5],
            "person_household_id": [1, 1, 2, 2, 2],
            "person_tax_unit_id": [1, 1, 2, 2, 2],
            "person_spm_unit_id": [1, 1, 2, 2, 2],
            "person_family_id": [1, 1, 2, 2, 2],
            "person_marital_unit_id": [1, 2, 3, 4, 4],
            "tax_unit_role_input": ["DEPENDENT", "HEAD", "DEPENDENT", "HEAD", "SPOUSE"],
            "age": [10.0, 40.0, 17.0, 45.0, 45.0],
        }
    )
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": [1, 2], "state_fips": [6, 6]}),
        "tax_unit": pd.DataFrame(
            {
                "tax_unit_id": [1, 2],
                "filing_status_input": ["HEAD_OF_HOUSEHOLD", "JOINT"],
            }
        ),
        "spm_unit": pd.DataFrame({"spm_unit_id": [1, 2]}),
        "family": pd.DataFrame({"family_id": [1, 2]}),
        "marital_unit": pd.DataFrame({"marital_unit_id": [1, 2, 3, 4]}),
    }
    return clone_us_frame_for_puf_support(
        Frame(
            tables,
            US_SCHEMA,
            {"household": Weights(np.asarray([3.0, 5.0]), WeightKind.DESIGN)},
        )
    )


def _finalize_mortgage_and_property_tax(frame: Frame) -> Frame:
    tax_unit = frame.table("tax_unit")
    puf_units = tax_unit.index[
        tax_unit[support_channel_column("tax_unit")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    ]
    predictions = pd.DataFrame(
        {_PROPERTY_TAX: [4_000.0, 7_000.0], _MORTGAGE: [8_000.0, 30_000.0]},
        index=puf_units,
    )
    donor = pd.DataFrame(
        {
            _MORTGAGE: [0.0, 8_000.0, 30_000.0],
            _PROPERTY_TAX: [0.0, 4_000.0, 7_000.0],
            "weight": [1.0, 1.0, 1.0],
        }
    )
    return puf_support_module.finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        predictions,
        person_outputs=(_PROPERTY_TAX, _MORTGAGE),
        tax_unit_outputs=(),
        tail_bound_diagnostics=[],
    )


def test_finalizer_places_mortgage_and_property_tax_on_the_head() -> None:
    finalized = _finalize_mortgage_and_property_tax(_cps_order_frame())

    person = finalized.table("person")
    puf = person[support_channel_column("person")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    roles = person.loc[puf, "tax_unit_role_input"]
    for column, by_unit in (
        (_MORTGAGE, [8_000.0, 30_000.0]),
        (_PROPERTY_TAX, [4_000.0, 7_000.0]),
    ):
        values = person.loc[puf, column]
        assert values[roles.eq("DEPENDENT")].eq(0.0).all()
        assert values[roles.eq("SPOUSE")].eq(0.0).all()
        assert values[roles.eq("HEAD")].tolist() == by_unit
        assert person.loc[~puf, column].eq(0.0).all()
    assert check_filer_only_dependent_carriers(finalized).status == "PASS"


def test_gate_refuses_the_legacy_placement_through_the_finalizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def legacy(person, *, mask, column, totals, nonnegative, **kwargs):
        _legacy_first_row_totals(
            person, mask=mask, column=column, totals=totals, nonnegative=nonnegative
        )

    monkeypatch.setattr(puf_support_module, "_write_person_tax_unit_totals", legacy)
    finalized = _finalize_mortgage_and_property_tax(_cps_order_frame())

    report = check_filer_only_dependent_carriers(finalized, scope="fixture")
    assert report.status == "FAIL"
    rows = {row["input"]: row for row in report.rows}
    assert rows[_MORTGAGE]["dependent_carriers"] == 2
    assert rows[_MORTGAGE]["tax_units_carried_only_by_dependents"] == 2
    assert rows[_PROPERTY_TAX]["dependent_carriers"] == 2


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


def _gate_frame(person: pd.DataFrame) -> Frame:
    ids = sorted(person["person_household_id"].unique())
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": ids}),
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": sorted(person["person_tax_unit_id"].unique())}
            ),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": person["person_id"]}),
        },
        US_SCHEMA,
        {"household": Weights(np.full(len(ids), 10.0), WeightKind.CALIBRATED)},
    )


def _gate_people(**columns: list[object]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "person_household_id": [1, 1, 2, 2],
            "person_tax_unit_id": [1, 1, 2, 2],
            "person_spm_unit_id": [1, 1, 2, 2],
            "person_family_id": [1, 1, 2, 2],
            "person_marital_unit_id": [1, 2, 3, 4],
            "tax_unit_role_input": [b"DEPENDENT", b"HEAD", b"HEAD", b"DEPENDENT"],
            **columns,
        }
    )


def test_gate_fails_by_input_with_examples_and_weighted_mass() -> None:
    frame = _gate_frame(
        _gate_people(
            home_mortgage_interest=[9_000.0, 0.0, 2_000.0, 0.0],
            real_estate_taxes=[0.0, 0.0, 1_000.0, np.nan],
            taxable_interest_income=[50.0, 0.0, 0.0, 0.0],
        )
    )

    report = check_filer_only_dependent_carriers(frame, scope="export frame")

    assert report.name == FILER_ONLY_DEPENDENT_CARRIERS_CHECK
    assert report.status == "FAIL"
    assert report.details["graded_inputs"] == [_MORTGAGE, _PROPERTY_TAX]
    assert len(report.failures) == 2
    assert report.failures[0].startswith(
        "1 DEPENDENT person(s) carry home_mortgage_interest in the export frame "
        "(1 tax unit(s) where no filer carries it); examples person_id [1]."
    )
    assert "IRS Pub. 936" in report.failures[0]
    assert "US_FILER_ONLY_DEPENDENT_SOURCE_SUPPORT" in report.failures[-1]
    rows = {row["input"]: row for row in report.rows}
    assert rows[_MORTGAGE]["dependent_amount_weighted"] == 90_000.0
    assert rows[_MORTGAGE]["total_amount_weighted"] == 110_000.0
    # A missing value is absence, not a carrier.
    assert rows[_PROPERTY_TAX]["dependent_carriers"] == 0


def test_gate_passes_filer_carriers_and_reviewed_sources() -> None:
    filers_only = _gate_frame(
        _gate_people(home_mortgage_interest=[0.0, 9_000.0, 2_000.0, 0.0])
    )
    assert check_filer_only_dependent_carriers(filers_only).status == "PASS"

    dependent = _gate_frame(
        _gate_people(home_mortgage_interest=[9_000.0, 0.0, 0.0, 0.0])
    )
    supported = check_filer_only_dependent_carriers(
        dependent,
        source_support={_MORTGAGE: "fixture source observing a dependent's payment"},
    )
    assert supported.status == "PASS"
    assert supported.rows[0]["dependent_carriers"] == 1
    assert supported.rows[0]["source_supported"] is True

    with pytest.raises(ValueError, match="must name filer-only inputs"):
        check_filer_only_dependent_carriers(
            dependent, source_support={_INTEREST: "not a filer-only input"}
        )


def test_gate_needs_roles_only_when_it_has_something_to_grade() -> None:
    no_inputs = _gate_people().drop(columns="tax_unit_role_input")
    assert check_filer_only_dependent_carriers(_gate_frame(no_inputs)).status == "PASS"

    unreadable = _gate_people(home_mortgage_interest=[1.0, 0.0, 0.0, 0.0]).drop(
        columns="tax_unit_role_input"
    )
    with pytest.raises(ValueError, match="needs person.tax_unit_role_input"):
        check_filer_only_dependent_carriers(_gate_frame(unreadable))


def test_gate_rows_without_weights_or_ids() -> None:
    rows = filer_only_dependent_carrier_rows(
        pd.DataFrame(
            {
                "tax_unit_role_input": ["DEPENDENT", "HEAD"],
                _MORTGAGE: [5.0, 0.0],
            }
        )
    )
    assert rows == (
        {
            "input": _MORTGAGE,
            "dependent_carriers": 1,
            "filer_carriers": 0,
            "source_supported": False,
        },
    )
