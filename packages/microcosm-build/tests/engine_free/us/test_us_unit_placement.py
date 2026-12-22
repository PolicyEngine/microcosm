"""A tax unit's drawn total goes to the people whose return it is (microcosm#2105)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.unit_placement import (
    DroppedUnitTotals,
    UnitTotalSplit,
    dropped_unit_totals,
    split_by_weights,
    split_unit_totals,
    tax_unit_carrier_mask,
    tax_unit_filer_mask,
    tax_unit_role_rank,
)

_HEAD, _SPOUSE, _DEPENDENT = "HEAD", "SPOUSE", "DEPENDENT"
_NOTHING_DROPPED = DroppedUnitTotals(0, 0.0, 0.0)


def _split_one_unit(
    roles: list[str], own: list[float], total: float, **options: object
) -> UnitTotalSplit:
    options.setdefault("allowed", np.ones(len(roles), dtype=bool))
    return split_unit_totals(
        [7] * len(roles),
        roles,
        totals=pd.Series([total], index=[7]),
        unit_weights=pd.Series([10.0], index=[7]),
        own=own,
        **options,
    )


def test_roles_are_read_from_text_or_bytes_in_any_case() -> None:
    roles = [b"HEAD", "spouse", "Dependent", np.bytes_(b"head")]
    assert tax_unit_role_rank(roles).tolist() == [0, 1, 2, 0]
    assert tax_unit_filer_mask(roles).tolist() == [True, True, False, True]
    fixed_width = np.asarray([b"HEAD", b"DEPENDENT"], dtype="S9")
    assert tax_unit_filer_mask(fixed_width).tolist() == [True, False]
    categorical = pd.Series(["DEPENDENT", "SPOUSE"], dtype="category")
    assert tax_unit_filer_mask(categorical).tolist() == [False, True]


@pytest.mark.parametrize(
    "bad_role", [None, np.nan, pd.NA, "", "PRIMARY", " HEAD", 1, b"\xff"]
)
def test_a_missing_or_unknown_role_is_refused_by_name(bad_role: object) -> None:
    for read in (
        tax_unit_role_rank,
        tax_unit_filer_mask,
        lambda roles: tax_unit_carrier_mask([1, 1], roles),
    ):
        with pytest.raises(ValueError, match=r"tax_unit_role_input.*microcosm#2105"):
            read(["HEAD", bad_role])


def test_the_head_carries_wherever_it_is_listed() -> None:
    units = [1, 1, 1, 2, 2, 3, 4]
    roles = [
        *(_DEPENDENT, _SPOUSE, _HEAD),
        *(_SPOUSE, _DEPENDENT),
        *(_DEPENDENT,),
        *(_HEAD,),
    ]
    # Unit 2 has no head row, so its spouse carries. Unit 3 has no filer.
    assert np.flatnonzero(tax_unit_carrier_mask(units, roles)).tolist() == [2, 3, 6]
    # A mask that leaves the head out passes the unit to the spouse, and one
    # that leaves only a dependent passes it to nobody.
    allowed = np.asarray([True, True, False, False, True, True, True])
    carriers = tax_unit_carrier_mask(units, roles, allowed=allowed)
    assert np.flatnonzero(carriers).tolist() == [1, 6]


@pytest.mark.parametrize("role", [_HEAD, _SPOUSE])
def test_two_people_in_one_filer_role_are_refused(role: str) -> None:
    with pytest.raises(ValueError, match=f"more than one {role}"):
        tax_unit_carrier_mask([1, 1, 1], [role, _DEPENDENT, role])


@pytest.mark.parametrize(
    ("roles", "own", "total", "expected"),
    [
        # The dependent's own amount is no share of the return.
        ([_HEAD, _DEPENDENT], [90.0, 10.0], 120.0, [120.0, 0.0]),
        # Only a dependent has an own amount: the head still holds the total.
        ([_DEPENDENT, _HEAD], [8.0, 0.0], 60.0, [0.0, 60.0]),
        # Own amounts of one sign: the plain split.
        ([_HEAD, _SPOUSE], [60.0, 40.0], 50.0, [30.0, 20.0]),
        ([_HEAD, _SPOUSE], [60.0, 40.0], -30.0, [-18.0, -12.0]),
        # Opposite signs: the person on the total's side holds it. Dividing by
        # the net of 1 would give 500,000 and -495,000.
        ([_HEAD, _SPOUSE], [100.0, -99.0], 5_000.0, [5_000.0, 0.0]),
        ([_HEAD, _SPOUSE], [100.0, -40.0], -30.0, [0.0, -30.0]),
        ([_HEAD, _SPOUSE], [100.0, -100.0], 50.0, [50.0, 0.0]),
        # Nobody has an own amount, or it is missing.
        ([_SPOUSE, _HEAD], [0.0, 0.0], 50.0, [0.0, 50.0]),
        ([_SPOUSE, _HEAD], [np.nan, np.nan], 50.0, [0.0, 50.0]),
    ],
)
def test_the_filers_hold_the_whole_total(
    roles: list[str], own: list[float], total: float, expected: list[float]
) -> None:
    split = _split_one_unit(roles, own, total)
    assert split.amounts.tolist() == expected
    assert split.dropped == _NOTHING_DROPPED


def test_a_nonnegative_output_reads_an_own_loss_as_zero() -> None:
    # Both own amounts are losses: without the clip, their sizes would split it.
    clipped = _split_one_unit([_HEAD, _SPOUSE], [-5.0, -5.0], 30.0, nonnegative=True)
    assert clipped.amounts.tolist() == [30.0, 0.0]
    signed = _split_one_unit([_HEAD, _SPOUSE], [-5.0, -5.0], 30.0)
    assert signed.amounts.tolist() == [15.0, 15.0]


def test_the_basis_applies_only_where_no_filer_has_an_own_amount() -> None:
    roles = [_HEAD, _SPOUSE, _DEPENDENT]
    basis = [1.0, 2.0, 50.0]
    by_basis = _split_one_unit(roles, [0.0, 0.0, 70.0], 9.0, basis=basis)
    assert by_basis.amounts.tolist() == [3.0, 6.0, 0.0]
    by_own = _split_one_unit(roles, [4.0, 0.0, 70.0], 9.0, basis=basis)
    assert by_own.amounts.tolist() == [9.0, 0.0, 0.0]
    # A negative or missing basis is no basis.
    no_basis = _split_one_unit(roles, [0.0] * 3, 9.0, basis=[-1.0, np.nan, 50.0])
    assert no_basis.amounts.tolist() == [9.0, 0.0, 0.0]


def test_an_all_member_output_reaches_a_dependent_through_the_basis() -> None:
    student = pd.Series([False, pd.NA, True], dtype="boolean")
    roles = [_HEAD, _SPOUSE, _DEPENDENT]
    split = _split_one_unit(roles, [0.0] * 3, 9.0, basis=student, all_members=True)
    assert split.amounts.tolist() == [0.0, 0.0, 9.0]
    nobody = _split_one_unit(roles, [0.0] * 3, 9.0, basis=[0.0] * 3, all_members=True)
    assert nobody.amounts.tolist() == [9.0, 0.0, 0.0]


def test_a_total_no_filer_may_hold_is_dropped_and_recorded() -> None:
    # Unit 1's mask leaves only the dependent, unit 2 has no filer at all,
    # unit 3 drew zero and unit 4 is held.
    split = split_unit_totals(
        [1, 1, 2, 3, 4],
        [_HEAD, _DEPENDENT, _DEPENDENT, _DEPENDENT, _HEAD],
        totals=pd.Series([9.0, -4.0, 0.0, 5.0], index=[1, 2, 3, 4]),
        unit_weights=pd.Series([10.0, 100.0, 1_000.0, 1.0], index=[1, 2, 3, 4]),
        own=[0.0, 3.0, 3.0, 3.0, 0.0],
        allowed=np.asarray([False, True, True, True, True]),
    )
    assert split.amounts.tolist() == [0.0, 0.0, 0.0, 0.0, 5.0]
    assert split.dropped == DroppedUnitTotals(
        units=2,
        weighted_total=9.0 * 10.0 - 4.0 * 100.0,
        weighted_absolute_total=9.0 * 10.0 + 4.0 * 100.0,
    )


def test_the_record_leaves_out_units_that_drew_nothing() -> None:
    weights = pd.Series([10.0, 100.0, 1_000.0], index=[1, 2, 3])
    record = dropped_unit_totals(
        pd.Series([2.0, 0.0, -3.0], index=[1, 2, 3]), unit_weights=weights
    )
    assert record == DroppedUnitTotals(2, 20.0 - 3_000.0, 20.0 + 3_000.0)
    empty = pd.Series([], index=pd.Index([], dtype="int64"), dtype="float64")
    assert dropped_unit_totals(empty, unit_weights=weights) == _NOTHING_DROPPED
    # A unit with no weight cannot be counted, so it is refused.
    with pytest.raises(ValueError, match="weight of a unit with a dropped total"):
        dropped_unit_totals(pd.Series([2.0], index=[9]), unit_weights=weights)


@pytest.mark.parametrize(
    ("superset", "expected"),
    [
        # A part follows the size of what it is part of, a loss included, and
        # neither the own amounts (9, 0) nor the dependent's 500 matter.
        ([60.0, -20.0, 500.0], [60.0, 20.0, 0.0]),
        ([0.0, -20.0, 500.0], [0.0, 80.0, 0.0]),
        ([np.nan, 40.0, 0.0], [0.0, 80.0, 0.0]),
    ],
)
def test_a_part_follows_the_filers_supersets(
    superset: list[float], expected: list[float]
) -> None:
    split = _split_one_unit(
        [_HEAD, _SPOUSE, _DEPENDENT], [9.0, 0.0, 0.0], 80.0, superset=superset
    )
    assert split.amounts.tolist() == expected
    assert split.dropped == _NOTHING_DROPPED


def test_a_part_of_nothing_is_dropped_instead_of_put_on_the_head() -> None:
    split = _split_one_unit(
        [_HEAD, _SPOUSE, _DEPENDENT],
        [9.0, 0.0, 0.0],
        80.0,
        superset=[0.0, 0.0, 500.0],
    )
    assert split.amounts.tolist() == [0.0, 0.0, 0.0]
    assert split.dropped == DroppedUnitTotals(1, 800.0, 800.0)


def test_a_total_that_is_not_a_number_is_refused() -> None:
    with pytest.raises(ValueError, match="unit total must be a finite number"):
        _split_one_unit([_HEAD], [1.0], float("nan"))


def test_split_by_weights_uses_the_first_weight_somebody_has() -> None:
    amounts = split_by_weights(
        [1, 1, 2, 2, 3],
        [10.0, 10.0, 5.0, 5.0, 8.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 4.0, 9.0, 9.0, 0.0],
    )
    assert amounts.tolist() == [2.0, 8.0, 5.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="must not be negative"):
        split_by_weights([1], [1.0], [-1.0])
