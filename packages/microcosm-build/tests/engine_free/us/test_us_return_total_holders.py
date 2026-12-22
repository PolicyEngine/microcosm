"""Who holds a tax return's drawn total on a copied record (microcosm#2105).

The PUF pass draws one total per tax unit and output. A return reports its
head's and spouse's amounts, so the two of them hold the total. A dependent
keeps what the survey recorded for them where the survey asks each person, and
holds nothing else, except that tuition goes to the unit's students.

Every test runs the finalizer on made-up survey units. The donor has a positive
amount on every record and the donor-level pin is off, so no later step moves
what the placement wrote.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.puf_support as puf_support
from microcosm.build.us_runtime.cps_carried import CPS_CARRIED_PERSON_INPUTS
from microcosm.build.us_runtime.puf_support import (
    PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    PUF_ABSENT_CELLS_PRESERVE_NULLS,
    PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE,
    clone_us_frame_for_puf_support,
    finalize_us_puf_tax_detail_predictions,
    impute_us_puf_tax_detail_support,
    prepare_us_puf_tax_detail_chain_inputs,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_SURVEY_HELD = puf_support._PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS
_FILER_ONLY = puf_support._PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS
_ALL_MEMBER = puf_support._PUF_TAX_DETAIL_ALL_MEMBER_PERSON_OUTPUTS
_FLAGS = puf_support._PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS

_HEAD, _SPOUSE, _DEPENDENT = "HEAD", "SPOUSE", "DEPENDENT"
_WAGES = "employment_income_before_lsr"
_GAINS = "short_term_capital_gains"
_PARTNERSHIP = "partnership_income"
_TUITION = "qualified_tuition_expenses"
_STUDENT = "is_full_time_college_student"
_HOUSEHOLD_WEIGHT = 10.0

_BOTH_PATHS = pytest.mark.parametrize(
    "absent_cells",
    [PUF_ABSENT_CELLS_PRESERVE_NULLS, PUF_ABSENT_CELLS_LEGACY_ZERO_FILL],
)

_Person = dict[str, object]


def _person(role: str, age: int = 45, **amounts: object) -> _Person:
    return {"tax_unit_role_input": role, "age": age, **amounts}


def _cloned_frame(
    units: list[list[_Person]],
    *,
    absent_cells: str,
    tenure: str = "OWNED_WITH_MORTGAGE",
) -> Frame:
    """Clone one-household survey tax units into the PUF-detail half.

    A column one person has and another lacks is missing on the other.
    """

    ids = np.arange(1, len(units) + 1, dtype=np.int64)
    unit_of_person = np.repeat(ids, [len(unit) for unit in units])
    person_ids = np.arange(1, len(unit_of_person) + 1, dtype=np.int64)
    person = pd.DataFrame([person for unit in units for person in unit])
    flag_dtype = (
        "boolean" if absent_cells == PUF_ABSENT_CELLS_PRESERVE_NULLS else "float64"
    )
    for column in _FLAGS & set(person.columns):
        person[column] = person[column].astype(flag_dtype)
    person = person.assign(
        person_id=person_ids,
        person_household_id=unit_of_person,
        person_tax_unit_id=unit_of_person,
        person_spm_unit_id=unit_of_person,
        person_family_id=unit_of_person,
        person_marital_unit_id=person_ids,
    )
    tables = {
        "person": person,
        "household": pd.DataFrame(
            {"household_id": ids, "tenure_type": [tenure] * len(ids)}
        ),
        "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
        "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
        "family": pd.DataFrame({"family_id": ids}),
        "marital_unit": pd.DataFrame({"marital_unit_id": person_ids}),
    }
    weights = Weights(np.full(len(ids), _HOUSEHOLD_WEIGHT), WeightKind.DESIGN)
    return clone_us_frame_for_puf_support(
        Frame(tables, US_SCHEMA, {"household": weights})
    )


def _place(
    frame: Frame, drawn: dict[str, list[float]], *, absent_cells: str
) -> tuple[Frame, list[dict[str, object]]]:
    """Finalize ``drawn``, one total per unit and output, in production order."""

    outputs = [name for name in PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS if name in drawn]
    assert len(outputs) == len(drawn)
    tax_unit = frame.table("tax_unit")
    copied = tax_unit[support_clone_index_column("tax_unit")].eq(1)
    predictions = pd.DataFrame(
        {name: np.asarray(drawn[name], dtype=np.float64) for name in outputs},
        index=tax_unit.index[copied],
    )
    donor = pd.DataFrame(
        {
            name: [*(value if value != 0.0 else 1.0 for value in drawn[name]), 1.0]
            for name in outputs
        }
    ).assign(weight=1.0)
    diagnostics: list[dict[str, object]] = []
    finalized = finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        predictions,
        person_outputs=tuple(outputs),
        tax_unit_outputs=(),
        tail_bound_diagnostics=diagnostics,
        tail_bound_quantiles={},
        recipient_share_bound_outputs=(),
        donor_level_pin_outputs=(),
        absent_cells=absent_cells,
    )
    unplaced = [
        record
        for record in diagnostics
        if record["rule"] == PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE
    ]
    return finalized, unplaced


def _half(frame: Frame, clone_index: int) -> pd.DataFrame:
    """One half's people, in the order the units listed them."""

    person = frame.table("person")
    half = person[person[support_clone_index_column("person")].eq(clone_index)]
    return half.sort_values(support_source_id_column("person")).reset_index(drop=True)


def _placed(
    units: list[list[_Person]],
    drawn: dict[str, list[float]],
    *,
    absent_cells: str,
    tenure: str = "OWNED_WITH_MORTGAGE",
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frame = _cloned_frame(units, absent_cells=absent_cells, tenure=tenure)
    finalized, unplaced = _place(frame, drawn, absent_cells=absent_cells)
    return _half(finalized, 1), unplaced


# The lists ------------------------------------------------------------------


def test_every_person_output_says_what_a_dependent_holds() -> None:
    """A new person output has to pick one of the three sets.

    A dependent keeps the survey amount (``_SURVEY_HELD``), holds nothing
    (``_FILER_ONLY``), or shares in the drawn total (``_ALL_MEMBER``).
    """

    holders = (_SURVEY_HELD, _FILER_ONLY, _ALL_MEMBER)
    declared = [name for names in holders for name in names]
    assert len(declared) == len(set(declared)), "an output is in two of the sets"
    assert set(declared) == set(PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS)


def test_dependents_keep_the_outputs_the_survey_step_carries() -> None:
    # The CPS step that reads each person's survey answers names what it
    # carries. A dependent keeps those, and only those.
    carried = CPS_CARRIED_PERSON_INPUTS & set(PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS)
    assert carried == _SURVEY_HELD
    assert len(_SURVEY_HELD) == 18


def test_an_output_in_no_set_is_refused_before_any_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(puf_support, "QRF", _refuse_to_fit)
    frame = _cloned_frame(
        [[_person(_HEAD)]], absent_cells=PUF_ABSENT_CELLS_PRESERVE_NULLS
    )
    donor = pd.DataFrame({"made_up_output": [1.0], "weight": [1.0]})
    for entry in (
        impute_us_puf_tax_detail_support,
        prepare_us_puf_tax_detail_chain_inputs,
    ):
        with pytest.raises(ValueError, match=r"made_up_output.*microcosm#2105"):
            entry(
                frame,
                donor,
                predictors=(),
                person_outputs=("made_up_output",),
                tax_unit_outputs=(),
            )
    tax_unit = frame.table("tax_unit")
    copied = tax_unit[support_clone_index_column("tax_unit")].eq(1)
    with pytest.raises(ValueError, match=r"made_up_output.*microcosm#2105"):
        finalize_us_puf_tax_detail_predictions(
            frame,
            donor,
            pd.DataFrame({"made_up_output": [1.0]}, index=tax_unit.index[copied]),
            person_outputs=("made_up_output",),
            tax_unit_outputs=(),
            tail_bound_diagnostics=[],
        )


def _refuse_to_fit(**_kwargs: object) -> None:
    raise AssertionError("a model was built before the check")


# Placement ------------------------------------------------------------------


@_BOTH_PATHS
@pytest.mark.parametrize(
    ("people", "total", "expected"),
    [
        # The head reported no wages. Splitting by every member's own amount
        # would put the return's 60,000 on the teenager.
        ([(_HEAD, 0.0), (_DEPENDENT, 8_000.0)], 60_000.0, [60_000.0, 8_000.0]),
        (
            [(_HEAD, 40_000.0), (_DEPENDENT, 10_000.0)],
            60_000.0,
            [60_000.0, 10_000.0],
        ),
        (
            [(_HEAD, 30_000.0), (_SPOUSE, 10_000.0), (_DEPENDENT, 99_000.0)],
            60_000.0,
            [45_000.0, 15_000.0, 99_000.0],
        ),
        # The head holds it, not the person listed first.
        (
            [(_DEPENDENT, 8_000.0), (_SPOUSE, 0.0), (_HEAD, 0.0)],
            60_000.0,
            [8_000.0, 0.0, 60_000.0],
        ),
        # A dependent with no recorded amount holds zero.
        ([(_HEAD, 1.0), (_DEPENDENT, np.nan)], 60_000.0, [60_000.0, 0.0]),
        # A drawn zero is a total too: the head's survey wages give way to it.
        ([(_HEAD, 500.0), (_DEPENDENT, 700.0)], 0.0, [0.0, 700.0]),
    ],
)
def test_wages_split_among_filers_and_dependents_keep_their_own(
    absent_cells: str,
    people: list[tuple[str, float]],
    total: float,
    expected: list[float],
) -> None:
    unit = [_person(role, **{_WAGES: wages}) for role, wages in people]
    placed, unplaced = _placed([unit], {_WAGES: [total]}, absent_cells=absent_cells)
    assert placed[_WAGES].tolist() == expected
    assert unplaced == []


@_BOTH_PATHS
def test_own_amounts_of_both_signs_do_not_blow_up_the_split(absent_cells: str) -> None:
    unit = [
        _person(_HEAD, **{_GAINS: 100.0}),
        _person(_SPOUSE, **{_GAINS: -99.0}),
        _person(_DEPENDENT, **{_GAINS: -40.0}),
    ]
    placed, _ = _placed([unit], {_GAINS: [5_000.0]}, absent_cells=absent_cells)
    assert placed[_GAINS].tolist() == [5_000.0, 0.0, -40.0]
    placed, _ = _placed([unit], {_GAINS: [-300.0]}, absent_cells=absent_cells)
    assert placed[_GAINS].tolist() == [0.0, -300.0, -40.0]


@_BOTH_PATHS
def test_a_dependent_keeps_every_survey_amount(absent_cells: str) -> None:
    own = {name: 7.0 for name in sorted(_SURVEY_HELD)}
    unit = [_person(_HEAD), _person(_DEPENDENT, **own)]
    drawn = {name: [100.0] for name in own}
    placed, _ = _placed([unit], drawn, absent_cells=absent_cells)
    assert placed.loc[1, list(own)].astype("float64").eq(7.0).all()


@_BOTH_PATHS
def test_a_dependent_holds_nothing_only_a_return_reports(absent_cells: str) -> None:
    own = {name: True if name in _FLAGS else 7.0 for name in sorted(_FILER_ONLY)}
    unit = [_person(_DEPENDENT, **own), _person(_HEAD)]
    drawn = {name: [1.0 if name in _FLAGS else 100.0] for name in own}
    placed, unplaced = _placed([unit], drawn, absent_cells=absent_cells)
    assert placed.loc[0, list(own)].astype("float64").eq(0.0).all()
    amounts = [name for name in own if name not in _FLAGS]
    assert placed.loc[1, amounts].astype("float64").eq(100.0).all()
    assert placed.loc[1, sorted(_FLAGS)].astype(bool).all()
    assert unplaced == []


@_BOTH_PATHS
def test_a_dependents_federal_pension_follows_their_own_pension(
    absent_cells: str,
) -> None:
    public, federal = "taxable_public_pension_income", "taxable_federal_pension_income"
    unit = [
        _person(_HEAD, 70, **{public: 0.0, federal: 0.0}),
        _person(_DEPENDENT, 68, **{public: 900.0, federal: 300.0}),
    ]
    drawn = {"taxable_private_pension_income": [500.0], public: [500.0]}
    placed, _ = _placed([unit], drawn, absent_cells=absent_cells)
    assert placed.loc[1, public] == 900.0
    assert placed.loc[1, federal] == pytest.approx(300.0)


@_BOTH_PATHS
def test_tuition_goes_to_the_students_and_otherwise_to_the_head(
    absent_cells: str,
) -> None:
    by_own_amount = [
        _person(_HEAD, **{_TUITION: 0.0, _STUDENT: False}),
        _person(_DEPENDENT, 20, **{_TUITION: 300.0, _STUDENT: False}),
        _person(_DEPENDENT, 12, **{_TUITION: 0.0, _STUDENT: False}),
    ]
    by_enrollment = [
        _person(_HEAD, **{_TUITION: 0.0, _STUDENT: False}),
        _person(_DEPENDENT, 20, **{_TUITION: 0.0, _STUDENT: True}),
    ]
    nobody_enrolled = [
        _person(_DEPENDENT, 12, **{_TUITION: 0.0, _STUDENT: False}),
        _person(_HEAD, **{_TUITION: 0.0, _STUDENT: False}),
    ]
    placed, unplaced = _placed(
        [by_own_amount, by_enrollment, nobody_enrolled],
        {_TUITION: [4_000.0, 4_000.0, 4_000.0]},
        absent_cells=absent_cells,
    )
    assert placed[_TUITION].tolist() == [0.0, 4_000.0, 0.0, 0.0, 4_000.0, 0.0, 4_000.0]
    assert unplaced == []


@_BOTH_PATHS
def test_passive_income_follows_the_filers_line_32(absent_cells: str) -> None:
    unit = [
        _person(_HEAD, **{_PARTNERSHIP: 60.0, "s_corp_income": 0.0}),
        _person(_SPOUSE, **{_PARTNERSHIP: 0.0, "s_corp_income": -20.0}),
        _person(_DEPENDENT, **{_PARTNERSHIP: 500.0, "s_corp_income": 0.0}),
    ]
    drawn = {
        _PARTNERSHIP: [100.0],
        "s_corp_income": [-50.0],
        "passive_partnership_s_corp_income": [30.0],
    }
    placed, _ = _placed([unit], drawn, absent_cells=absent_cells)
    assert placed[_PARTNERSHIP].tolist() == [100.0, 0.0, 0.0]
    assert placed["s_corp_income"].tolist() == [0.0, -50.0, 0.0]
    # By the size of each filer's own line 32, 100 to 50.
    assert placed["passive_partnership_s_corp_income"].tolist() == [20.0, 10.0, 0.0]


# Totals nobody may hold -----------------------------------------------------


@_BOTH_PATHS
@pytest.mark.parametrize(
    "unit",
    [
        # Under 15, so outside the earnings universe, whatever the role.
        [_person(_DEPENDENT, 14, **{_WAGES: 0.0})],
        [_person(_HEAD, 14, **{_WAGES: 0.0})],
        # Old enough, but a dependent.
        [_person(_HEAD, 14, **{_WAGES: 0.0}), _person(_DEPENDENT, 40, **{_WAGES: 0.0})],
    ],
)
def test_a_total_with_no_filer_to_hold_it_is_dropped_and_recorded(
    absent_cells: str, unit: list[_Person]
) -> None:
    placed, unplaced = _placed(
        [unit] * 12, {_WAGES: [500.0] * 12}, absent_cells=absent_cells
    )
    assert placed[_WAGES].eq(0.0).all()
    # The two halves share the household's weight.
    weighted = 12 * 500.0 * _HOUSEHOLD_WEIGHT / 2
    assert unplaced == [
        {
            "output": _WAGES,
            "rule": PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE,
            "measure": "dollars",
            "tax_unit_count": 12,
            "weighted_total": weighted,
            "weighted_absolute_total": weighted,
            "withheld": False,
        }
    ]


@_BOTH_PATHS
def test_a_dropped_total_from_few_units_is_recorded_without_its_numbers(
    absent_cells: str,
) -> None:
    unit = [_person(_HEAD), _person(_DEPENDENT)]
    placed, unplaced = _placed(
        [unit],
        {"home_mortgage_interest": [900.0]},
        absent_cells=absent_cells,
        tenure="RENTED",
    )
    assert placed["home_mortgage_interest"].tolist() == [0.0, 0.0]
    assert unplaced == [
        {
            "output": "home_mortgage_interest",
            "rule": PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE,
            "measure": "dollars",
            "tax_unit_count": None,
            "weighted_total": None,
            "weighted_absolute_total": None,
            "withheld": True,
        }
    ]


@_BOTH_PATHS
def test_a_flag_for_a_second_person_is_dropped_when_there_is_one_filer(
    absent_cells: str,
) -> None:
    unit = [_person(_HEAD), _person(_DEPENDENT, business_is_sstb=True)]
    placed, unplaced = _placed(
        [unit] * 12, {"business_is_sstb": [2.0] * 12}, absent_cells=absent_cells
    )
    assert placed["business_is_sstb"].astype(bool).tolist() == [True, False] * 12
    (record,) = unplaced
    assert (record["measure"], record["tax_unit_count"]) == ("people", 12)
    assert record["weighted_total"] == 12 * _HOUSEHOLD_WEIGHT / 2


# Roles ----------------------------------------------------------------------


@_BOTH_PATHS
@pytest.mark.parametrize("bad_role", [None, "PRIMARY"])
def test_a_missing_or_unknown_role_is_refused(
    absent_cells: str, bad_role: str | None
) -> None:
    unit = [_person(_HEAD, **{_WAGES: 1.0}), _person(bad_role, **{_WAGES: 1.0})]
    with pytest.raises(ValueError, match=r"tax_unit_role_input.*microcosm#2105"):
        _placed([unit], {_WAGES: [5.0]}, absent_cells=absent_cells)


@_BOTH_PATHS
def test_a_table_without_roles_is_refused(absent_cells: str) -> None:
    unit: list[_Person] = [{"age": 45, _WAGES: 1.0}]
    with pytest.raises(ValueError, match=r"tax_unit_role_input.*microcosm#2105"):
        _placed([unit], {_WAGES: [5.0]}, absent_cells=absent_cells)


def test_a_role_problem_stops_the_pass_before_any_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(puf_support, "QRF", _refuse_to_fit)
    frame = _cloned_frame(
        [[_person(_HEAD), _person("PRIMARY")]],
        absent_cells=PUF_ABSENT_CELLS_PRESERVE_NULLS,
    )
    donor = pd.DataFrame({_WAGES: [1.0, 2.0], "weight": [1.0, 1.0]})
    for entry in (
        impute_us_puf_tax_detail_support,
        prepare_us_puf_tax_detail_chain_inputs,
    ):
        with pytest.raises(ValueError, match=r"tax_unit_role_input.*microcosm#2105"):
            entry(
                frame,
                donor,
                predictors=(),
                person_outputs=(_WAGES,),
                tax_unit_outputs=(),
            )


# Any units ------------------------------------------------------------------

_cents = st.integers(-5_000_000, 5_000_000).map(lambda cents: cents / 100)
_amounts = st.one_of(st.just(0.0), _cents)


@st.composite
def _survey_units(draw: st.DrawFn) -> list[list[_Person]]:
    units: list[list[_Person]] = []
    key = 0
    for _ in range(draw(st.integers(1, 4))):
        roles = [
            *([_HEAD] if draw(st.integers(0, 9)) else []),
            *([_SPOUSE] if draw(st.booleans()) else []),
            *([_DEPENDENT] * draw(st.integers(0, 3))),
        ] or [_DEPENDENT]
        unit = []
        for role in roles:
            key += 1
            unit.append(
                _person(
                    role,
                    draw(st.integers(10, 80)),
                    key=key,
                    **{
                        _WAGES: abs(draw(_amounts)),
                        _GAINS: draw(_amounts),
                        _PARTNERSHIP: draw(_amounts),
                    },
                )
            )
        units.append(draw(st.permutations(unit)))
    return units


@settings(max_examples=40, deadline=None)
@given(
    _survey_units(),
    st.lists(st.tuples(_amounts, _amounts, _amounts), min_size=4, max_size=4),
    st.sampled_from(
        [PUF_ABSENT_CELLS_PRESERVE_NULLS, PUF_ABSENT_CELLS_LEGACY_ZERO_FILL]
    ),
    st.integers(1, 50),
)
def test_the_return_total_never_depends_on_dependents_or_order(
    units: list[list[_Person]],
    draws: list[tuple[float, float, float]],
    absent_cells: str,
    factor: int,
) -> None:
    """For any units and any drawn totals:

    - the filers who may hold an output hold its whole total, and nobody when
      no filer may;
    - no filer holds an amount against the total's sign, or more than it;
    - a dependent keeps wages (from age 15) and gains, and no partnership
      income;
    - the survey half is what it was;
    - other amounts on dependents, and another listing order, change no
      filer's amount.
    """

    drawn = {
        _WAGES: [abs(row[0]) for row in draws[: len(units)]],
        _GAINS: [row[1] for row in draws[: len(units)]],
        _PARTNERSHIP: [row[2] for row in draws[: len(units)]],
    }
    frame = _cloned_frame(units, absent_cells=absent_cells)
    finalized, unplaced = _place(frame, drawn, absent_cells=absent_cells)
    survey, placed = _half(frame, 1), _half(finalized, 1)
    pd.testing.assert_frame_equal(_half(finalized, 0), _half(frame, 0))

    dependent = survey["tax_unit_role_input"].eq(_DEPENDENT).to_numpy()
    of_age = survey["age"].ge(15).to_numpy()
    unit_of_person = np.repeat(np.arange(len(units)), [len(unit) for unit in units])
    recorded = {record["output"] for record in unplaced}
    for column, totals in drawn.items():
        allowed = of_age if column == _WAGES else np.ones(len(survey), dtype=bool)
        amounts = placed[column].to_numpy(dtype=np.float64)
        own = survey[column].to_numpy(dtype=np.float64)
        kept = np.where(allowed, own, 0.0) if column != _PARTNERSHIP else own * 0.0
        np.testing.assert_array_equal(amounts[dependent], kept[dependent])
        dropped = False
        for unit, total in enumerate(totals):
            filers = (unit_of_person == unit) & ~dependent
            holders = filers & allowed
            assert (amounts[filers & ~allowed] == 0.0).all()
            if holders.any():
                assert amounts[holders].sum() == pytest.approx(total, abs=1e-6)
            else:
                dropped |= total != 0.0
            assert (amounts[holders] * np.sign(total) >= 0.0).all()
            assert (np.abs(amounts[holders]) <= abs(total) + 1e-6).all()
        assert (column in recorded) == dropped

    changed = [
        [
            {
                **person,
                **(
                    {name: person[name] * factor + factor for name in drawn}
                    if person["tax_unit_role_input"] == _DEPENDENT
                    else {}
                ),
            }
            for person in reversed(unit)
        ]
        for unit in units
    ]
    again, _ = _placed(changed, drawn, absent_cells=absent_cells)
    filers_before = placed[~dependent].set_index("key").sort_index()
    filers_after = again.set_index("key").loc[filers_before.index]
    for column in drawn:
        np.testing.assert_array_equal(filers_after[column], filers_before[column])
