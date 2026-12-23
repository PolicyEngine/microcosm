"""Who holds a tax return's drawn total on a copied record (microcosm#2105).

The PUF pass draws one total per tax unit and output. A return reports its
head's and spouse's amounts, so the two of them hold the total. A dependent
keeps what the survey recorded for them where the survey asks each person, and
holds nothing else, except that tuition goes to the unit's students. On a copied
ACS record nobody under 15 holds any drawn income, the unit's head included.

Every test runs the finalizer on made-up survey units. Up to "The steps around
the placement" the donor has a positive amount on every record and the
donor-level pin is off, so no later step moves what the placement wrote. The
tests after that turn one of those steps on, or all of them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.puf_support as puf_support
from microcosm.build.us_runtime.acs_income_universe import ACS_INCOME_UNIVERSE_INPUTS
from microcosm.build.us_runtime.cps_carried import CPS_CARRIED_PERSON_INPUTS
from microcosm.build.us_runtime.education_tuition import EDUCATION_TOTALS
from microcosm.build.us_runtime.puf_support import (
    PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    PUF_ABSENT_CELLS_PRESERVE_NULLS,
    PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    PUF_TAX_DETAIL_PERSON_OUTPUTS,
    PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS,
    PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE,
    clone_us_frame_for_puf_support,
    finalize_us_puf_tax_detail_predictions,
    impute_us_puf_tax_detail_support,
    prepare_us_puf_tax_detail_chain_inputs,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.build.us_runtime.support_provenance import (
    puf_tax_detail_clone_mask,
    spine_assembly_manifest,
    spine_source_id_column,
    support_copy_rank_series,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_SURVEY_HELD = puf_support.PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS
_FILER_ONLY = puf_support._PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS
_ALL_MEMBER = puf_support._PUF_TAX_DETAIL_ALL_MEMBER_PERSON_OUTPUTS
_FLAGS = puf_support._PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS

_HEAD, _SPOUSE, _DEPENDENT = "HEAD", "SPOUSE", "DEPENDENT"
_WAGES = "employment_income_before_lsr"
_GAINS = "short_term_capital_gains"
_PARTNERSHIP = "partnership_income"
_TUITION = "qualified_tuition_expenses"
_STUDENT = "is_full_time_college_student"
_INTEREST = "taxable_interest_income"
_RETIREMENT = "social_security_retirement"
_DISABILITY = "social_security_disability"
_SURVIVORS = "social_security_survivors"
_SOCIAL_SECURITY = PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS
_PRIVATE = "taxable_private_pension_income"
_PUBLIC = "taxable_public_pension_income"
_FEDERAL = "taxable_federal_pension_income"
_MORTGAGE = "first_home_mortgage_balance"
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
    household_weights: list[float] | None = None,
    origins: list[str] | None = None,
) -> Frame:
    """Clone one-household survey tax units into the PUF-detail half.

    A column one person has and another lacks is missing on the other. Every
    household has the same weight unless ``household_weights`` says otherwise.
    ``origins`` gives each unit's survey, ``"asec"`` or ``"acs"``, as the stacked
    pool records it. Without it the frame is the CPS one that records none.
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
    if household_weights is None:
        household_weights = [_HOUSEHOLD_WEIGHT] * len(ids)
    weights = Weights(np.asarray(household_weights), WeightKind.DESIGN)
    metadata = None
    if origins is not None:
        of_unit = np.asarray(origins, dtype=object)
        of_person = of_unit[unit_of_person - 1]
        for entity, table in tables.items():
            by_person = entity in {"person", "marital_unit"}
            native_ids = table[US_SCHEMA.entity_id_column(entity)]
            tables[entity] = table.assign(
                **{
                    support_channel_column(entity): of_person if by_person else of_unit,
                    support_source_id_column(entity): native_ids,
                    spine_source_id_column(entity): native_ids,
                    support_clone_index_column(entity): 0,
                }
            )
        metadata = spine_assembly_manifest(tables, channels=("asec", "acs"))
    return clone_us_frame_for_puf_support(
        Frame(tables, US_SCHEMA, {"household": weights}, metadata=metadata)
    )


def _place(
    frame: Frame,
    drawn: dict[str, list[float]],
    *,
    absent_cells: str,
    donor: pd.DataFrame | None = None,
    pinned: tuple[str, ...] | None = (),
) -> tuple[Frame, list[dict[str, object]]]:
    """Finalize ``drawn``, one total per unit and output, in production order.

    ``pinned`` names the outputs the donor-level pin moves, and ``None`` pins
    every amount.
    """

    person_outputs = [name for name in PUF_TAX_DETAIL_PERSON_OUTPUTS if name in drawn]
    tax_unit_outputs = [
        name for name in PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS if name in drawn
    ]
    outputs = [*person_outputs, *tax_unit_outputs]
    assert len(outputs) == len(drawn)
    tax_unit = frame.table("tax_unit")
    copied = puf_tax_detail_clone_mask(tax_unit, entity="tax_unit")
    predictions = pd.DataFrame(
        {name: np.asarray(drawn[name], dtype=np.float64) for name in outputs},
        index=tax_unit.index[copied],
    )
    if donor is None:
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
        person_outputs=tuple(person_outputs),
        tax_unit_outputs=tuple(tax_unit_outputs),
        tail_bound_diagnostics=diagnostics,
        tail_bound_quantiles={},
        recipient_share_bound_outputs=(),
        donor_level_pin_outputs=pinned,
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
    half = person[support_copy_rank_series(person, entity="person").eq(clone_index)]
    return half.sort_values(support_source_id_column("person")).reset_index(drop=True)


def _placed(
    units: list[list[_Person]],
    drawn: dict[str, list[float]],
    *,
    absent_cells: str,
    tenure: str = "OWNED_WITH_MORTGAGE",
    origins: list[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frame = _cloned_frame(
        units, absent_cells=absent_cells, tenure=tenure, origins=origins
    )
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
    assert set(declared) == set(PUF_TAX_DETAIL_PERSON_OUTPUTS)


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
    unit = [
        _person(_HEAD, 70, **{_PUBLIC: 0.0, _FEDERAL: 0.0}),
        _person(_DEPENDENT, 68, **{_PUBLIC: 900.0, _FEDERAL: 300.0}),
    ]
    drawn = {_PRIVATE: [500.0], _PUBLIC: [500.0]}
    placed, _ = _placed([unit], drawn, absent_cells=absent_cells)
    assert placed.loc[1, _PUBLIC] == 900.0
    assert placed.loc[1, _FEDERAL] == pytest.approx(300.0)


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


# People under 15 on a copied ACS record --------------------------------------


@_BOTH_PATHS
@pytest.mark.parametrize("total", [900.0, -900.0])
def test_an_acs_child_who_heads_a_unit_holds_no_drawn_gain_or_loss(
    absent_cells: str, total: float
) -> None:
    placed, unplaced = _placed(
        [[_person(_HEAD, 14)]] * 12,
        {_GAINS: [total] * 12},
        absent_cells=absent_cells,
        origins=["acs"] * 12,
    )
    assert placed[_GAINS].eq(0.0).all()
    # The two halves share the household's weight.
    weight = 12 * _HOUSEHOLD_WEIGHT / 2
    assert unplaced == [
        {
            "output": _GAINS,
            "rule": PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE,
            "measure": "dollars",
            "tax_unit_count": 12,
            "weighted_total": total * weight,
            "weighted_absolute_total": abs(total) * weight,
            "withheld": False,
        }
    ]


@_BOTH_PATHS
def test_an_acs_child_who_heads_a_unit_holds_no_income_output(
    absent_cells: str,
) -> None:
    drawn = {
        name: [1.0 if name in _FLAGS else 100.0] * 2
        for name in PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS
        if name not in EDUCATION_TOTALS
    }
    placed, unplaced = _placed(
        [[_person(_HEAD, 14)], [_person(_HEAD, 45)]],
        drawn,
        absent_cells=absent_cells,
        origins=["acs", "acs"],
    )
    income = set(drawn) & set(ACS_INCOME_UNIVERSE_INPUTS)
    child, adult = (placed.loc[row, list(drawn)].astype("float64") for row in (0, 1))
    assert (adult > 0.0).all()
    # The rule doesn't cover Social Security or deductions.
    assert set(child.index[child.eq(0.0)]) == income
    assert {record["output"] for record in unplaced} == income


@_BOTH_PATHS
@pytest.mark.parametrize(
    ("origin", "unit", "expected"),
    [
        # The spouse is old enough, so the spouse holds the whole total.
        ("acs", [_person(_HEAD, 14), _person(_SPOUSE, 15)], [0.0, 900.0]),
        ("acs", [_person(_HEAD, 15)], [900.0]),
        # An ACS dependent keeps a survey amount from age 15 only.
        (
            "acs",
            [
                _person(_HEAD),
                _person(_DEPENDENT, 14, **{_GAINS: 70.0}),
                _person(_DEPENDENT, 15, **{_GAINS: 70.0}),
            ],
            [900.0, 0.0, 70.0],
        ),
        # The rule covers copied ACS records, not copied CPS ones.
        ("asec", [_person(_HEAD, 14)], [900.0]),
        (
            "asec",
            [_person(_HEAD), _person(_DEPENDENT, 14, **{_GAINS: 70.0})],
            [900.0, 70.0],
        ),
    ],
)
def test_who_holds_a_gain_when_somebody_is_under_15(
    absent_cells: str, origin: str, unit: list[_Person], expected: list[float]
) -> None:
    placed, unplaced = _placed(
        [unit], {_GAINS: [900.0]}, absent_cells=absent_cells, origins=[origin]
    )
    assert placed[_GAINS].tolist() == expected
    assert unplaced == []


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


# The steps around the placement ---------------------------------------------


@_BOTH_PATHS
def test_a_dependents_benefit_does_not_type_the_filers(absent_cells: str) -> None:
    unit = [
        _person(_HEAD, 70, **{_RETIREMENT: 900.0, _DISABILITY: 0.0}),
        _person(_DEPENDENT, 30, **{_RETIREMENT: 0.0, _DISABILITY: 8_100.0}),
    ]
    drawn = {name: [0.0] for name in _SOCIAL_SECURITY} | {_RETIREMENT: [2_000.0]}
    placed, _ = _placed([unit], drawn, absent_cells=absent_cells)
    assert placed[_RETIREMENT].tolist() == [2_000.0, 0.0]
    assert placed[_DISABILITY].tolist() == [0.0, 8_100.0]


@_BOTH_PATHS
def test_an_untyped_benefit_takes_the_filers_weighted_mix(absent_cells: str) -> None:
    # No filer in the third unit reported a benefit type. Among filers, 3 in 4
    # weighted dollars are retirement and the rest are disability, so its total
    # splits that way. The dependent's survivor benefit is no part of the mix.
    nothing = dict.fromkeys(_SOCIAL_SECURITY, 0.0)
    units = [
        [_person(_HEAD, 70, **{**nothing, _RETIREMENT: 900.0})],
        [_person(_HEAD, 50, **{**nothing, _DISABILITY: 900.0})],
        [
            _person(_HEAD, 70, **nothing),
            _person(_DEPENDENT, 16, **{**nothing, _SURVIVORS: 5_000.0}),
        ],
    ]
    frame = _cloned_frame(
        units, absent_cells=absent_cells, household_weights=[30.0, 10.0, 20.0]
    )
    drawn = {name: [0.0] * 3 for name in _SOCIAL_SECURITY}
    drawn[_RETIREMENT] = [1_000.0, 1_000.0, 800.0]
    finalized, _ = _place(frame, drawn, absent_cells=absent_cells)
    placed = _half(finalized, 1)
    assert placed[_RETIREMENT].tolist() == [1_000.0, 0.0, 600.0, 0.0]
    assert placed[_DISABILITY].tolist() == [0.0, 1_000.0, 200.0, 0.0]
    assert placed[_SURVIVORS].tolist() == [0.0, 0.0, 0.0, 5_000.0]


@_BOTH_PATHS
def test_a_dependents_pension_does_not_type_the_filers(absent_cells: str) -> None:
    # The second unit's head reported no pension, so the filers' mix types it.
    # The only filer who reported one has a private pension.
    units = [
        [
            _person(_HEAD, 70, **{_PRIVATE: 100.0, _PUBLIC: 0.0}),
            _person(_DEPENDENT, 68, **{_PRIVATE: 0.0, _PUBLIC: 900.0}),
        ],
        [_person(_HEAD, 70, **{_PRIVATE: 0.0, _PUBLIC: 0.0})],
    ]
    drawn = {_PRIVATE: [400.0, 600.0], _PUBLIC: [0.0, 0.0]}
    placed, _ = _placed(units, drawn, absent_cells=absent_cells)
    assert placed[_PRIVATE].tolist() == [400.0, 0.0, 600.0]
    assert placed[_PUBLIC].tolist() == [0.0, 900.0, 0.0]


@_BOTH_PATHS
def test_a_dependents_federal_pension_sets_no_filers_share(absent_cells: str) -> None:
    # The second unit's head reported no public pension, so its federal share is
    # the filers' own, and no filer has a federal pension.
    units = [
        [
            _person(_HEAD, 70, **{_PUBLIC: 100.0, _FEDERAL: 0.0}),
            _person(_DEPENDENT, 68, **{_PUBLIC: 900.0, _FEDERAL: 900.0}),
        ],
        [_person(_HEAD, 70, **{_PUBLIC: 0.0, _FEDERAL: 0.0})],
    ]
    drawn = {_PRIVATE: [0.0, 0.0], _PUBLIC: [400.0, 600.0]}
    placed, _ = _placed(units, drawn, absent_cells=absent_cells)
    assert placed[_PUBLIC].tolist() == [400.0, 900.0, 600.0]
    assert placed[_FEDERAL].tolist() == [0.0, 900.0, 0.0]


@_BOTH_PATHS
@pytest.mark.parametrize("person_outputs", [{}, {_WAGES: [1.0, 1.0]}])
def test_a_mortgage_needs_a_filer_in_the_unit(
    absent_cells: str, person_outputs: dict[str, list[float]]
) -> None:
    # All the units live in mortgaged homes. Only the first has a head or spouse.
    units = [[_person(_HEAD), _person(_DEPENDENT)], *[[_person(_DEPENDENT, 17)]] * 12]
    frame = _cloned_frame(units, absent_cells=absent_cells)
    drawn = {
        **{name: values[:1] * 13 for name, values in person_outputs.items()},
        _MORTGAGE: [90_000.0, *[80_000.0] * 12],
        "first_home_mortgage_origination_year": [2015.0] * 13,
    }
    finalized, unplaced = _place(frame, drawn, absent_cells=absent_cells)
    tax_unit = finalized.table("tax_unit")
    copied = tax_unit[tax_unit[support_clone_index_column("tax_unit")].eq(1)]
    copied = copied.sort_values("tax_unit_id")
    assert copied[_MORTGAGE].tolist() == [90_000.0, *[0.0] * 12]
    years = copied["first_home_mortgage_origination_year"]
    assert years.tolist() == [2015.0, *[0.0] * 12]
    # The dropped balances are recorded. A year is no amount, so it isn't.
    weighted = 12 * 80_000.0 * _HOUSEHOLD_WEIGHT / 2
    assert [record for record in unplaced if record["output"] != _WAGES] == [
        {
            "output": _MORTGAGE,
            "rule": PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE,
            "measure": "dollars",
            "tax_unit_count": 12,
            "weighted_total": weighted,
            "weighted_absolute_total": weighted,
            "withheld": False,
        }
    ]


@_BOTH_PATHS
def test_passive_income_without_business_income_is_dropped_and_recorded(
    absent_cells: str,
) -> None:
    # Twelve units drew a passive gain and one a passive loss, all without any
    # partnership or S-corporation income for it to be a part of.
    passive = [60.0] * 12 + [-100.0]
    placed, unplaced = _placed(
        [[_person(_HEAD)]] * 13,
        {
            _PARTNERSHIP: [0.0] * 13,
            "s_corp_income": [0.0] * 13,
            "passive_partnership_s_corp_income": passive,
        },
        absent_cells=absent_cells,
    )
    assert placed["passive_partnership_s_corp_income"].eq(0.0).all()
    weight = _HOUSEHOLD_WEIGHT / 2
    assert unplaced == [
        {
            "output": "passive_partnership_s_corp_income",
            "rule": PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE,
            "measure": "dollars",
            "tax_unit_count": 13,
            "weighted_total": 620.0 * weight,
            "weighted_absolute_total": 820.0 * weight,
            "withheld": False,
        }
    ]


@_BOTH_PATHS
def test_pruning_counts_and_moves_the_filers_only(absent_cells: str) -> None:
    # Half the donor's returns have interest, so the two largest of the four
    # drawn totals stay and take the others' dollars. The dependent's 9,000 is
    # on their own return: it doesn't make the first unit the largest, and
    # nothing prunes or scales it.
    units = [
        [_person(_HEAD), _person(_DEPENDENT, **{_INTEREST: 9_000.0})],
        [_person(_HEAD)],
        [_person(_HEAD, **{_INTEREST: 30.0}), _person(_SPOUSE, **{_INTEREST: 10.0})],
        [_person(_HEAD)],
    ]
    drawn = {_INTEREST: [100.0, 200.0, 300.0, 400.0]}
    donor = pd.DataFrame(
        {_INTEREST: [100.0, 200.0, 300.0, 400.0, 0.0, 0.0, 0.0, 0.0], "weight": 1.0}
    )
    frame = _cloned_frame(units, absent_cells=absent_cells)
    finalized, _ = _place(frame, drawn, absent_cells=absent_cells, donor=donor)
    interest = _half(finalized, 1)[_INTEREST].to_numpy(dtype=np.float64)
    scale = 1_000.0 / 700.0
    expected = [0.0, 9_000.0, 0.0, 225.0 * scale, 75.0 * scale, 400.0 * scale]
    np.testing.assert_allclose(interest, expected, rtol=1e-12)


@_BOTH_PATHS
def test_the_pin_measures_and_moves_the_filers_only(absent_cells: str) -> None:
    # The donor's returns gain 1,000 each and none has a loss. The filers' draws
    # average 200, so the pin multiplies them by 5. The dependents' own gain and
    # loss are on no drawn return: they neither count nor move.
    units = [
        [_person(_HEAD), _person(_DEPENDENT, **{_GAINS: 7_000.0})],
        [_person(_DEPENDENT, **{_GAINS: -600.0}), _person(_HEAD)],
    ]
    donor = pd.DataFrame({_GAINS: [1_000.0, 1_000.0], "weight": 1.0})
    frame = _cloned_frame(units, absent_cells=absent_cells)
    finalized, _ = _place(
        frame,
        {_GAINS: [100.0, 300.0]},
        absent_cells=absent_cells,
        donor=donor,
        pinned=None,
    )
    placed = _half(finalized, 1)
    assert placed[_GAINS].tolist() == [500.0, 7_000.0, -600.0, 1_500.0]


@_BOTH_PATHS
@pytest.mark.parametrize(
    "entities", [("person",), ("tax_unit",), ("person", "tax_unit")]
)
def test_a_clone_index_stored_as_text_changes_nothing(
    absent_cells: str, entities: tuple[str, ...]
) -> None:
    # Interest is pruned on people, the production deduction on tax units, and
    # the pin moves all three outputs. The dependents' own amounts stay.
    units = [
        [_person(_HEAD), _person(_DEPENDENT, **{_INTEREST: 9_000.0, _GAINS: 7_000.0})],
        [_person(_HEAD)],
        [_person(_DEPENDENT, **{_GAINS: -600.0}), _person(_HEAD)],
        [_person(_HEAD), _person(_SPOUSE)],
    ]
    production = "domestic_production_ald"
    drawn = {
        _INTEREST: [100.0, 200.0, 300.0, 400.0],
        _GAINS: [100.0, 300.0, -50.0, 0.0],
        production: [40.0, 30.0, 20.0, 10.0],
    }
    donor = pd.DataFrame(
        {
            _INTEREST: [100.0, 200.0, 300.0, 400.0, 0.0, 0.0, 0.0, 0.0],
            _GAINS: [1_000.0, 500.0, -80.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            production: [10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0],
            "weight": 1.0,
        }
    )
    frame = _cloned_frame(units, absent_cells=absent_cells)
    as_text = frame
    for entity in entities:
        column = support_clone_index_column(entity)
        text = frame.table(entity)[column].astype(str)
        as_text = as_text.with_columns(entity, **{column: text})
    options = {"absent_cells": absent_cells, "donor": donor, "pinned": None}
    expected, _ = _place(frame, drawn, **options)
    finalized, _ = _place(as_text, drawn, **options)

    interest = _half(expected, 1)[_INTEREST]
    assert interest.tolist()[1] == 9_000.0
    assert int(interest.gt(0.0).sum()) == 3
    for clone_index in (0, 1):
        for column in (_INTEREST, _GAINS):
            pd.testing.assert_series_equal(
                _half(finalized, clone_index)[column],
                _half(expected, clone_index)[column],
            )
    pd.testing.assert_series_equal(
        finalized.table("tax_unit")[production], expected.table("tax_unit")[production]
    )
    assert expected.table("tax_unit")[production].gt(0.0).sum() == 2


@_BOTH_PATHS
def test_the_pin_measures_tuition_on_everybody(absent_cells: str) -> None:
    unit = [_person(_HEAD), _person(_DEPENDENT, 20, **{_TUITION: 300.0})]
    donor = pd.DataFrame({_TUITION: [4_000.0, 8_000.0], "weight": 1.0})
    frame = _cloned_frame([unit], absent_cells=absent_cells)
    finalized, _ = _place(
        frame,
        {_TUITION: [4_000.0]},
        absent_cells=absent_cells,
        donor=donor,
        pinned=None,
    )
    assert _half(finalized, 1)[_TUITION].tolist() == [0.0, 6_000.0]


# What every step may draw on, and what the draws and donor hold. The donor has
# zeros, gains and losses, so pruning and both of the pin's legs apply.
_NONNEGATIVE = (_WAGES, _INTEREST, *_SOCIAL_SECURITY, _PRIVATE, _PUBLIC, _MORTGAGE)
_SIGNED = (_GAINS, _PARTNERSHIP)
_EVERY_STEP_DONOR = pd.DataFrame(
    {
        **{
            name: [0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 1_000.0, 20_000.0]
            for name in _NONNEGATIVE
        },
        **{
            name: [0.0, 0.0, -400.0, -9_000.0, 0.0, 50.0, 1_000.0, 20_000.0]
            for name in _SIGNED
        },
        "weight": [3.0, 1.0, 2.0, 1.0, 5.0, 2.0, 2.0, 1.0],
    }
)


@st.composite
def _own_amounts(draw: st.DrawFn) -> _Person:
    own: _Person = {
        name: abs(draw(_amounts)) for name in _NONNEGATIVE if name != _MORTGAGE
    }
    own |= {name: draw(_amounts) for name in _SIGNED}
    own[_FEDERAL] = own[_PUBLIC] * draw(st.sampled_from([0.0, 0.5, 1.0]))
    return own


@st.composite
def _units_and_other_dependents(
    draw: st.DrawFn,
) -> tuple[list[list[_Person]], list[list[_Person]]]:
    """Survey units, and the same units with other amounts on the dependents."""

    units, others = [], []
    for _ in range(draw(st.integers(2, 5))):
        roles = [
            *([_HEAD] if draw(st.integers(0, 9)) else []),
            *([_SPOUSE] if draw(st.booleans()) else []),
            *([_DEPENDENT] * draw(st.integers(0, 2))),
        ] or [_DEPENDENT]
        unit = [
            _person(role, draw(st.integers(10, 80)), **draw(_own_amounts()))
            for role in draw(st.permutations(roles))
        ]
        units.append(unit)
        others.append(
            [
                person | draw(_own_amounts())
                if person["tax_unit_role_input"] == _DEPENDENT
                else person
                for person in unit
            ]
        )
    return units, others


@settings(max_examples=40, deadline=None)
@given(
    _units_and_other_dependents(),
    st.data(),
    st.sampled_from(
        [PUF_ABSENT_CELLS_PRESERVE_NULLS, PUF_ABSENT_CELLS_LEGACY_ZERO_FILL]
    ),
)
def test_no_step_lets_a_dependents_amount_reach_a_filer(
    both: tuple[list[list[_Person]], list[list[_Person]]],
    data: st.DataObject,
    absent_cells: str,
) -> None:
    """For any units and draws, through the shares, the mortgage mask, the
    placement, the pruning and the pin:

    - other amounts on the dependents change no filer's amount and no tax-unit
      amount;
    - each dependent ends with their own survey amounts, and with nothing in an
      output only a return reports;
    - a unit with no head or spouse has no mortgage.
    """

    units, others = both
    size = {"min_size": len(units), "max_size": len(units)}
    drawn = {
        name: [abs(value) for value in data.draw(st.lists(_amounts, **size))]
        for name in _NONNEGATIVE
    } | {name: data.draw(st.lists(_amounts, **size)) for name in _SIGNED}

    results = []
    for people in (units, others):
        frame = _cloned_frame(people, absent_cells=absent_cells)
        finalized, _ = _place(
            frame,
            drawn,
            absent_cells=absent_cells,
            donor=_EVERY_STEP_DONOR,
            pinned=None,
        )
        survey, placed = _half(frame, 1), _half(finalized, 1)
        dependent = survey["tax_unit_role_input"].eq(_DEPENDENT)
        for name in (*(set(drawn) - {_MORTGAGE}), _FEDERAL):
            own = survey[name].to_numpy(dtype=np.float64)
            if name == _WAGES:
                own = np.where(survey["age"].ge(15), own, 0.0)
            elif name == _PARTNERSHIP:
                own = np.zeros_like(own)
            np.testing.assert_allclose(
                placed.loc[dependent, name], own[dependent], rtol=1e-12
            )
        results.append((placed[~dependent], finalized.table("tax_unit")))

    (filers, tax_unit), (filers_again, tax_unit_again) = results
    pd.testing.assert_frame_equal(filers_again, filers, check_exact=True)
    pd.testing.assert_frame_equal(tax_unit_again, tax_unit, check_exact=True)
    copied = tax_unit[tax_unit[support_clone_index_column("tax_unit")].eq(1)]
    without_a_filer = ~copied["tax_unit_id"].isin(filers["person_tax_unit_id"])
    assert copied.loc[without_a_filer, _MORTGAGE].eq(0.0).all()
