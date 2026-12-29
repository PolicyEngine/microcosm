"""Owners the tax file leaves without property tax keep the survey's (microcosm#2242).

A return shows property tax only when it itemizes. An owner household matched to
any other return would end with none, though 95% of owners in the American
Community Survey pay some. Finalization gives such a household back the amount
its people held before, a dependent's on the head of their return. Every test
runs the finalizer on made-up homes.
"""

from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.puf_support as puf_support
from microcosm.build.us_runtime.battery_bindings import us_declared_thresholds
from microcosm.build.us_runtime.dependent_drawn_income import (
    us_dependent_drawn_income_gate,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    PUF_ABSENT_CELLS_PRESERVE_NULLS,
    PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE,
    PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_RULE,
    clone_us_frame_for_puf_support,
    finalize_us_puf_tax_detail_predictions,
    puf_tax_detail_owner_property_tax_carry_identity,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.build.us_runtime.support_provenance import (
    puf_tax_detail_clone_mask,
    spine_assembly_manifest,
    spine_source_id_column,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_TAX = "real_estate_taxes"
_INTEREST = "home_mortgage_interest"
_GIFTS = "charitable_cash_donations"
_OUTPUTS = (_GIFTS, _TAX, _INTEREST)
_MORTGAGED, _OUTRIGHT = "OWNED_WITH_MORTGAGE", "OWNED_OUTRIGHT"
_FLOOR = puf_support.DONOR_AGING_RECEIPT_MIN_RECORDS

_BOTH_PATHS = pytest.mark.parametrize(
    "absent_cells",
    [PUF_ABSENT_CELLS_LEGACY_ZERO_FILL, PUF_ABSENT_CELLS_PRESERVE_NULLS],
)

# A return: its people as (role, survey property tax), and what it draws.
_Return = tuple[list[tuple[str, float]], dict[str, float]]


def _filer(survey: float = 0.0, **drawn: float) -> _Return:
    return [("HEAD", survey)], drawn


def _finalized_frame(
    homes: list[tuple[str, list[_Return]]],
    *,
    absent_cells: str = PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    origins: list[str] | None = None,
    group_quarters: list[bool] | None = None,
    outputs: tuple[str, ...] = _OUTPUTS,
    pinned: tuple[str, ...] | None = (),
    survey: bool = True,
    spm_per_return: bool = False,
) -> tuple[Frame, list[dict[str, object]]]:
    """Finalize the homes' draws. Returns the frame and the records.

    Each home is its tenure and its returns. Every home weighs 10. Without
    ``survey`` the frame has no property tax column before the draw.
    """

    rows, draws = [], []
    for home, (_, returns) in enumerate(homes, start=1):
        for people, drawn in returns:
            draws.append(drawn)
            for role, amount in people:
                rows.append((home, len(draws), role, amount))
    person = pd.DataFrame(
        rows,
        columns=[
            "person_household_id",
            "person_tax_unit_id",
            "tax_unit_role_input",
            _TAX,
        ],
    )
    ids = np.arange(1, len(person) + 1, dtype=np.int64)
    person = person.assign(
        person_id=ids,
        person_marital_unit_id=ids,
        person_family_id=person["person_household_id"],
        person_spm_unit_id=person[
            "person_tax_unit_id" if spm_per_return else "person_household_id"
        ],
        age=45,
    )
    if not survey:
        person = person.drop(columns=_TAX)
    home_ids = np.arange(1, len(homes) + 1, dtype=np.int64)
    unit_ids = np.arange(1, len(draws) + 1, dtype=np.int64)
    household = pd.DataFrame(
        {"household_id": home_ids, "tenure_type": [tenure for tenure, _ in homes]}
    )
    if group_quarters is not None:
        household["TYPEHUGQ"] = np.where(group_quarters, 3.0, 1.0)
        household.loc[group_quarters, "tenure_type"] = None
    tables = {
        "person": person,
        "household": household,
        "tax_unit": pd.DataFrame({"tax_unit_id": unit_ids}),
        "spm_unit": pd.DataFrame(
            {"spm_unit_id": person["person_spm_unit_id"].unique()}
        ),
        "family": pd.DataFrame({"family_id": home_ids}),
        "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
    }
    metadata = None
    if origins is not None:
        of_home = np.asarray(origins, dtype=object)
        home_of = {
            "person": person["person_household_id"],
            "marital_unit": person["person_household_id"],
            "tax_unit": person.groupby("person_tax_unit_id")[
                "person_household_id"
            ].first(),
        }
        for entity, table in tables.items():
            native = table[US_SCHEMA.entity_id_column(entity)]
            channel = of_home[np.asarray(home_of.get(entity, home_ids)) - 1]
            tables[entity] = table.assign(
                **{
                    support_channel_column(entity): channel,
                    support_source_id_column(entity): native,
                    spine_source_id_column(entity): native,
                    support_clone_index_column(entity): 0,
                }
            )
        metadata = spine_assembly_manifest(tables, channels=("asec", "acs"))
    weights = Weights(np.full(len(homes), 10.0), WeightKind.DESIGN)
    frame = clone_us_frame_for_puf_support(
        Frame(tables, US_SCHEMA, {"household": weights}, metadata=metadata)
    )
    tax_unit = frame.table("tax_unit")
    copied = puf_tax_detail_clone_mask(tax_unit, entity="tax_unit")
    predictions = pd.DataFrame(
        {name: [float(drawn.get(name, 0.0)) for drawn in draws] for name in outputs},
        index=tax_unit.index[copied],
    )
    donor = pd.DataFrame({name: [1_000.0, 3_000.0] for name in outputs}).assign(
        weight=1.0
    )
    diagnostics: list[dict[str, object]] = []
    result = finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        predictions,
        person_outputs=outputs,
        tax_unit_outputs=(),
        tail_bound_diagnostics=diagnostics,
        tail_bound_quantiles={},
        recipient_share_bound_outputs=(),
        donor_level_pin_outputs=pinned,
        absent_cells=absent_cells,
    )
    return result, diagnostics


def _finalize(
    homes: list[tuple[str, list[_Return]]], **options: object
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    """Finalize the homes' draws. Returns the survey half, the copied half, records."""

    result, diagnostics = _finalized_frame(homes, **options)
    person = result.table("person")
    half = puf_tax_detail_clone_mask(person, entity="person")
    return (
        person[~half].reset_index(drop=True),
        person[half].reset_index(drop=True),
        diagnostics,
    )


def _carry(diagnostics: list[dict[str, object]]) -> dict[str, object]:
    (record,) = [
        record
        for record in diagnostics
        if record["rule"] == PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_RULE
    ]
    return record


@_BOTH_PATHS
@pytest.mark.parametrize("tenure", [_MORTGAGED, _OUTRIGHT])
def test_an_owner_whose_return_drew_no_property_tax_keeps_the_survey_amount(
    tenure: str, absent_cells: str
) -> None:
    survey, copied, _ = _finalize(
        [(tenure, [_filer(4_200.0)]), (tenure, [_filer(3_100.0, **{_TAX: 5_500.0})])],
        absent_cells=absent_cells,
    )

    assert copied[_TAX].tolist() == [4_200.0, 5_500.0]
    assert survey[_TAX].tolist() == [4_200.0, 3_100.0]


def test_what_else_the_return_drew_does_not_matter() -> None:
    # An owner can be matched to a renter's return, which has gifts and no
    # property tax. The home still has a tax bill. The second owner has no
    # mortgage, so finalization clears the interest its return drew.
    _, copied, _ = _finalize(
        [
            (_MORTGAGED, [_filer(4_200.0, **{_GIFTS: 900.0})]),
            (_OUTRIGHT, [_filer(2_500.0, **{_INTEREST: 2_000.0})]),
        ],
    )

    assert copied[_TAX].tolist() == [4_200.0, 2_500.0]
    assert copied[_GIFTS].tolist() == [900.0, 0.0]


@pytest.mark.parametrize("spm_per_return", [False, True])
def test_a_home_with_any_drawn_property_tax_keeps_what_was_drawn(
    spm_per_return: bool,
) -> None:
    # An adult child's return drew the home's tax. Adding the parent's survey
    # amount would count the bill twice. In the second home nobody drew any.
    _, copied, _ = _finalize(
        [
            (_MORTGAGED, [_filer(4_200.0), _filer(**{_TAX: 310.0})]),
            (_MORTGAGED, [_filer(3_000.0), _filer()]),
        ],
        spm_per_return=spm_per_return,
    )

    assert copied[_TAX].tolist() == [0.0, 310.0, 3_000.0, 0.0]


def test_the_filer_who_held_the_amount_gets_it_back() -> None:
    _, copied, _ = _finalize(
        [(_MORTGAGED, [([("HEAD", 0.0), ("SPOUSE", 1_800.0)], {})])]
    )

    assert copied[_TAX].tolist() == [0.0, 1_800.0]


@_BOTH_PATHS
def test_a_dependents_amount_goes_to_the_head_of_their_return(
    absent_cells: str,
) -> None:
    # A disabled owner heads the first home, and the mother who lives with them
    # claims them. The return keeps the survey's total. In the second home the
    # amount goes to the return that claims its holder and to no other.
    survey, copied, _ = _finalize(
        [
            (_MORTGAGED, [([("DEPENDENT", 4_200.0), ("HEAD", 0.0)], {})]),
            (
                _OUTRIGHT,
                [
                    _filer(),
                    ([("HEAD", 100.0), ("SPOUSE", 0.0), ("DEPENDENT", 900.0)], {}),
                ],
            ),
        ],
        absent_cells=absent_cells,
    )

    assert copied[_TAX].tolist() == [0.0, 4_200.0, 0.0, 1_000.0, 0.0, 0.0]
    assert survey[_TAX].tolist() == [4_200.0, 0.0, 0.0, 100.0, 0.0, 900.0]


def test_the_carry_passes_the_check_on_what_copied_dependents_hold() -> None:
    # The base refuses a build in which one copied dependent holds an amount
    # that only a filer can hold (microcosm#2105).
    frame, _ = _finalized_frame(
        [(_MORTGAGED, [([("DEPENDENT", 4_200.0), ("HEAD", 0.0)], {})])]
    )
    person = frame.table("person")
    read = (
        puf_support._PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS
        | puf_support.PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS
    )
    frame = frame.with_columns(
        "person", **dict.fromkeys(sorted(read - set(person)), np.zeros(len(person)))
    )

    result = us_dependent_drawn_income_gate(
        frame, **us_declared_thresholds("us_base_dependent_drawn_income")
    )

    assert person[_TAX].sum() == 2 * 4_200.0
    assert result.failures == ()


@_BOTH_PATHS
def test_homes_that_are_not_owned_stay_at_zero(absent_cells: str) -> None:
    # The survey step gives renters no amount. A stray one is not carried.
    _, copied, records = _finalize(
        [
            ("RENTED", [_filer(700.0)]),
            ("NONE", [_filer(800.0)]),
            (_MORTGAGED, [_filer(900.0)]),
            (_MORTGAGED, [_filer(4_200.0)]),
        ],
        group_quarters=[False, False, True, False],
        origins=["asec", "acs", "acs", "acs"],
        absent_cells=absent_cells,
    )

    assert copied[_TAX].tolist() == [0.0, 0.0, 0.0, 4_200.0]
    assert _carry(records)["filled"]["withheld"]


def test_the_stacked_path_fills_an_acs_copy_and_keeps_survey_nulls() -> None:
    survey, copied, _ = _finalize(
        [(_MORTGAGED, [_filer(4_200.0)]), (_MORTGAGED, [_filer(np.nan)])],
        origins=["acs", "asec"],
        absent_cells=PUF_ABSENT_CELLS_PRESERVE_NULLS,
    )

    assert copied[_TAX].tolist() == [4_200.0, 0.0]
    assert survey[_TAX].iloc[0] == 4_200.0
    assert np.isnan(survey[_TAX].iloc[1])


@_BOTH_PATHS
def test_a_frame_without_a_survey_amount_is_unchanged(absent_cells: str) -> None:
    homes = [(_MORTGAGED, [_filer()]), (_MORTGAGED, [_filer(**{_TAX: 5_500.0})])]
    _, copied, records = _finalize(homes, survey=False, absent_cells=absent_cells)

    assert copied[_TAX].tolist() == [0.0, 5_500.0]
    assert PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_RULE not in {
        record["rule"] for record in records
    }


def test_a_chain_that_does_not_draw_property_tax_leaves_it_alone() -> None:
    _, copied, records = _finalize(
        [(_MORTGAGED, [_filer(4_200.0)]), ("RENTED", [_filer(700.0)])],
        outputs=(_GIFTS,),
    )

    assert copied[_TAX].tolist() == [4_200.0, 700.0]
    assert not records


def test_the_record_counts_the_filled_homes_and_the_owners_left_at_zero() -> None:
    # A true zero in the survey stays zero, and is not counted as filled. A home
    # weighs 10, and its copy on the tax-file half 5.
    filled = [(_MORTGAGED, [_filer(1_000.0 + home)]) for home in range(_FLOOR)]
    zero = [(_OUTRIGHT, [_filer()])] * (_FLOOR + 1)
    drew = [(_MORTGAGED, [_filer(9_000.0, **{_TAX: 2_000.0})])]
    renter = [("RENTED", [_filer()])]
    _, copied, records = _finalize([*filled, *zero, *drew, *renter])

    total = 1_000.0 * _FLOOR + sum(range(_FLOOR))
    assert _carry(records) == {
        "output": _TAX,
        "rule": PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_RULE,
        "filled": {
            "household_count": _FLOOR,
            "weighted_households": 5.0 * _FLOOR,
            "withheld": False,
            "weighted_total": 5.0 * total,
        },
        "owners_still_at_zero": {
            "household_count": _FLOOR + 1,
            "weighted_households": 5.0 * (_FLOOR + 1),
            "withheld": False,
        },
    }
    assert copied[_TAX].sum() == total + 2_000.0


def test_the_record_withholds_a_small_group() -> None:
    homes = [(_MORTGAGED, [_filer(1_000.0)])] * (_FLOOR - 1)
    _, _, records = _finalize(homes)

    withheld = {
        "household_count": None,
        "weighted_households": None,
        "withheld": True,
    }
    assert _carry(records)["filled"] == {**withheld, "weighted_total": None}
    assert _carry(records)["owners_still_at_zero"] == withheld


def test_the_pin_never_sees_a_carried_amount() -> None:
    # The pin sets the drawn amounts' level to the donor's. Amounts put back
    # before it would pull that level down and raise every itemizer.
    homes = [
        (_MORTGAGED, [_filer(500.0)]),
        (_MORTGAGED, [_filer(500.0, **{_TAX: 4_000.0})]),
        (_MORTGAGED, [_filer(500.0, **{_TAX: 6_000.0})]),
    ]

    def pin(records: list[dict[str, object]]) -> list[dict[str, object]]:
        rule = PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE
        return [record for record in records if record["rule"] == rule]

    _, copied, records = _finalize(homes, pinned=None)
    _, without, plain = _finalize(homes, pinned=None, survey=False)

    # The donor pays 2,000 a payer and the draws 5,000, so the factor is 0.4.
    assert copied[_TAX].tolist() == pytest.approx([500.0, 1_600.0, 2_400.0])
    assert without[_TAX].tolist() == pytest.approx([0.0, 1_600.0, 2_400.0])
    assert pin(records) == pin(plain)


def test_the_identity_names_the_rule_and_its_tenures() -> None:
    identity = puf_tax_detail_owner_property_tax_carry_identity()

    assert identity == {
        "rule": "owner_household_zero_total_survey_carry",
        "schema_version": 2,
        "output": _TAX,
        "source": "own_row_before_finalization_dependents_to_return_head",
        "household_test": "owned_tenure_and_zero_household_total",
        "owned_tenures": [_OUTRIGHT, _MORTGAGED],
        "channel": "puf_clone_arm_only",
        "seam": "after_donor_level_pin_before_cps_social_security_restore",
        "receipt_min_households": _FLOOR,
    }
    changed = deepcopy(identity)
    changed["owned_tenures"].pop()
    assert puf_tax_detail_owner_property_tax_carry_identity() == identity != changed


_amount = st.one_of(st.just(0.0), st.floats(min_value=1.0, max_value=50_000.0))
_role = st.sampled_from(["SPOUSE", "DEPENDENT"])


@st.composite
def _home(draw: st.DrawFn) -> tuple[str, list[_Return]]:
    returns = []
    for _ in range(draw(st.integers(1, 3))):
        others = draw(st.lists(st.tuples(_role, _amount), max_size=2))
        # A return has one spouse at most.
        seen = [role for role, _ in others].count("SPOUSE") > 1
        people = [("HEAD", draw(_amount)), *([] if seen else others)]
        returns.append((people, {_TAX: draw(_amount), _GIFTS: draw(_amount)}))
    return draw(st.sampled_from([_MORTGAGED, _OUTRIGHT, "RENTED", "NONE"])), returns


@_BOTH_PATHS
@settings(max_examples=40, deadline=None)
@given(homes=st.lists(_home(), min_size=1, max_size=6))
def test_the_carry_moves_only_owner_homes_with_nothing_drawn(
    absent_cells: str, homes: list[tuple[str, list[_Return]]]
) -> None:
    survey, copied, _ = _finalize(homes, absent_cells=absent_cells)
    # The survey's payer decides which spouse holds a drawn amount, so the run
    # to compare with keeps the survey column and skips only the carry.
    with patch.object(puf_support, "_carry_survey_property_tax_to_owners"):
        _, without, _ = _finalize(homes, absent_cells=absent_cells)
    before = [
        amount for _, returns in homes for people, _ in returns for _, amount in people
    ]

    assert survey[_TAX].tolist() == before
    assert copied[_GIFTS].tolist() == without[_GIFTS].tolist()
    rows = copied.assign(before=before, drawn=without[_TAX])
    for (tenure, _), (_, home) in zip(
        homes, rows.groupby("person_household_id", sort=False), strict=True
    ):
        dependent = home["tax_unit_role_input"].eq("DEPENDENT")
        assert not home.loc[dependent, _TAX].any()
        if tenure not in {_MORTGAGED, _OUTRIGHT} or home["drawn"].any():
            assert home[_TAX].tolist() == home["drawn"].tolist()
            continue
        # A filer keeps their own amount, and the head holds the dependents' too.
        given_back = home["before"].mask(dependent, 0.0)
        claimed = home["before"].where(dependent, 0.0)
        claimed = claimed.groupby(home["person_tax_unit_id"]).transform("sum")
        given_back += claimed.where(home["tax_unit_role_input"].eq("HEAD"), 0.0)
        assert home[_TAX].tolist() == pytest.approx(given_back.tolist())
