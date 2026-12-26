"""Reviewer's second round: the five repaired points, end to end and at the edges. Shares no helper with the builder's tests."""

import importlib
import itertools
import sys

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import scf_education_debt as debt
from microcosm.build.us_runtime import snap_fill_asset_propensity as snap
from microcosm.build.us_runtime.eligibility_inputs import (
    _LEGACY_OUTPUT_COLUMNS,
    us_eligibility_inputs_signal_gate,
)
from microcosm.build.us_runtime.puf_support import clone_us_frame_for_puf_support
from microcosm.build.us_runtime.survivor_income import (
    derive_us_survivor_and_assistance_inputs,
    with_us_survivor_income_by_source,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for

RAW = ["FIN_VAL", "SRVS_VAL", "SUR_SC1", "SUR_SC2", "SUR_VAL1", "SUR_VAL2"]
PAIR = ["financial_assistance", "survivor_benefits"]
LINES = [
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
    "taxable_federal_pension_income",
    "estate_income",
]
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
SOCIAL_SECURITY = [
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
]
ONE_ADULT = 16_320.0  # Census's 2024 threshold for one person under 65
OPEN_BANDS = dict.fromkeys(
    (
        "disabled_share_band",
        "full_time_student_share_band",
        "parent_share_band",
        "veterans_benefits_share_band",
    ),
    (0.0, 1.0),
)


def people() -> pd.DataFrame:
    """Every pair of codes with seven answers each; outside help for four in five."""
    answers = ((0, 0, 0), (9_000, 0, 0), (0, 7_000, 0), (9_000, 7_000, 0), (9_000, 7_000, 500), (9_000, 7_000, -3_000), (0, 0, 4_000))
    rows = [(0, a + b + gap, c, d, a, b) for c, d in itertools.product(range(11), repeat=2) for a, b, gap in answers]
    table = pd.DataFrame(rows, columns=RAW)
    table["FIN_VAL"] = np.arange(len(table)) % 5 * 2_500
    return table


def alone(table: pd.DataFrame) -> Frame:
    """Each person lives alone, is 40 and has no other money. The two inputs come from the code under test."""
    n = len(table)
    ids = np.arange(1, n + 1)
    columns = {
        "person_id": ids,
        **{f"person_{g}_id": ids for g in GROUPS},
        **dict.fromkeys([*snap.SNAP_FILL_INCOME_COLUMNS, *SOCIAL_SECURITY, *LINES], 0.0),
        "age": 40.0,
        "is_household_head": True,
        "is_female": False,
        "PH_SEQ": ids,
        "A_LINENO": 1,
        "A_SPOUSE": 0,
        "PECOHAB": 0,
        "PRDTRACE": 1,
        "PRDTHSP": 0,
        "A_MARITL": 7,
        "PEPAR1": -1,
        "PEPAR2": -1,
    }
    person = pd.concat([pd.DataFrame(columns, index=range(n)), table.reset_index(drop=True)], axis=1)
    person = person.assign(**derive_us_survivor_and_assistance_inputs(table))
    tables = {"person": person, **{g: pd.DataFrame({f"{g}_id": ids}) for g in GROUPS}}
    return Frame(tables, US_SCHEMA, {"household": Weights(np.ones(n), WeightKind.DESIGN)})


def without(frame: Frame, columns: list[str]) -> Frame:
    return frame.replace_tables(person=frame.table("person").drop(columns=columns))


@pytest.fixture(scope="module")
def both_halves() -> tuple[Frame, np.ndarray]:
    before = clone_us_frame_for_puf_support(alone(people()))
    after = with_us_survivor_income_by_source(before, diagnostics={})
    return after, after.table("person")["person_support_clone_index"].to_numpy() == 0


def counted_once(person: pd.DataFrame, survey: np.ndarray) -> np.ndarray:
    """What each person's lists must add up to, from the answers alone: everything on the
    survey half; on a copy outside help and codes 0, 6, 7 and 10, scaled to the total."""
    a, b = person["SUR_VAL1"].to_numpy(float), person["SUR_VAL2"].to_numpy(float)
    total = person["SRVS_VAL"].to_numpy(float)
    told = a + b
    shrink = np.where(told > total, total / np.maximum(told, 1), 1)
    kept = [0, 6, 7, 10]
    few = np.where(person["SUR_SC1"].isin(kept), a, 0) + np.where(person["SUR_SC2"].isin(kept), b, 0)
    few = few * shrink + np.maximum(total - told, 0)
    return person["FIN_VAL"].to_numpy(float) + np.where(survey, total, few)


def test_snap_ratio_counts_each_dollar_once_on_both_halves(both_halves) -> None:
    frame, survey = both_halves
    person = frame.table("person")
    place = pd.Index(frame.table("spm_unit")["spm_unit_id"]).get_indexer(person["person_spm_unit_id"])
    ratio = snap.us_snap_unit_income_ratio(frame)[place]
    want = counted_once(person, survey)
    assert (want[survey] >= want[~survey].min()).all() and want.max() > 0
    np.testing.assert_allclose(ratio, want / ONE_ADULT, rtol=0, atol=1e-6)


def test_debt_household_income_counts_each_dollar_once_on_both_halves(both_halves) -> None:
    frame, survey = both_halves
    person = frame.table("person")
    features = debt._recipients(frame).features
    place = pd.Index(frame.table("household")["household_id"]).get_indexer(person["person_household_id"])
    got = features["household_income"].to_numpy()[place]
    np.testing.assert_allclose(got, counted_once(person, survey), rtol=0, atol=1e-6)


def test_county_income_counts_each_dollar_once_on_both_halves(both_halves) -> None:
    tools = str(paths_for("microcosm-build").repository / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    county = importlib.import_module("us_acs_local_county_surface")
    frame, survey = both_halves
    person = frame.table("person")
    home = frame.table("household").assign(household_spine="asec_puf", TYPEHUGQ=np.nan)
    arrays, report = county.household_validation_measures(frame.replace_tables(household=home))
    place = pd.Index(arrays["household_id"]).get_indexer(person["person_household_id"])
    got = arrays["household_income_approx"][place]
    np.testing.assert_allclose(got, counted_once(person, survey), rtol=0, atol=1e-6)
    assert not arrays["earnings"].any()
    # A file from before the inputs: the same receipt, but for the two names it carries.
    older, old = county.household_validation_measures(without(frame, [*PAIR, *RAW]).replace_tables(household=home))
    assert old["income_columns_absent"] == report["income_columns_absent"]
    assert [c for c in report["other_income_columns_carried"] if c not in PAIR] == old["other_income_columns_carried"]
    gap = person[PAIR].sum(axis=1).to_numpy()
    np.testing.assert_allclose(got - older["household_income_approx"][place], gap, rtol=0, atol=1e-6)


def test_an_older_file_keeps_its_ratio_to_the_bit_and_half_a_pair_is_refused() -> None:
    table = people()
    frame = alone(table)
    rng = np.random.default_rng(3)
    money = {c: np.round(rng.uniform(-500, 9_000, len(table)), 2) for c in snap.SNAP_FILL_INCOME_COLUMNS if c not in PAIR}
    frame = frame.with_columns("person", **money)
    older = without(frame, [*PAIR, *RAW])
    zeros = older.with_columns("person", **{c: np.zeros(len(table)) for c in PAIR})
    blank = older.with_columns("person", **{c: np.full(len(table), np.nan) for c in PAIR})
    want = snap.us_snap_unit_income_ratio(older)
    total = np.rint(sum(money.values()) * 100) / (ONE_ADULT * 100)
    np.testing.assert_allclose(want, total, rtol=0, atol=1e-6)
    for same in (zeros, blank):
        assert snap.us_snap_unit_income_ratio(same).tobytes() == want.tobytes()
    for gone in PAIR:
        with pytest.raises(ValueError) as stop:
            snap.us_snap_unit_income_ratio(without(frame, [gone]))
        assert gone in str(stop.value) and not (set(PAIR) - {gone}) & set(str(stop.value).split("'"))


def gate_frame(table: pd.DataFrame, **inputs) -> Frame:
    varies = {c: (np.arange(len(table)) % 2).astype(bool if c.startswith("is_") else float) for c in _LEGACY_OUTPUT_COLUMNS}
    return alone(table).with_columns("person", **{**varies, **inputs})


def constant_ones(frame: Frame) -> set[str]:
    gate = us_eligibility_inputs_signal_gate(frame, **OPEN_BANDS)
    assert gate.passed == (not gate.failures)
    return {c for c in PAIR if any(c in line for line in gate.failures)}


def test_point_4_zeros_pass_only_where_nobody_told_such_money() -> None:
    n = 40
    nobody = pd.DataFrame(0, index=range(n), columns=RAW)
    assert constant_ones(gate_frame(nobody)) == set()
    # A survivor's pension is survivor income and no benefit: still right.
    pension = nobody.copy()
    pension.loc[3, ["SRVS_VAL", "SUR_SC1", "SUR_VAL1"]] = [8_000, 1, 8_000]
    assert constant_ones(gate_frame(pension)) == set()
    # Zeros beside money of each kind that makes the input.
    zero = np.zeros(n)
    helped = nobody.copy()
    helped.loc[5, "FIN_VAL"] = 1
    assert constant_ones(gate_frame(helped, financial_assistance=zero)) == {"financial_assistance"}
    for code, slot in itertools.product((0, 6, 7, 10), ("1", "2")):
        told = nobody.copy()
        told.loc[7, ["SRVS_VAL", "SUR_SC" + slot, "SUR_VAL" + slot]] = [1, code, 1]
        assert constant_ones(gate_frame(told, survivor_benefits=zero)) == {"survivor_benefits"}
        assert constant_ones(gate_frame(told)) == set()
    unnamed = nobody.copy()
    unnamed.loc[7, "SRVS_VAL"] = 1
    assert constant_ones(gate_frame(unnamed, survivor_benefits=zero)) == {"survivor_benefits"}
    # One value that isn't zero, blanks, and zeros without all six columns.
    for wrong in (np.full(n, 5.0), np.full(n, -1.0), np.full(n, np.nan)):
        for column in PAIR:
            assert constant_ones(gate_frame(nobody, **{column: wrong})) == {column}
    for gone in RAW:
        assert constant_ones(without(gate_frame(nobody), [gone])) == set(PAIR)
    assert constant_ones(without(gate_frame(nobody), RAW)) == set(PAIR)
    # Older passes without either; a file that lost only the inputs doesn't.
    assert constant_ones(without(gate_frame(nobody), [*RAW, *PAIR])) == set()
    assert constant_ones(without(gate_frame(nobody), PAIR)) == set(PAIR)


@pytest.mark.parametrize("line", LINES)
def test_point_5_a_blank_stops_only_where_money_would_go_in(line, both_halves) -> None:
    done, survey = both_halves
    before = done.with_columns("person", **{c: np.zeros(len(survey)) for c in LINES})
    gets = done.table("person")[line].to_numpy() > 0
    assert gets.any() and not gets[~survey].any()
    one = np.flatnonzero(gets)[-1]
    values = np.zeros(len(survey))
    values[one] = np.nan
    with pytest.raises(ValueError, match=f"^{line} is blank for 1 people"):
        with_us_survivor_income_by_source(before.with_columns("person", **{line: values}), diagnostics={})
    # Blank for everybody else, all the copies included: nothing is lost and no blank is filled.
    values = np.where(gets, 0.0, np.nan)
    after = with_us_survivor_income_by_source(before.with_columns("person", **{line: values}), diagnostics={})
    got = after.table("person")
    np.testing.assert_array_equal(got[line].to_numpy(), np.where(gets, done.table("person")[line], np.nan))
    for other in set(LINES) - {line}:
        np.testing.assert_array_equal(got[other].to_numpy(), done.table("person")[other].to_numpy())


def test_an_older_file_comes_out_as_it_went_in() -> None:
    older = without(alone(people()), [*PAIR, *RAW])
    notes: dict[str, object] = {}
    assert with_us_survivor_income_by_source(older, diagnostics=notes) is older
    assert notes["applied"] is False
