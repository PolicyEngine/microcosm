"""The comparison of the MEPS match on calculated coverage with the one on CPS answers."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import meps_medical_spending as stage
from test_support.microcosm_build.us_county_files import load_tool
from test_support.paths import paths_for

MEDICAID = "meps_medicaid_paid_medical_spending"
ITEMS = ("DIR", "MRKS", "MRKUN", "NONM", "CAID", "PCHIP", "MCARE")


@pytest.fixture(scope="module")
def script():
    path = paths_for("microcosm-build").repository / (
        "experiments/us-meps-medical-spending/reported_coverage.py"
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _answers(script, monkeypatch, people: list[dict]) -> tuple[pd.DataFrame, pd.Series]:
    """What the script makes of CPS answers. An item not given is a no."""

    raw = pd.DataFrame(
        [dict.fromkeys([*ITEMS, *(f"NOW_{i}" for i in ITEMS), "SSI_YN"], 2)]
        * len(people)
    )
    raw["PERIDNUM"] = [f"{i:022d}" for i in range(len(people))]
    for row, given in enumerate(people):
        for item, answer in given.items():
            raw.loc[row, item] = answer
    monkeypatch.setattr(
        script, "read_pinned_asec_person_columns", lambda *_: (raw.iloc[::-1], "csv")
    )
    persons = raw[["PERIDNUM"]].assign(source_year=2024)
    persons["person_id"] = persons.index + 100
    return script.reported_coverage(persons, {2024: None})


def test_each_answer_lands_in_its_own_program(script, monkeypatch):
    people = [{"CAID": 1}, {"PCHIP": 1}, {"MCARE": 1}, {"MRKS": 1, "DIR": 1}]
    people += [{"MRKUN": 1, "DIR": 1}, {"NONM": 1, "DIR": 1}, {"SSI_YN": 1}, {}]
    table, full_price = _answers(script, monkeypatch, people)
    assert table.person_id.tolist() == list(range(100, 108))
    held = table[list(stage.CALCULATED_COLUMNS)].gt(0)
    assert [list(held.columns[row]) for row in held.to_numpy()] == [
        ["medicaid_enrolled"],
        ["chip_enrolled"],
        ["medicare_enrolled"],
        ["person_receives_aca"],
        [],
        [],
        ["ssi"],
        [],
    ]
    assert full_price.tolist() == [False] * 4 + [True] + [False] * 3


@pytest.mark.parametrize(
    ("item", "program"),
    [("CAID", "medicaid_enrolled"), ("PCHIP", "chip_enrolled")]
    + [("MCARE", "medicare_enrolled"), ("MRKS", "person_receives_aca")],
)
def test_a_newborn_takes_the_same_programs_answer_at_interview(
    script, monkeypatch, item, program
):
    newborn = dict.fromkeys(ITEMS, 0) | {f"NOW_{item}": 1}
    if item == "MRKS":
        newborn["NOW_DIR"] = 1
    table, _ = _answers(script, monkeypatch, [newborn, {f"NOW_{item}": 1}])
    held = table[list(stage.CALCULATED_COLUMNS)].gt(0)
    assert held.columns[held.iloc[0]].tolist() == [program]
    assert not held.iloc[1].any(), "only a newborn's interview answer counts"


def test_direct_purchase_must_be_the_sum_of_its_parts(script, monkeypatch):
    with pytest.raises(ValueError, match="not the sum of its parts for 1 people"):
        _answers(script, monkeypatch, [{"DIR": 1}, {}])


def _coverage(rows: int, value: float, **more) -> pd.DataFrame:
    table = pd.DataFrame({name: [value] * rows for name in stage.CALCULATED_COLUMNS})
    return table.assign(**more)


@pytest.mark.parametrize("full_price", [False, True])
def test_programs_switch_one_at_a_time_and_stay_switched(script, full_price):
    more = {stage.MARKETPLACE_COLUMN: 1.0} if full_price else {}
    reported, calculated = _coverage(2, 0.0), _coverage(2, 1.0, **more)
    steps = list(script.switched(reported, calculated))
    assert [name for name, _ in steps] == [
        "+ medicaid",
        "+ medicare",
        "+ marketplace",
        "+ ssi",
    ]
    done: set[str] = set()
    for (_, table), names in zip(
        steps, stage.CALCULATED_COVERAGE.values(), strict=True
    ):
        done |= set(names)
        if full_price and "person_receives_aca" in names:
            done.add(stage.MARKETPLACE_COLUMN)
        assert set(table.columns[table.gt(0).all()]) == done
    assert not reported.any(axis=None), "the CPS answers stay as they were"


def test_programs_are_counted_as_the_match_uses_them(script):
    rows = pd.DataFrame({"ssi": [0, 1, 0]})
    table = _coverage(3, 0.0, ssi=[500.0, 500.0, 0.0])
    full_price = pd.Series([False, False, True])
    held = script.held_programs(table, rows, full_price)
    assert held.ssi.tolist() == [False, True, False], "a child's SSI sets no class"
    assert held.marketplace.tolist() == [False, False, True]
    # Where the build says who takes up a full-price plan, the answer is not read.
    flagged = table.assign(**{stage.MARKETPLACE_COLUMN: [True, False, False]})
    held = script.held_programs(flagged, rows, full_price)
    assert held.marketplace.tolist() == [True, False, False]


@pytest.mark.parametrize(("respondents", "shown"), [(59, False), (60, True)])
def test_a_match_hides_what_its_own_draw_rests_on(script, respondents, shown):
    """Each step is judged on its own respondents, not on those of the last one."""

    tool = load_tool("build_us_meps_medical_spending")
    donors = pd.DataFrame(
        {
            "meps_person_id": [f"{i:010d}" for i in range(respondents)],
            "weight": 1.0,
            **dict.fromkeys(stage.PREDICTORS, 0),
            **dict.fromkeys(stage.SPENDING_COLUMNS, 0.0),
        }
    ).assign(**{MEDICAID: 100.0, stage.TOTAL_COLUMN: 100.0})
    # Enough people that every respondent is drawn.
    people = pd.DataFrame(dict.fromkeys(stage.PREDICTORS, [0] * 3_000))
    drawn, draw_table, mean_table = script.spending_by_age(
        tool.enough_respondents,
        people,
        donors,
        pd.Series([f"2024:{i}" for i in people.index]),
        pd.Series(1e6, index=people.index),
        pd.Series(40, index=people.index),
    )
    assert drawn.meps_person_id.nunique() == respondents
    for table in (draw_table, mean_table):
        assert np.isfinite(table.loc[MEDICAID, "all"]) == shown
        assert np.isfinite(table.loc[MEDICAID, "19-44"]) == shown


def test_a_step_is_judged_on_its_own_respondents(script):
    """100, 20, then 100 respondents: only the middle step is hidden."""

    tool = load_tool("build_us_meps_medical_spending")
    classes = np.repeat([0, 4, 6], [100, 20, 100])
    donors = pd.DataFrame(dict.fromkeys(stage.PREDICTORS, np.zeros(220, int))).assign(
        meps_person_id=[f"{i:010d}" for i in range(220)],
        weight=1.0,
        coverage=classes,
        **dict.fromkeys(stage.SPENDING_COLUMNS, 0.0),
    )
    donors[[MEDICAID, stage.TOTAL_COLUMN]] = 100.0
    people = pd.RangeIndex(3_000)

    def predictors(table: pd.DataFrame) -> pd.DataFrame:
        rows = pd.DataFrame(dict.fromkeys(stage.PREDICTORS, 0), index=people)
        medicaid, medicare = (
            table.medicaid_enrolled.gt(0),
            table.medicare_enrolled.gt(0),
        )
        return rows.assign(coverage=4 * medicaid + 2 * medicare)

    def mean_by_age(rows: pd.DataFrame) -> pd.DataFrame:
        return script.spending_by_age(
            tool.enough_respondents,
            rows,
            donors,
            pd.Series([f"2024:{i}" for i in people]),
            pd.Series(1e6, index=people),
            pd.Series(40, index=people),
        )[2]

    steps, rows = script.mean_at_each_step(
        _coverage(3_000, 0.0), _coverage(3_000, 1.0), predictors, mean_by_age
    )
    shown = np.isfinite(steps.loc[MEDICAID])
    assert shown.to_dict() == {
        "Reported": True,
        "+ medicaid": False,
        "+ medicare": True,
        "+ marketplace": True,
        "+ ssi": True,
    }
    assert list(rows) == list(steps.columns)
