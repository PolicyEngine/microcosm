"""ACS local lane: CPS-named predictors of ACS rows (microcosm#1720)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.acs_local_cps_predictors import (
    ACS_LOCAL_OBBBA_INPUTS_ISSUE,
    ACS_RACE_SOURCE_COLUMNS,
    ACS_WAGES,
    ACS_WAGES_MINIMUM_AGE,
    ACS_WEEKS_WORKED,
    ACS_WEEKS_WORKED_MINIMUM_AGE,
    acs_cps_race_predictors,
    fill_missing_cells,
    json_ready,
    require_acs_local_obbba_input_universes,
    universe_amount,
    weighted_share,
)
from microcosm.build.us_runtime.acs_release_predictors import (
    ACS_RAC1P_TO_CONSUMED_PRDTRACE,
)
from microcosm.frame import Frame


def test_race_and_hispanic_origin_follow_the_release_crosswalk() -> None:
    person = pd.DataFrame(
        {"RAC1P": [*range(1, 10), 1, 1], "HISP": [1] * 9 + [2, 24]},
        index=pd.RangeIndex(100, 111),
    )
    result = acs_cps_race_predictors(person)

    assert ACS_LOCAL_OBBBA_INPUTS_ISSUE == "microcosm#1720"
    assert ACS_RACE_SOURCE_COLUMNS == ("RAC1P", "HISP")
    assert result.index.equals(person.index)
    assert result["PRDTRACE"].tolist() == [1, 2, 3, 3, 3, 4, 3, 3, 3, 1, 1]
    assert result["PRDTRACE"].tolist()[:9] == [
        ACS_RAC1P_TO_CONSUMED_PRDTRACE[code] for code in range(1, 10)
    ]
    # The donor models read Hispanic origin only as zero or positive.
    assert result["PRDTHSP"].tolist() == [0] * 9 + [1, 1]
    assert result.dtypes.tolist() == [np.int16, np.int16]


@pytest.mark.parametrize(
    ("race", "hispanic", "message"),
    [
        ([1, np.nan], [1, 1], r"RAC1P is blank or outside its 2024 codes on 1 row"),
        ([1, 10], [1, 1], r"RAC1P is blank or outside its 2024 codes"),
        ([1, 1], [1, 25], r"HISP is blank or outside its 2024 codes"),
        ([1, 1], [0, 1], r"HISP is blank or outside its 2024 codes"),
    ],
)
def test_a_blank_or_unknown_race_code_is_refused(race, hispanic, message) -> None:
    with pytest.raises(ValueError, match=message):
        acs_cps_race_predictors(pd.DataFrame({"RAC1P": race, "HISP": hispanic}))


def test_absent_race_items_name_the_loader() -> None:
    with pytest.raises(ValueError, match=r"\['HISP'\].*RAC1P and HISP.*microcosm#1720"):
        acs_cps_race_predictors(pd.DataFrame({"RAC1P": [1]}))


def test_a_universe_blank_reads_as_zero_and_a_blank_inside_it_is_refused() -> None:
    person = pd.DataFrame(
        {"age": [3.0, 14.0, 15.0, 40.0], "wages": [np.nan, np.nan, 0.0, 5_000.0]}
    )
    values, blanks = universe_amount(person, "wages", minimum_age=15)
    assert values.dtype == np.float64
    assert values.tolist() == [0.0, 0.0, 0.0, 5_000.0]
    assert blanks == 2

    inside = person.assign(wages=[np.nan, np.nan, np.nan, 5_000.0])
    with pytest.raises(
        ValueError, match=r"1 ACS person\(s\) aged 15\+ have a blank wages"
    ):
        universe_amount(inside, "wages", minimum_age=15)
    with pytest.raises(ValueError, match="lack weeks"):
        universe_amount(person, "weeks", minimum_age=16)
    with pytest.raises(ValueError, match="requires every age"):
        universe_amount(person.assign(age=[np.nan, 1, 2, 3]), "wages", minimum_age=15)


def _person_frame(person: pd.DataFrame) -> Frame:
    return cast(Frame, SimpleNamespace(table=lambda entity: {"person": person}[entity]))


def test_the_check_before_any_fit_makes_the_stages_wage_and_weeks_reads() -> None:
    """Wages (WAGP, from 15) always; weeks worked (WKWN, from 16) only when
    the overtime stage will run. A blank below the age is the universe."""

    assert (ACS_WAGES, ACS_WAGES_MINIMUM_AGE) == ("employment_income_before_lsr", 15)
    assert (ACS_WEEKS_WORKED, ACS_WEEKS_WORKED_MINIMUM_AGE) == ("weeks_worked", 16)
    person = pd.DataFrame(
        {
            "age": [14.0, 15.0, 40.0],
            ACS_WAGES: [np.nan, 0.0, 5_000.0],
            ACS_WEEKS_WORKED: [np.nan, np.nan, 40.0],
        }
    )
    for weeks_worked in (True, False):
        require_acs_local_obbba_input_universes(
            _person_frame(person), weeks_worked=weeks_worked
        )

    blank_wages = person.assign(**{ACS_WAGES: [np.nan, np.nan, 5_000.0]})
    for weeks_worked in (True, False):
        with pytest.raises(
            ValueError,
            match=r"1 ACS person\(s\) aged 15\+ have a blank employment_income_before_lsr",
        ):
            require_acs_local_obbba_input_universes(
                _person_frame(blank_wages), weeks_worked=weeks_worked
            )

    blank_weeks = person.assign(**{ACS_WEEKS_WORKED: [np.nan, np.nan, np.nan]})
    with pytest.raises(
        ValueError, match=r"1 ACS person\(s\) aged 16\+ have a blank weeks_worked"
    ):
        require_acs_local_obbba_input_universes(
            _person_frame(blank_weeks), weeks_worked=True
        )
    require_acs_local_obbba_input_universes(
        _person_frame(blank_weeks), weeks_worked=False
    )

    without_weeks = person.drop(columns=ACS_WEEKS_WORKED)
    with pytest.raises(ValueError, match="lack weeks_worked"):
        require_acs_local_obbba_input_universes(
            _person_frame(without_weeks), weeks_worked=True
        )
    require_acs_local_obbba_input_universes(
        _person_frame(without_weeks), weeks_worked=False
    )


def test_only_missing_cells_are_filled_in_the_values_dtype() -> None:
    table = pd.DataFrame(
        {
            "amount": [1.0, np.nan, 3.0],
            "flag": pd.Series([True, None, False], dtype=object),
        }
    )
    merged, filled, kept = fill_missing_cells(
        table, "amount", np.asarray([9.0, 8.0, 7.0])
    )
    assert merged.tolist() == [1.0, 8.0, 3.0]
    assert (filled, kept) == (1, 2)

    merged, filled, kept = fill_missing_cells(
        table, "flag", np.asarray([False, True, True])
    )
    assert merged.dtype == bool
    assert merged.tolist() == [True, True, False]
    assert (filled, kept) == (1, 2)

    merged, filled, kept = fill_missing_cells(
        table, "absent", np.asarray([4, 5, 6], dtype=np.int16)
    )
    assert merged.dtype == np.int16
    assert merged.tolist() == [4, 5, 6]
    assert (filled, kept) == (3, 0)


def test_shares_and_receipts_are_plain_json() -> None:
    weights = np.asarray([1.0, 3.0])
    assert weighted_share(weights, np.asarray([True, False])) == pytest.approx(0.25)
    assert weighted_share(np.zeros(2), np.asarray([True, True])) == 0.0

    ready = json_ready(
        {"share": np.float64(0.5), 3: (np.int64(2), [np.bool_(True)]), "name": "x"}
    )
    assert ready == {"share": 0.5, "3": [2, [True]], "name": "x"}
    assert type(ready["share"]) is float
    json.dumps(ready, allow_nan=False)
