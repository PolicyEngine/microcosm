"""The district income and poverty report against the installed policyengine-us.

The engine-free tests pin the statistics and the alignment with a fake engine;
this one checks that household batches of a tiny H5 give the market income and
SPM poverty one engine over the whole file gives (microcosm#1673).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from test_support.microcosm_build.us_county_files import load_tool
from test_support.microcosm_build.us_post_export_scoring import (
    _GUARD_HOUSEHOLDS,
    _write_engine_h5,
)

YEAR = 2024


def test_batched_rows_equal_a_whole_file_engine(tmp_path) -> None:
    from policyengine_us import Microsimulation

    measures = load_tool("us_household_measures")
    tool = load_tool("report_us_district_income_poverty")
    h5 = _write_engine_h5(SimpleNamespace(PERIOD=YEAR), tmp_path, _GUARD_HOUSEHOLDS)
    tables, year = measures.read_h5_tables(h5)
    tables["household"] = tables["household"].assign(congressional_district_geoid=601)
    rows = tool.household_rows(
        tables, year, batch_households=3, log=lambda message: None
    )
    rows.index = tables["household"]["household_id"].to_numpy()

    whole = Microsimulation(
        dataset=str(h5), spm=dict(measures.US_RELEASE_SPM_SELECTION)
    )
    income = pd.Series(
        np.asarray(whole.calculate("household_market_income", YEAR), dtype=np.float64),
        index=np.asarray(whole.calculate("household_id", YEAR)),
    )
    np.testing.assert_array_equal(rows["market_income"], income.loc[rows.index])
    person = pd.DataFrame(
        {
            "household": np.asarray(
                whole.calculate("household_id", YEAR, map_to="person")
            ),
            "poor": np.asarray(
                whole.calculate("in_poverty", YEAR, map_to="person"), dtype=np.float64
            ),
            "child": np.asarray(whole.calculate("age", YEAR)) < 18,
        }
    )
    assert set(person["poor"]) == {0.0, 1.0}
    for household, members in person.groupby("household"):
        row = rows.loc[household]
        assert row["people"] == len(members)
        assert row["poor_people"] == members["poor"].sum()
        assert row["children"] == members["child"].sum()
        assert row["poor_children"] == members.loc[members["child"], "poor"].sum()
