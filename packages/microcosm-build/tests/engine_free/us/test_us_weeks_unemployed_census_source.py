import hashlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.weeks_unemployed_census_source import (
    ASEC_SPM_ROLE_SOURCES,
    verify_carried_weeks,
)


@pytest.fixture
def carried_pool(tmp_path, monkeypatch):
    rng = np.random.default_rng(2104)
    paths = {}
    tables = []
    for year in (2023, 2024, 2025):
        source = pd.DataFrame(
            {
                "PERIDNUM": [f"{i:022d}" for i in range(30)],
                "PH_SEQ": np.arange(30),
                "P_SEQ": 1,
                "A_LINENO": 1,
                "LKWEEKS": rng.integers(-1, 53, 30),
            }
        )
        path = tmp_path / f"{year}.csv"
        source.iloc[rng.permutation(30)].to_csv(path, index=False)
        paths[year] = path
        pin = replace(
            ASEC_SPM_ROLE_SOURCES[year],
            csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            csv_size_bytes=path.stat().st_size,
            persons=len(source),
        )
        monkeypatch.setitem(ASEC_SPM_ROLE_SOURCES, year, pin)
        tables.append(source.assign(source_year=year))
    return pd.concat(tables, ignore_index=True), paths


def test_exact_weeks_join_preserves_values_and_order(carried_pool):
    person, paths = carried_pool
    before = person.copy()
    assert verify_carried_weeks(person, paths) == {
        "rows": 90,
        "income_years": [2023, 2024, 2025],
    }
    pd.testing.assert_frame_equal(person, before)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("LKWEEKS", np.nan, "mismatched LKWEEKS"),
        ("PH_SEQ", 33, "mismatched PH_SEQ"),
        ("PERIDNUM", f"{1:022d}", "duplicate"),
        ("PERIDNUM", f"{99:022d}", "missing"),
        ("source_year", 2022, "source years"),
    ],
)
def test_refuse_inexact_weeks_join(carried_pool, field, value, message):
    person, paths = carried_pool
    person.loc[0, field] = value
    with pytest.raises(ValueError, match=message):
        verify_carried_weeks(person, paths)


def test_refuse_one_changed_week(carried_pool):
    person, paths = carried_pool
    person.loc[5, "LKWEEKS"] = (person.loc[5, "LKWEEKS"] + 1) % 53
    with pytest.raises(ValueError, match="mismatched LKWEEKS"):
        verify_carried_weeks(person, paths)


def test_refuse_wrong_person_member_pin(carried_pool, monkeypatch):
    person, paths = carried_pool
    wrong = replace(ASEC_SPM_ROLE_SOURCES[2024], csv_sha256="0" * 64)
    monkeypatch.setitem(ASEC_SPM_ROLE_SOURCES, 2024, wrong)
    with pytest.raises(ValueError, match="CSV SHA-256 mismatch"):
        verify_carried_weeks(person, paths)
