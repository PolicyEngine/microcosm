"""Evidence used by the US tax-unit constructor."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import asec_processed_source as processed
from microcosm.frame import WeightKind, Weights
from microcosm.frame.units import assign_us_unit_structure


def test_microunit_floors():
    packages = Path(__file__).resolve().parents[4]
    for package, groups in (
        ("microcosm-build", ("us",)),
        ("microcosm-frame", ("us", "policyengine", "dev")),
    ):
        project = tomllib.loads((packages / package / "pyproject.toml").read_text())
        extras = project["project"]["optional-dependencies"]
        for group in groups:
            deps = project["dependency-groups"] if group == "dev" else extras
            assert "microunit>=0.1.7" in deps[group]


def _check_units(person):
    for _, unit in person.groupby("person_tax_unit_id"):
        assert unit["tax_unit_role_input"].eq("HEAD").sum() == 1
        assert unit["person_household_id"].nunique() == 1
        assert unit["person_spm_unit_id"].nunique() == 1


def _assign(person):
    frame = assign_us_unit_structure(
        person,
        year=2024,
        household_weights=Weights(np.ones(person.PH_SEQ.nunique()), WeightKind.DESIGN),
    )
    _check_units(frame.person)
    return frame.person


def test_outside_interest_rosters():
    assert "TRDINT_VAL" in processed.PERSON_COLUMNS
    assert "TRDINT_VAL" in processed.TAX_UNIT_NUMERIC_COLUMNS
    older = set(processed.PERSON_COLUMNS + processed.TAX_UNIT_COLUMNS)
    older.update(processed.spm_unit_columns_for_year(2017))
    older.remove("TRDINT_VAL")
    assert "TRDINT_VAL" not in processed._person_usecols(older, 2017)


@pytest.mark.parametrize("breakdown", [True, False])
def test_adult_child_interest(breakdown):
    person = pd.DataFrame(
        dict(
            PH_SEQ=1,
            A_LINENO=[1, 2],
            A_AGE=[60, 30],
            A_MARITL=7,
            A_SPOUSE=0,
            PEPAR1=[0, 1],
            PEPAR2=0,
            A_EXPRRP=[1, 5],
            WSAL_VAL=[50000, 0],
            INT_VAL=[0, 7200],
            PTOTVAL=[50000, 7200],
        )
    )
    if breakdown:
        person["TRDINT_VAL"] = [0, 200]  # 7,200 less 7,000 inside retirement
    roles = _assign(person)["tax_unit_role_input"]
    assert roles.tolist() == ["HEAD", "DEPENDENT" if breakdown else "HEAD"]
