"""Evidence used by the US tax-unit constructor."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import asec_pool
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


def test_only_own_children_and_stepchildren_get_reference_parent_edge():
    # Partner and partner's child, then a married couple, their adult child,
    # grandchild and a child of the spouse. Line 2 is a spouse only in home 2.
    person = pd.DataFrame(
        dict(
            PH_SEQ=[1, 1, 1, 2, 2, 2, 2, 2],
            A_LINENO=[1, 2, 3, 1, 2, 3, 4, 5],
            A_AGE=[47, 40, 9, 60, 52, 30, 8, 12],
            A_MARITL=[7, 7, 7, 1, 1, 7, 7, 7],
            A_SEX=[1, 2, 2, 1, 2, 1, 1, 2],
            A_SPOUSE=[0, 0, 0, 2, 1, 0, 0, 0],
            PEPAR1=[0, 0, 2, 0, 0, 1, 3, 0],
            PEPAR2=[0, 0, 0, 0, 0, 0, 0, 2],
            WSAL_VAL=[80000, 30000, 0, 80000, 0, 30000, 0, 0],
        )
    )
    recoded, source = asec_pool._with_relationship_recode(person)
    assert source == "derived:line_spouse_parent"
    assert recoded.A_EXPRRP.tolist() == [1, 12, 12, 1, 4, 5, 12, 5]
    assigned = _assign(recoded)
    assert assigned.person_tax_unit_id.tolist() == [1, 2, 2, 3, 3, 4, 4, 3]
    assert assigned.tax_unit_role_input.tolist() == [
        "HEAD",
        "HEAD",
        "DEPENDENT",
        "HEAD",
        "SPOUSE",
        "HEAD",
        "DEPENDENT",
        "DEPENDENT",
    ]
