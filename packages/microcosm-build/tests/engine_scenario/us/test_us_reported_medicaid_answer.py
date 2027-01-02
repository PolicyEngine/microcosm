"""The model decides CHIP and the Marketplace credit without the survey's answer.

Microcosm #2474: a stored ``has_medicaid_health_coverage_at_interview`` bars a
person from both programs on the locked policyengine-us, whatever its own rules
say. These households go through the release tool's own batch engine with the
answer on the frame and after the tool takes it off.
"""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.medicaid_take_up import (
    US_MEDICAID_TAKE_UP_ANCHOR as ANSWER,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for

PARENT, CHILD, SINGLE, POOR_PARENT, POOR_CHILD = range(5)


@pytest.fixture(scope="module")
def values():
    """Each measure by person, with the answer on the frame and without it."""
    pytest.importorskip("policyengine_us", reason="requires the [us] extra")
    path = (
        paths_for("microcosm-build").repository
        / "tools"
        / "build_us_fiscal_refresh_release.py"
    )
    spec = importlib.util.spec_from_file_location("us_reported_medicaid_engine", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)

    household = np.asarray([1, 1, 2, 3, 3], dtype="int64")
    marital = np.asarray([1, 2, 3, 4, 5], dtype="int64")
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 6, dtype="int64"),
            "age": [35, 8, 40, 30, 6],
            "employment_income_before_lsr": [50_000.0, 0.0, 30_000.0, 12_000.0, 0.0],
            # Everybody but the first parent reported Medicaid.
            ANSWER: [False, True, True, True, True],
            **{f"person_{entity}_id": household for entity in US_SCHEMA.group_entities},
        }
    )
    person["person_marital_unit_id"] = marital
    tables = {
        entity: pd.DataFrame({f"{entity}_id": np.asarray([1, 2, 3], dtype="int64")})
        for entity in US_SCHEMA.group_entities
    }
    tables["marital_unit"] = pd.DataFrame({"marital_unit_id": marital})
    # New Jersey, Texas, New Jersey.
    tables["household"]["state_fips"] = np.asarray([34, 48, 34], dtype="int64")
    frame = Frame(
        {"person": person, **tables},
        US_SCHEMA,
        {"household": Weights(np.ones(3), WeightKind.DESIGN)},
    )
    taken, _ = builder._take_reported_medicaid_answer(frame)
    measures = ("is_medicaid_eligible", "is_chip_eligible", "is_aca_ptc_eligible")

    def calculate(given):
        engine = builder._input_batch_engine(given)
        return {
            name: np.asarray(
                engine.calculate(name, builder.PERIOD, map_to="person"), dtype=bool
            )
            for name in measures
        }

    return {"stored": calculate(frame), "taken": calculate(taken)}


def test_a_child_over_the_medicaid_limit_can_get_chip(values):
    assert not values["stored"]["is_medicaid_eligible"][CHILD]
    assert not values["stored"]["is_chip_eligible"][CHILD]
    assert values["taken"]["is_chip_eligible"][CHILD]


def test_an_adult_over_the_medicaid_limit_can_get_the_marketplace_credit(values):
    assert not values["stored"]["is_medicaid_eligible"][SINGLE]
    assert not values["stored"]["is_aca_ptc_eligible"][SINGLE]
    assert values["taken"]["is_aca_ptc_eligible"][SINGLE]


def test_who_can_get_medicaid_stays_the_same(values):
    np.testing.assert_array_equal(
        values["taken"]["is_medicaid_eligible"],
        values["stored"]["is_medicaid_eligible"],
    )
    for person in (POOR_PARENT, POOR_CHILD):
        assert values["taken"]["is_medicaid_eligible"][person]
        assert not values["taken"]["is_chip_eligible"][person]
        assert not values["taken"]["is_aca_ptc_eligible"][person]
