"""Synthetic inputs shared by the State Pension split stage and model tests."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime.frs_release import resolve_uk_year_rule
from microcosm.build.uk_runtime.national_frame import (
    load_uk_national_frame,
    uk_national_frame,
    uk_time_period,
)
from microcosm.build.uk_runtime.state_pension_split import (
    STATE_PENSION_COMPONENT_COLUMNS,
    STATE_PENSION_SPLIT_PAIR,
    STATE_PENSION_SPLIT_TYPE,
)
from microcosm.build.uk_runtime.state_pension_split_stage import STAGE, TYPE
from microcosm.frame import WeightKind


def require_split_input(engine):
    # Earlier engines have the warning but cannot check the fitted type.
    if STATE_PENSION_SPLIT_TYPE not in engine.variables():
        pytest.skip(f"policyengine-uk lacks the {STATE_PENSION_SPLIT_TYPE} split input")


def check_split_landing(path, engine):
    """Read the finished H5 and check even people without a positive report."""
    require_split_input(engine)
    from policyengine_uk.utils.state_pension import StatePensionSplitIgnoredWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", StatePensionSplitIgnoredWarning)
        frame, _ = load_uk_national_frame(path)
        stored = frame.table("person")[STATE_PENSION_SPLIT_TYPE]
        answers = engine.materialize(
            frame, [TYPE, *STATE_PENSION_COMPONENT_COLUMNS], uk_time_period(frame)
        )
        np.testing.assert_array_equal(stored, answers[TYPE])


def without_state_pension(frame):
    """Add the split inputs of people who receive no State Pension."""
    share, addon = STATE_PENSION_SPLIT_PAIR
    names = pd.array(["NONE"] * frame.n("person"), dtype="string")
    return frame.with_columns(
        "person", **{share: 0.0, addon: 0.0, STATE_PENSION_SPLIT_TYPE: names}
    )


def split_stage_evidence(frame) -> dict:
    """Stage evidence whose split receipt names the frame's data year."""
    return {STAGE: {"data_year": int(uk_time_period(frame))}}


def split_spine_provenance(frame) -> bytes:
    """The spine provenance that carries :func:`split_stage_evidence`."""
    return json.dumps({"stage_evidence": split_stage_evidence(frame)}).encode()


def state_pension_stage():
    return load_country_spec("uk").sources.stage_map()[STAGE]


def state_pension_frame(records, *, period=None):
    """Build one person per household, with overridable person and household inputs."""
    person = []
    households = []
    for i, (person_inputs, household_inputs) in enumerate(records, start=1):
        person.append(
            {
                "person_id": i,
                "person_benunit_id": i,
                "person_household_id": i,
                "person_source_id": i,
                "person_support_channel": "frs",
                "person_support_clone_index": 0,
                "gender": "MALE",
                "age": 72,
                "months_since_last_birthday": 3.0,
                "state_pension_reported": 0.0,
                "is_benunit_head": True,
                "is_household_head": True,
                **person_inputs,
            }
        )
        households.append(
            {
                "household_id": i,
                "source_household_id": i,
                "region": "LONDON",
                "tenure_type": "OWNED_OUTRIGHT",
                "rent": 0.0,
                "council_tax": 0.0,
                **household_inputs,
            }
        )
    return uk_national_frame(
        person=pd.DataFrame(person).astype({"state_pension_reported": "float32"}),
        benunit=pd.DataFrame({"benunit_id": np.arange(1, len(records) + 1)}),
        household=pd.DataFrame(households),
        household_weights=np.arange(1, len(records) + 1, dtype=float),
        weight_kind=WeightKind.IMPORTANCE,
        time_period=resolve_uk_year_rule("survey_year") if period is None else period,
    )
