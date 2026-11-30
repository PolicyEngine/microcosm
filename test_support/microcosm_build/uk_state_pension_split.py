"""Synthetic inputs shared by the State Pension split stage and model tests."""

import numpy as np
import pandas as pd

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime.frs_release import resolve_uk_year_rule
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.state_pension_split_stage import STAGE
from microcosm.frame import WeightKind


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
