"""Synthetic checks for frame and sidecar TANF reporting."""

import pandas as pd
import pytest

from microcosm.build.us_runtime.cps_carried import reported_tanf_enrollment_by_spm_unit


@pytest.mark.parametrize("types", [[None, None], [1, None], [" ", 2], [1.5, 2], [1, 4]])
def test_refuse_incomplete_frame_types(types):
    person = pd.DataFrame(
        {"person_spm_unit_id": [1, 1], "PAW_VAL": [100, 0], "PAW_TYP": types}
    )
    with pytest.raises(ValueError, match="PAW_TYP"):
        reported_tanf_enrollment_by_spm_unit(person)


def test_sidecar_donor_unique_within_income_year():
    person = pd.DataFrame(
        {
            "person_spm_unit_id": [1, 2],
            "source_year": [2023, 2024],
            "PERIDNUM": [f"{1:022d}"] * 2,
            "PAW_VAL": [100, 100],
        }
    )
    donor = person.assign(PH_SEQ=1, P_SEQ=1, A_LINENO=1, PAW_TYP=[1, 2])
    assert reported_tanf_enrollment_by_spm_unit(person, donor).tolist() == [True, False]
    duplicate = pd.concat([donor, donor.iloc[[1]]], ignore_index=True)
    with pytest.raises(ValueError, match="sidecar.*PERIDNUM.*unique.*2024"):
        reported_tanf_enrollment_by_spm_unit(person, duplicate)
