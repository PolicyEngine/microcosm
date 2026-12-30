"""Run with each version's src on PYTHONPATH. Report only synthetic aggregates."""

import numpy as np

from microcosm.build.us_runtime.acs_inputs import map_acs_native_inputs
from microcosm.build.us_runtime.operator_boundary import (
    assert_operator_free_source_frame,
)
from microcosm.build.us_runtime.org_wages import derive_flsa_overtime_premium
from test_support.microcosm_build.us_stacked_spine import _source_frame


def premium(hours):
    zeros = np.zeros(len(hours))
    return derive_flsa_overtime_premium(
        time_period=2024,
        employment_income=zeros + 55_000,
        hours_worked_last_week=zeros + 40,
        usual_weekly_hours=hours,
        weeks_worked=zeros + 52,
        is_paid_hourly=zeros + 1,
        has_never_worked=zeros,
        is_military=zeros,
        is_executive_administrative_professional=zeros,
        is_farmer_fisher=zeros,
        is_computer_scientist=zeros,
        policy=(107432, 35568, 35568, 40, 1.5),
    )


def main():
    rng = np.random.default_rng(1193)
    size = 6000
    frame = _source_frame(
        household_ids=list(range(1, size + 1)), weights=[1.0] * size, stratum="acs"
    )
    status = rng.choice([1, 2, np.nan], size, p=[0.65, 0.25, 0.1])
    raw = frame.table("person").rename(columns={"age": "AGEP"})
    person = raw.assign(
        WKL=status,
        WKHP=np.where(status == 1, rng.integers(10, 61, size), np.nan),
    )
    mapped = map_acs_native_inputs(frame.replace_tables(person=person))
    try:
        assert_operator_free_source_frame(
            mapped.frame, label="ACS", native_inputs=mapped.native_inputs
        )
    except ValueError as error:
        if "not a declared ACS native mapping output" not in str(error):
            raise
        print(error)
    else:
        print("Accepted")
    hours = mapped.frame.table("person")["weekly_hours_worked_before_lsr"]
    donor = np.full(size, 40.0)
    filled = hours.fillna(40).to_numpy()
    print("Mapped total", hours.sum(), "sensitivity against 40-hour donors")
    difference = premium(filled) - premium(donor)
    for group, rows in {
        "nonwork": hours.eq(0),
        "blank": hours.isna(),
        "1-40": hours.between(1, 40),
        "over 40": hours.gt(40),
    }.items():
        print(
            group,
            "people",
            rows.sum(),
            "hours changed",
            (filled[rows] != 40).sum(),
            "premium changed",
            np.count_nonzero(difference[rows]),
            "dollars",
            round(float(difference[rows].sum(dtype=float)), 2),
        )


if __name__ == "__main__":
    main()
