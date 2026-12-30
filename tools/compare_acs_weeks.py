"""Run from the repo with PYTHONPATH=. and a starting microcosm-build/src path."""

import os
import subprocess
import sys

import numpy as np

from microcosm.build.us_runtime import stacked_spine as stacked
from test_support.microcosm_build.us_stacked_spine import _source_frame

N = 6000


def sample():
    rng = np.random.default_rng(883)
    frame = _source_frame(
        household_ids=list(range(1, 2 * N + 1)), weights=[1.0] * (2 * N), stratum="test"
    )
    people = frame.table("person").copy()
    people[stacked.support_channel_column("person")] = np.repeat(["asec", "acs"], N)
    people[stacked.support_clone_index_column("person")] = 0
    people["unemployment_compensation"] = rng.choice([0, 500], 2 * N, p=[0.97, 0.03])
    people["weeks_unemployed"] = rng.integers(1, 53, 2 * N).astype(float) * (
        rng.random(2 * N) < np.repeat([0.24, 0.12], N)
    )
    return frame.replace_tables(person=people)


def weeks(frame):
    people = frame.table("person").copy()
    people.loc[N:, "weeks_unemployed"] = np.nan
    result, _ = stacked._apply_stacked_post_transfer_calibrations(
        frame.replace_tables(person=people),
        frame,
        target_families={
            "person": {"source_operator_weeks_unemployed": ("weeks_unemployed",)}
        },
        stage="late_transfer",
    )
    return result.table("person")["weeks_unemployed"].to_numpy(dtype=float)


if __name__ == "__main__":
    frame = sample()
    current = weeks(frame)
    if sys.argv[1:] == ["--child"]:
        sys.stdout.buffer.write(current.tobytes())
    else:
        old = np.frombuffer(
            subprocess.check_output(
                [sys.executable, __file__, "--child"],
                env={**os.environ, "PYTHONPATH": os.pathsep.join([sys.argv[1], "."])},
            )
        )
        paid = frame.table("person")["unemployment_compensation"].gt(0).to_numpy()
        acs = np.arange(2 * N) >= N
        for label, mask in (
            ("ASEC", ~acs),
            ("ACS paid", acs & paid),
            ("ACS unpaid", acs & ~paid),
        ):
            totals = [
                (int((x[mask] > 0).sum()), float(x[mask].sum())) for x in (old, current)
            ]
            print(
                label,
                "weeks_unemployed changed",
                (old[mask] != current[mask]).sum(),
                "positive and total before/after",
                totals,
            )
