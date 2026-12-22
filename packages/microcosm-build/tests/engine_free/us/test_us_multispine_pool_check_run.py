"""The pool decides its checks through the shared check runner (microcosm#1585 item 11).

``tools/build_us_multispine_pool.py`` opens the ``pool`` part of
``us/checks.json`` around its build, and each place that has a stage's
evidence runs that stage through ``run_stage``. The pre-clone source
preparation runs the hours-worked stage: a failed check stops the build
there, as its ValueError did, and the part's results file records it.

The block-location case is in ``test_us_multispine_pool_block_location.py``,
beside the block draw's fixtures; the cases that run the tool's entry point,
which reads the US engine's variable metadata, are in
``tests/engine_workflow/us/test_us_multispine_pool_check_run.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from microcosm.build.check_run import StageBlockedError
from microcosm.build.us_runtime.multispine_pool import (
    prepare_multispine_source_inputs_for_clone,
)
from microcosm.build.us_runtime.spine_assembly import assemble_spines
from test_support.microcosm_build import us_multispine_pool as pool_runtime_fixtures
from test_support.microcosm_build.us_pool_check_run import (
    open_pool_check_run,
    pool_check_results_path,
)


def test_a_failed_hours_worked_check_stops_the_pre_clone_preparation(
    tmp_path: Path,
) -> None:
    asec = pool_runtime_fixtures._real_pre_clone_source_frame()
    person = asec.table("person")
    person["weekly_hours_worked_before_lsr"] = [60.0, 65.0, 70.0, 75.0]
    person["hours_worked_last_week"] = [55.0, 60.0, 65.0, 70.0]
    person["weeks_worked"] = [40.0, 44.0, 48.0, 52.0]
    asec = asec.replace_tables(person=person)
    assembled = assemble_spines(
        {"asec": asec, "acs": pool_runtime_fixtures._source_frame(offset=100.0)},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )

    with open_pool_check_run(tmp_path), pytest.raises(StageBlockedError) as raised:
        prepare_multispine_source_inputs_for_clone(
            assembled,
            acs_rent_donor=pool_runtime_fixtures._rent_donor(),
        )

    message = str(raised.value)
    assert "[us_pool_hours_worked] worked share 1.000 outside plausibility band" in (
        message
    )
    assert "mean weekly hours among workers 67.5 outside" in message
    (part,) = json.loads(pool_check_results_path(tmp_path).read_text())["parts"]
    assert part["stopped_at"] == "pool.hours_worked"
    (stage,) = (row for row in part["stages"] if row["stage"] == "pool.hours_worked")
    (hours,) = stage["outcomes"]
    assert hours["entry"] == "us_pool_hours_worked"
    assert (hours["status"], hours["blocking"]) == ("failed", True)
