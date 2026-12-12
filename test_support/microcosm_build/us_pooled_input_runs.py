"""Stand-in per-batch functions for the pooled input-run tests.

The US release build's five population-wide input runs
(``tools/build_us_fiscal_refresh_release.py``) each run one per-batch
function on every household batch, in the build process or, with an
``_InputRunPooling`` request, in spawned pool workers that load the release
tool from its file. The engine-free tests replace those functions with the
stand-ins here: each returns values that depend only on the IDs of the
batch's people or units, so a batch placed at the wrong rows changes the
run's output. :func:`install_stand_ins` installs them in the test's own
process; :func:`install_stand_ins_in_worker` is the request's
``worker_setup`` hook, which each worker calls with the tool it loaded.

A test passes options to the workers through their environment, which
spawned workers inherit:

- :data:`CALL_LOG`: a directory; every stand-in call appends one JSON line to
  ``<pid>.jsonl`` there, with the run, the batch, the batch count, the
  population-aggregate refusal flag, the people or units it got and, for the
  other-health-insurance premiums, the identity of the adapter it was handed;
- :data:`FAILURES`: JSON ``{"<run>": {"<batch>": "<message>"}}``; that batch
  raises ``ValueError(message)``, or, for the message ``"tool error"``, the
  release tool's own ``IncumbentLossBasisMismatchError``;
- :data:`MEMORY_ONCE`: JSON ``{"run": ..., "batch": n, "marker": path}``; the
  batch raises ``MemoryError`` the first time it runs and writes the marker
  file, so its second attempt succeeds;
- :data:`UNKNOWN_IDS`: a run's name; its first batch returns an ID that is not
  in the frame.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import microcosm.build.us_runtime.other_health_insurance as other_health_insurance
from microcosm.build.us_runtime.input_run_pool import (
    ACA_SOURCE_INPUT_RUN,
    DECEMBER_SSI_RUN,
    MEDICAID_ELIGIBILITY_RUN,
    OTHER_HEALTH_INSURANCE_PREMIUM_RUN,
    SNAP_ELIGIBILITY_RUN,
)
from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

CALL_LOG = "MICROCOSM_TEST_INPUT_RUN_CALL_LOG"
FAILURES = "MICROCOSM_TEST_INPUT_RUN_FAILURES"
MEMORY_ONCE = "MICROCOSM_TEST_INPUT_RUN_MEMORY_ONCE"
UNKNOWN_IDS = "MICROCOSM_TEST_INPUT_RUN_UNKNOWN_IDS"
ENVIRONMENT_OPTIONS = (CALL_LOG, FAILURES, MEMORY_ONCE, UNKNOWN_IDS)

#: An ID no fixture frame holds.
UNKNOWN_ID = 999_999

#: The release tool's per-batch function each stand-in replaces; the
#: other-health-insurance premiums' lives in ``other_health_insurance``.
TOOL_BATCH_FUNCTIONS = {
    DECEMBER_SSI_RUN: "_december_ssi_batch",
    ACA_SOURCE_INPUT_RUN: "_aca_source_input_batch",
    MEDICAID_ELIGIBILITY_RUN: "_medicaid_eligibility_batch",
    SNAP_ELIGIBILITY_RUN: "_snap_eligibility_batch",
}


def call_log(directory: Path) -> dict[int, list[dict]]:
    """Each process's logged stand-in calls, by process ID."""
    return {
        int(path.stem): [json.loads(text) for text in path.read_text().splitlines()]
        for path in sorted(Path(directory).glob("*.jsonl"))
    }


def _ids(batch_frame, entity: str) -> np.ndarray:
    return batch_frame.table(entity)[f"{entity}_id"].to_numpy()


def _stand_in_call(
    tool, run: str, batch_frame, entity: str, *, batch, batches, refusal, **extra
):
    """Log the call, then raise what the environment asks this batch to."""
    ids = _ids(batch_frame, entity)
    directory = os.environ.get(CALL_LOG)
    if directory:
        event = {
            "run": run,
            "batch": batch,
            "batches": batches,
            "refuse_population_aggregates": refusal,
            "ids": [int(value) for value in ids],
            **extra,
        }
        with (Path(directory) / f"{os.getpid()}.jsonl").open("a") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
    memory_once = json.loads(os.environ.get(MEMORY_ONCE) or "null")
    if (
        memory_once is not None
        and memory_once["run"] == run
        and memory_once["batch"] == batch
    ):
        marker = Path(memory_once["marker"])
        if not marker.exists():
            marker.write_text("ran out of memory once\n")
            raise MemoryError("stand-in batch ran out of memory")
    message = json.loads(os.environ.get(FAILURES) or "{}").get(run, {}).get(str(batch))
    if message == "tool error":
        raise tool.IncumbentLossBasisMismatchError(
            f"stand-in {run} batch {batch} refused"
        )
    if message is not None:
        raise ValueError(message)
    if os.environ.get(UNKNOWN_IDS) == run and batch == 1:
        ids = ids.copy()
        ids[0] = UNKNOWN_ID
    return ids


def _person_values(ids: np.ndarray) -> np.ndarray:
    # Negative for odd IDs, so values swapped between people show.
    values = ids.astype(np.float64) * 10.25
    values[ids % 2 == 1] *= -1.0
    return values


def stand_in_batch_functions(tool) -> dict[str, object]:
    """The five stand-ins, bound to ``tool`` (the release tool loaded in the
    calling process), by the run they replace."""

    def december_ssi_batch(
        batch_frame, *, batch, batches, refuse_population_aggregates
    ):
        ids = _stand_in_call(
            tool,
            DECEMBER_SSI_RUN,
            batch_frame,
            "person",
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
        )
        return ids, _person_values(_ids(batch_frame, "person"))

    def medicaid_eligibility_batch(
        batch_frame, *, batch, batches, refuse_population_aggregates
    ):
        ids = _stand_in_call(
            tool,
            MEDICAID_ELIGIBILITY_RUN,
            batch_frame,
            "person",
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
        )
        return ids, _ids(batch_frame, "person") % 3 != 1

    def snap_eligibility_batch(
        batch_frame,
        *,
        batch,
        batches,
        refuse_population_aggregates,
        benefit_month_share=False,
    ):
        ids = _stand_in_call(
            tool,
            SNAP_ELIGIBILITY_RUN,
            batch_frame,
            "spm_unit",
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
        )
        return ids, _ids(batch_frame, "spm_unit") % 200 == 0

    def aca_source_input_batch(
        batch_frame,
        *,
        target_tables,
        batch,
        batches,
        refuse_population_aggregates,
        microsimulation_cls=None,
    ):
        ids = _stand_in_call(
            tool,
            ACA_SOURCE_INPUT_RUN,
            batch_frame,
            "tax_unit",
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
            target_tables=sorted(target_tables),
        )
        values = _ids(batch_frame, "tax_unit").astype(np.float64)
        return pd.DataFrame(
            {
                "tax_unit_id": ids,
                "tax_unit_weight": values * 1.5,
                "household_weight": values * 2.0,
                "is_aca_ptc_eligible": (values % 20) == 0,
                "aca_unsubsidized_person_weight": values * 2.5,
                "is_aca_unsubsidized_eligible": (values % 20) == 10,
                "health_insurance_premiums_without_medicare_part_b": values * 3.0,
                "assigned_aca_ptc": values * 4.0,
                "weighted_assigned_aca_ptc": values * 5.0,
                "slcsp": values * 6.0,
                "aca_ptc_slcsp": values * 6.5,
                "aca_magi": values * 8.0,
                "aca_fpg": values * 9.0,
                "aca_magi_fraction": values * 7.0,
            }
        )

    def modeled_premium_batch(
        batch_frame, *, period, engine, batch, batches, refuse_population_aggregates
    ):
        if not isinstance(engine, PolicyEngineUSEngine):
            raise TypeError(f"stand-in premium batch was handed {engine!r}")
        ids = _stand_in_call(
            tool,
            OTHER_HEALTH_INSURANCE_PREMIUM_RUN,
            batch_frame,
            "tax_unit",
            batch=batch,
            batches=batches,
            refusal=refuse_population_aggregates,
            period=period,
            engine=id(engine),
        )
        values = _ids(batch_frame, "tax_unit").astype(np.float64)
        return ids, {
            "chip_premium": values * 0.5,
            "marketplace_net_premium": values * 0.25,
            "medicaid_premium": values * 0.125,
        }

    return {
        DECEMBER_SSI_RUN: december_ssi_batch,
        ACA_SOURCE_INPUT_RUN: aca_source_input_batch,
        MEDICAID_ELIGIBILITY_RUN: medicaid_eligibility_batch,
        SNAP_ELIGIBILITY_RUN: snap_eligibility_batch,
        OTHER_HEALTH_INSURANCE_PREMIUM_RUN: modeled_premium_batch,
    }


def install_stand_ins(tool, monkeypatch) -> None:
    """The stand-ins, in this process, undone when the test ends."""
    stand_ins = stand_in_batch_functions(tool)
    for run, name in TOOL_BATCH_FUNCTIONS.items():
        monkeypatch.setattr(tool, name, stand_ins[run])
    monkeypatch.setattr(
        other_health_insurance,
        "modeled_premium_batch",
        stand_ins[OTHER_HEALTH_INSURANCE_PREMIUM_RUN],
    )


def install_stand_ins_in_worker(tool) -> None:
    """The ``worker_setup`` hook: the stand-ins, in a worker. They are never
    undone; the worker process ends with them."""
    stand_ins = stand_in_batch_functions(tool)
    for run, name in TOOL_BATCH_FUNCTIONS.items():
        setattr(tool, name, stand_ins[run])
    other_health_insurance.modeled_premium_batch = stand_ins[
        OTHER_HEALTH_INSURANCE_PREMIUM_RUN
    ]
